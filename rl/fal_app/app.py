"""RL training on fal Serverless GPUs: one request = one train.py run on one GPU (same idea as the Blender farm).

    fal deploy fal_app/app.py::RLTrain --app-name anymachine-rl-train --auth private

The image holds only the pinned libraries (PyTorch, MuJoCo, MuJoCo Warp, Warp). The trainer itself (train.py and
rlpilot/) arrives with each request as a small zip behind a URL, like the farm's scene bundle, so the training code can
change without a redeploy and the image needs no build context (which is what breaks when deploying from Windows).

POST /      one run:  code_url + code_id, the robot (model_url zip or model_files), config_text or config_url,
            overrides (the --set list), seed, minutes, resume_url  ->  URLs of policy.pt, log.csv, config.yaml,
            result.json, a zip of rollouts, the preview clips, and the full training log.
POST /pack  several variants of the same robot side by side on the one GPU (see README: compute is shared).

Progress: train.py's own lines are printed as they come, prefixed with the run name; they show in the runner logs and
in the queue status when the caller asks for logs (status_url?logs=1).

Everything below the Dockerfile is plain Python with no fal import, so tests/fake_fal.py can run the same code locally.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import PurePosixPath
from typing import Any, Optional

import fal
from fal.container import ContainerImage

from pydantic import BaseModel, Field

if os.name == "nt":
    # Deploying from Windows (same fix as the Blender farm app): ContainerImage's context_dir default is the cwd as a
    # WindowsPath, evaluated at import. It gets pickled along with the app and Linux can't unpickle a WindowsPath.
    _posix = PurePosixPath("/tmp")
    ContainerImage.__dataclass_fields__["context_dir"].default = _posix
    ContainerImage.context_dir = _posix
    ContainerImage.__init__.__defaults__ = tuple(
        _posix if isinstance(d, os.PathLike) else d for d in ContainerImage.__init__.__defaults__ or ()
    )

# Python 3.13 because the `fal` CLI on the deploying machine runs 3.13: fal pickles the app, so both sides must match.
# torch 2.15.0 exists only as CUDA 13 builds (cu132, cu134); cu132 is what the pilot ran on. The wheels carry their own
# CUDA runtime, and Warp carries its own too, so the image needs no CUDA toolkit: only the host's NVIDIA driver, which
# the container runtime injects. The same goes for EGL (offscreen previews): libegl1 here, NVIDIA's EGL from the host.
PYTHON_VERSION = "3.13"
TORCH_INDEX = "https://download.pytorch.org/whl/cu132"
FAL_VERSION = "1.84.1"  # the CLI version this was written against

DOCKERFILE = f"""
FROM python:{PYTHON_VERSION}-slim
# "all" exposes the driver's graphics libraries (EGL) as well as compute.
ENV NVIDIA_DRIVER_CAPABILITIES=all \\
    MUJOCO_GL=egl \\
    PYOPENGL_PLATFORM=egl \\
    PYTHONUNBUFFERED=1 \\
    PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends \\
      curl ca-certificates libegl1 libgl1 libgles2 libglvnd0 libglib2.0-0 \\
    && rm -rf /var/lib/apt/lists/* \\
    && mkdir -p /usr/share/glvnd/egl_vendor.d \\
    && printf '{{"file_format_version":"1.0.0","ICD":{{"library_path":"libEGL_nvidia.so.0"}}}}' \\
       > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
RUN pip install torch==2.15.0 --index-url {TORCH_INDEX}
RUN pip install mujoco==4.1.0 mujoco-warp==4.1.0 warp-lang==1.20.0 numpy==2.5.5 pyyaml==6.0.4 \\
      imageio==2.38.2 imageio-ffmpeg==0.8.2
"""

# Plain strings, read at call time: anything computed here at import would be pickled with its Windows value.
WORK_DIR = "/tmp/rl-train"                 # local disk: bundles, run folders
WARP_CACHE_LOCAL = "/var/tmp/rl-train/warp-cache"
SHARED_DIR = "/data/rl-train"              # fal's persistent volume: the compiled-kernel cache, per GPU model
MAX_PACK = 8

CHECK = """import json, torch, warp, mujoco, mujoco_warp, numpy
out = dict(torch=torch.__version__, warp=warp.__version__, mujoco=mujoco.__version__, numpy=numpy.__version__,
           cuda=bool(torch.cuda.is_available()))
try:
    m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size="1"/></worldbody></mujoco>')
    r = mujoco.Renderer(m, 32, 32); d = mujoco.MjData(m); mujoco.mj_forward(m, d); r.update_scene(d); r.render(); r.close()
    out['offscreen'] = 'ok'
except Exception as e:
    out['offscreen'] = 'failed: ' + repr(e)[:300]
print('CHECK ' + json.dumps(out))
"""


# -- settings that differ between the fal worker and a local test -------------------------------------------------

def _work_dir() -> str:
    return os.environ.get("RL_TRAIN_WORK") or WORK_DIR


def _shared_dir() -> str:
    return os.environ.get("RL_TRAIN_SHARED") or SHARED_DIR


def _warp_cache() -> str:
    return os.environ.get("RL_TRAIN_WARP_CACHE") or WARP_CACHE_LOCAL


def _python() -> str:
    return os.environ.get("RL_TRAIN_PYTHON") or sys.executable


# -- machine ------------------------------------------------------------------------------------------------------

def gpu_name() -> str:
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30)
        return smi.stdout.strip().splitlines()[0] if smi.stdout.strip() else "unknown GPU"
    except Exception:
        return "unknown GPU"


def check_stack() -> dict:
    """Library versions, whether PyTorch sees the GPU, and whether MuJoCo can render offscreen (previews)."""
    try:
        r = subprocess.run([_python(), "-c", CHECK], capture_output=True, text=True, timeout=300)
        for line in r.stdout.splitlines():
            if line.startswith("CHECK "):
                return json.loads(line[6:])
        return dict(cuda=False, error=(r.stdout + r.stderr)[-800:])
    except Exception as e:
        return dict(cuda=False, error=repr(e))


def _cache_shared(device: str) -> str:
    """Per GPU model and driver, like the farm's OptiX cache: kernels compiled for one may not load on another."""
    slug = "".join(c if c.isalnum() else "_" for c in device)[:80]
    return f"{_shared_dir()}/warp-cache/{slug}"


def _sync_tree(src: str, dst: str) -> int:
    """Copy every file under src that dst does not have yet (to a temp name, then one rename). Returns the count.
    Warp keeps its cache as <version>/<module>_<hash>/<files>, so this works per file, not per top-level folder."""
    n = 0
    for d, _, names in os.walk(src):
        rel = os.path.relpath(d, src)
        for name in names:
            if name.endswith(".tmp"):
                continue
            a, b = os.path.join(d, name), os.path.normpath(os.path.join(dst, rel, name))
            if os.path.exists(b):
                continue
            os.makedirs(os.path.dirname(b), exist_ok=True)
            tmp = f"{b}.{os.getpid()}.tmp"
            shutil.copy(a, tmp)
            os.replace(tmp, b)
            n += 1
    return n


def load_warp_cache(device: str) -> int:
    """Start this worker from the shared kernel cache. Returns how many files were copied in."""
    src, dst = _cache_shared(device), _warp_cache()
    os.makedirs(dst, exist_ok=True)
    try:
        return _sync_tree(src, dst) if os.path.isdir(src) else 0
    except OSError as e:
        print("warp cache not loaded:", repr(e)[:300], flush=True)
        return 0


def save_warp_cache(device: str) -> int:
    """Copy what this worker compiled to the shared cache. The cache is an optimisation: never fail a job on it."""
    src = _warp_cache()
    try:
        return _sync_tree(src, _cache_shared(device)) if os.path.isdir(src) else 0
    except OSError as e:  # no /data, a full volume, another worker writing the same file
        print("warp cache not saved:", repr(e)[:300], flush=True)
        return 0


# -- inputs -------------------------------------------------------------------------------------------------------

_fetch_lock = threading.Lock()


def _download(url: str, dest: str) -> str:
    """Stream a URL to a file and return its sha256."""
    sha = hashlib.sha256()
    req = urllib.request.Request(url, headers={"User-Agent": "rl-train-worker/1.0"})
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with urllib.request.urlopen(req, timeout=600) as r, open(dest + ".part", "wb") as f:
        while chunk := r.read(8 << 20):
            sha.update(chunk)
            f.write(chunk)
    os.replace(dest + ".part", dest)
    return sha.hexdigest()


def _safe_rel(name: str) -> str:
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or not p.parts or ":" in p.parts[0]:
        raise ValueError(f"unsafe path in request: {name!r}")
    return p.as_posix()


def _unzip(zpath: str, dest: str):
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            _safe_rel(info.filename)
        z.extractall(dest)


def fetch_zip(url: str, zip_id: str) -> str:
    """Download and unpack a zip once per runner, keyed by the start of its sha256 (checked). Returns the folder."""
    if not zip_id.isalnum():
        raise ValueError("bundle ids must be alphanumeric")
    cache = os.path.join(_work_dir(), "bundles")
    dest = os.path.join(cache, zip_id)
    if os.path.exists(os.path.join(dest, ".ready")):
        return dest
    with _fetch_lock:  # one process per runner, so a thread lock is enough (the farm needed a file lock)
        if os.path.exists(os.path.join(dest, ".ready")):
            return dest
        tmp = os.path.join(cache, zip_id + ".part")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        got = _download(url, os.path.join(tmp, "bundle.zip"))
        if not got.startswith(zip_id.lower()):
            raise ValueError(f"bundle hash mismatch: expected {zip_id}, got {got[:16]}")
        _unzip(os.path.join(tmp, "bundle.zip"), os.path.join(tmp, "b"))
        shutil.rmtree(dest, ignore_errors=True)
        os.rename(os.path.join(tmp, "b"), dest)
        shutil.rmtree(tmp, ignore_errors=True)
        open(os.path.join(dest, ".ready"), "w").close()
    return dest


def fetch_model(job: dict, run_dir: str) -> str:
    """The robot: a zip (cached by id) or a list of files. Returns the path of the MJCF to train."""
    if job.get("model_url"):
        if job.get("model_id"):
            root = fetch_zip(job["model_url"], job["model_id"])
        else:
            root = os.path.join(run_dir, "model")
            _download(job["model_url"], os.path.join(run_dir, "model.zip"))
            _unzip(os.path.join(run_dir, "model.zip"), root)
    elif job.get("model_files"):
        root = os.path.join(run_dir, "model")
        for f in job["model_files"]:
            _download(f["url"], os.path.join(root, _safe_rel(f["path"])))
    else:
        raise ValueError("give the robot as model_url (a zip) or model_files")
    entry = job.get("model_entry")
    if not entry:
        xmls = sorted(n for n in os.listdir(root) if n.lower().endswith(".xml"))
        if len(xmls) != 1:
            raise ValueError(f"model_entry is needed: the model has {len(xmls)} .xml files at its top level")
        entry = xmls[0]
    path = os.path.join(root, _safe_rel(entry))
    if not os.path.isfile(path):
        raise ValueError(f"model_entry {entry!r} is not in the model files")
    return path


# -- one training run ---------------------------------------------------------------------------------------------

def _stream(proc, log_path: str, name: str, tail: list):
    with open(log_path, "w", encoding="utf-8") as f:
        for line in proc.stdout:
            f.write(line)
            f.flush()
            line = line.rstrip()
            if line:
                tail.append(line)
                del tail[:-60]
                print(f"[{name}] {line}", flush=True)


def run_one(code_dir: str, model_path: str, v: dict, run_dir: str, upload) -> dict:
    """Run train.py for one variant and upload what it wrote. Never raises for a failed run: returns ok=False with
    the log and whatever files exist (a policy saved before a crash is still worth having)."""
    name = v["name"]
    t0 = time.time()
    out = os.path.join(run_dir, "out")
    os.makedirs(out, exist_ok=True)
    res: dict[str, Any] = dict(name=name, ok=False, returncode=None, error=None, previews=[])
    proc, tail = None, []
    try:
        cfg_path = os.path.join(run_dir, "config_in.yaml")
        if v.get("config_text"):
            with open(cfg_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(v["config_text"])
        elif v.get("config_url"):
            _download(v["config_url"], cfg_path)
        else:
            raise ValueError("give the config as config_text or config_url")
        cmd = [_python(), "-u", "train.py", "--model", model_path, "--config", cfg_path, "--out", out]
        for s in v.get("overrides") or []:
            if "=" not in s:
                raise ValueError(f"override {s!r} is not key=value")
            cmd += ["--set", s]
        if v.get("seed") is not None:
            cmd += ["--set", f"seed={int(v['seed'])}"]  # last, so the seed field wins over a seed in overrides
        if v.get("minutes"):
            cmd += ["--minutes", str(float(v["minutes"]))]
        if v.get("resume_url"):
            _download(v["resume_url"], os.path.join(run_dir, "resume.pt"))
            cmd += ["--resume", os.path.join(run_dir, "resume.pt")]
        if not v.get("video", True):
            cmd += ["--no-video"]
        env = dict(os.environ, WARP_CACHE_PATH=_warp_cache(), PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
        if os.name != "nt":
            env.setdefault("MUJOCO_GL", "egl")
            env.setdefault("PYOPENGL_PLATFORM", "egl")
        proc = subprocess.Popen(cmd, cwd=code_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
        reader = threading.Thread(target=_stream, args=(proc, os.path.join(run_dir, "train.log"), name, tail),
                                  daemon=True)
        reader.start()
        try:
            proc.wait(timeout=int(v.get("timeout_s") or 6600))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            res["error"] = f"killed after timeout_s={v.get('timeout_s')}"
        reader.join(timeout=30)
        res["returncode"] = proc.returncode
        if proc.returncode != 0 and not res["error"]:
            res["error"] = f"train.py exited {proc.returncode}"
    except Exception as e:
        res["error"] = repr(e)
        if proc is not None and proc.poll() is None:
            proc.kill()
    res["train_seconds"] = round(time.time() - t0, 1)
    res["log_tail"] = "\n".join(tail)[-3000:]

    # Outputs, each only if train.py got far enough to write it.
    def up(path, key, ctype):
        res[key] = upload(path, ctype) if os.path.isfile(path) and os.path.getsize(path) else None

    try:
        up(os.path.join(out, "policy.pt"), "policy_url", "application/octet-stream")
        up(os.path.join(out, "log.csv"), "log_url", "text/csv")
        up(os.path.join(out, "config.yaml"), "config_url", "application/yaml")
        up(os.path.join(out, "result.json"), "result_url", "application/json")
        up(os.path.join(run_dir, "train.log"), "train_log_url", "text/plain")
        res["result"] = None
        if res["result_url"]:
            with open(os.path.join(out, "result.json"), encoding="utf-8") as f:
                res["result"] = json.load(f)
        res["rollouts_url"], res["rollout_files"] = None, 0
        roll = os.path.join(out, "rollouts")
        if os.path.isdir(roll):
            data = sorted(n for n in os.listdir(roll) if not n.lower().endswith(".mp4"))
            if data:
                zpath = os.path.join(run_dir, "rollouts.zip")
                with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
                    for n in data:
                        z.write(os.path.join(roll, n), n)
                res["rollouts_url"], res["rollout_files"] = upload(zpath, "application/zip"), len(data)
            for n in sorted(os.listdir(roll)):
                if n.lower().endswith(".mp4"):
                    res["previews"].append(dict(name=n, url=upload(os.path.join(roll, n), "video/mp4")))
        res["ok"] = bool(res["returncode"] == 0 and res["policy_url"] and res["result_url"])
    except Exception as e:
        res["error"] = (res["error"] + "; " if res["error"] else "") + "returning the files failed: " + repr(e)
    res["wall_seconds"] = round(time.time() - t0, 1)
    return res


def handle(job: dict, device: str, stack: dict, upload) -> dict:
    """Both endpoints: fetch the code and the robot once, then run one variant, or several side by side."""
    t0 = time.time()
    variants = job.get("variants")
    single = variants is None
    if single:
        variants = [job]
    if not variants or len(variants) > MAX_PACK:
        raise ValueError(f"a pack takes 1 to {MAX_PACK} variants")
    names = [v.get("name") or f"run{i}" for i, v in enumerate(variants)]
    if len(set(names)) != len(names) or any(not n.replace("-", "").replace("_", "").replace(".", "").isalnum()
                                            for n in names):
        raise ValueError("variant names must be unique and made of letters, digits, '-', '_' and '.'")
    if not stack.get("cuda"):
        raise RuntimeError(f"PyTorch does not see a GPU on this runner ({device}): {json.dumps(stack)[:600]}")

    code_dir = fetch_zip(job["code_url"], job["code_id"])
    if not os.path.isfile(os.path.join(code_dir, "train.py")):
        raise ValueError("the code bundle has no train.py at its top level")
    root = os.path.join(_work_dir(), "runs", f"{os.getpid()}-{int(t0 * 1000)}")
    os.makedirs(root)
    model_path = fetch_model(job, root)
    fetch_s = round(time.time() - t0, 1)
    print(f"rl-train: {len(variants)} run(s) on {device} | fetch {fetch_s} s | {json.dumps(stack)}", flush=True)

    shared = {k: job.get(k) for k in ("config_text", "config_url", "minutes", "timeout_s", "video", "resume_url")}
    results: list = [None] * len(variants)

    def work(i):
        v = {k: x for k, x in shared.items() if x is not None}
        v.update({k: x for k, x in variants[i].items() if x is not None})
        v["name"] = names[i]
        if not single:  # the request's own overrides apply to every variant, before the variant's
            v["overrides"] = list(job.get("overrides") or []) + list(variants[i].get("overrides") or [])
        results[i] = run_one(code_dir, model_path, v, os.path.join(root, names[i]), upload)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(variants))]
    threads[0].start()
    if len(threads) > 1:
        # Let the first run get through kernel compilation (it writes log.csv on its first iteration) before the
        # others start, so they load the compiled kernels instead of all compiling the same ones at once.
        first_log = os.path.join(root, names[0], "out", "log.csv")
        t = time.time()
        while threads[0].is_alive() and not os.path.exists(first_log) and time.time() - t < 1200:
            time.sleep(2)
        for th in threads[1:]:
            th.start()
    for th in threads:
        th.join()

    saved = save_warp_cache(device)
    shutil.rmtree(root, ignore_errors=True)
    wall = round(time.time() - t0, 1)
    common = dict(device=device, versions=stack, fetch_seconds=fetch_s, warp_cache_saved=saved)
    if single:
        return dict(results[0], **common, wall_seconds=wall)
    return dict(runs=results, **common, wall_seconds=wall, ok=all(r["ok"] for r in results))


# -- request and response shapes ----------------------------------------------------------------------------------

class ModelFile(BaseModel):
    path: str = Field(description="Path inside the model folder, e.g. meshes/hull.stl.")
    url: str


class Variant(BaseModel):
    name: Optional[str] = Field(None, description="Used in log lines and by the client as the run folder name.")
    config_text: Optional[str] = Field(None, description="The config YAML itself.")
    config_url: Optional[str] = Field(None, description="Or a URL to download it from.")
    overrides: list[str] = Field(default_factory=list, description="train.py --set entries: key.sub=value.")
    seed: Optional[int] = Field(None, description="Sets the config's seed (wins over a seed in overrides).")
    minutes: Optional[float] = Field(None, description="train.py --minutes: stop training after this long, then "
                                                       "record rollouts. Empty or 0 runs all iterations.")
    resume_url: Optional[str] = Field(None, description="policy.pt to start from (train.py --resume).")
    video: Optional[bool] = Field(None, description="False skips the mp4 previews (--no-video).")
    timeout_s: Optional[int] = Field(None, description="Kill train.py after this many seconds (default 6600, under the 2 h request limit).")


class TrainJob(Variant):
    code_url: str = Field(description="Zip with train.py and rlpilot/ at its top level.")
    code_id: str = Field(description="Start of the zip's sha256; runners cache the code by it.")
    model_url: Optional[str] = Field(None, description="Zip of the robot: the MJCF plus meshes and info files.")
    model_id: Optional[str] = Field(None, description="Start of that zip's sha256, to cache it on the runner.")
    model_files: Optional[list[ModelFile]] = Field(None, description="Or the robot as separate file URLs.")
    model_entry: Optional[str] = Field(None, description="Path of the MJCF inside the model; needed if there is "
                                                         "more than one .xml at the top level.")


class PackJob(TrainJob):
    variants: list[Variant] = Field(description="Runs to train side by side on the one GPU. Fields left empty in a "
                                                "variant come from the request (config, minutes, resume_url, ...).")


class NamedFile(BaseModel):
    name: str
    url: str


class TrainResult(BaseModel):
    name: str
    ok: bool
    returncode: Optional[int] = None
    error: Optional[str] = None
    policy_url: Optional[str] = None
    log_url: Optional[str] = None
    config_url: Optional[str] = None
    result_url: Optional[str] = None
    rollouts_url: Optional[str] = Field(None, description="Zip of rollouts/*.npz and summary.json.")
    rollout_files: int = 0
    previews: list[NamedFile] = Field(default_factory=list)
    train_log_url: Optional[str] = None
    result: Optional[dict] = Field(None, description="result.json, inline.")
    train_seconds: float = 0
    wall_seconds: float = 0
    log_tail: str = ""
    device: Optional[str] = None
    versions: Optional[dict] = None
    fetch_seconds: Optional[float] = None
    warp_cache_saved: Optional[int] = None


class PackResult(BaseModel):
    ok: bool
    runs: list[TrainResult]
    wall_seconds: float
    device: str
    versions: dict
    fetch_seconds: float
    warp_cache_saved: int


# -- the app ------------------------------------------------------------------------------------------------------

class RLTrain(fal.App):
    # One run needs about 2 GB of GPU memory, so the smallest card fal has is enough and the choice is price per unit
    # of single-GPU speed. RTX 5090: the pilot's timings (26 to 63 min) were measured on one, and the farm app's notes
    # put it at $2.50/h against $4.00/h for the RTX PRO 6000. Not on fal's public price list: see README.
    machine_type = "GPU-RTX5090"
    image = ContainerImage.from_dockerfile_str(DOCKERFILE, context_dir=PurePosixPath("/tmp"))
    requirements = ["pydantic", f"fal=={FAL_VERSION}"]  # fal.toolkit for returning files (as the farm app does)
    min_concurrency = 0     # nothing kept warm: against a 30 to 60 min job a cold start is small change
    keep_alive = 60         # fal's default; long enough for a queued job to take over a runner that just finished
    max_concurrency = 4     # at most four GPUs at once; this is the spending cap, see README
    max_multiplexing = 1    # one request per runner; /pack is the explicit way to share a GPU
    request_timeout = 7200  # 2 h is the most fal accepts without asking support (the deploy refused 10800)
    startup_timeout = 900
    # A request that hits request_timeout is not started again from zero (fal's default is to retry it).
    skip_retry_conditions = ["timeout"]

    def setup(self):
        self.device = gpu_name()
        t = time.time()
        loaded = load_warp_cache(self.device)
        self.stack = check_stack()
        print(f"rl-train ready: {self.device} | {json.dumps(self.stack)} | warp cache: {loaded} files from "
              f"{_cache_shared(self.device)} | {time.time() - t:.0f} s", flush=True)

    def _upload(self):
        # Imported here, not at module level: fal.toolkit holds Path constants that pickle as WindowsPath when the
        # app is deployed from Windows (the farm app found this the hard way).
        from fal.toolkit import File

        return lambda path, content_type: File.from_path(path, content_type=content_type).url

    @fal.endpoint("/")
    def train(self, job: TrainJob) -> TrainResult:
        return TrainResult(**handle(job.model_dump(), self.device, self.stack, self._upload()))

    @fal.endpoint("/pack")
    def pack(self, job: PackJob) -> PackResult:
        return PackResult(**handle(job.model_dump(), self.device, self.stack, self._upload()))
