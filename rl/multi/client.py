"""Submit RL training jobs to the rl-train fal app through the queue, wait, and download each result to runs/<name>/.

    set FAL_KEY in the environment, then:
      python fal_app/client.py --app OWNER/anymachine-rl-train --name sweepA --seeds 1 2 3 ^
          --sweep rewards.weights.slip=-15,-25,-40 --set iterations=700 --minutes 40

Jobs = every combination of --seeds and each --sweep, on top of --set (9 jobs above). Or --jobs FILE.json for an
explicit list (one job per robot, per gait...): [{"name": ..., "model": ..., "config": ..., "set": [...], "seed": 1,
"minutes": 30, "resume": "runs/r5/policy.pt"}, ...]; fields left out come from the command line.

  --concurrency N   requests in flight at once (default 4; the app's max_concurrency caps the GPUs anyway)
  --pack K          K jobs per request, trained side by side on one GPU (the app's /pack endpoint)
  --dry-run         build the bundles and print the plan; no network, no key needed
  --cancel          cancel the requests of this sweep that are still running, then exit

The key comes from the process environment only (FAL_SERVERLESS_KEY, then FAL_KEY) and is never printed or written.
It must be a key of the account that owns the app (the app is private).
A finished run (runs/<name>/result.json) is skipped, and a request that is still running is picked up again from
runs/<name>/request.json, so the command can be stopped and rerun. Ctrl-C leaves the requests running on fal.

Standard library only. Queue and storage calls follow the Blender add-on's fal_api.py.
"""
import argparse
import hashlib
import itertools
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE  # multi/: this copy of the client sends the trainer copy that sits beside it (multi/train.py, multi/rlpilot/)
PILOT = os.path.dirname(HERE)

QUEUE_URL = "https://queue.fal.run"
REST_URL = "https://rest.fal.ai"
USER_AGENT = "rl-train-client/1.0"
MULTIPART_THRESHOLD = 90 * 1024 * 1024
PART_SIZE = 10 * 1024 * 1024
TRANSIENT = {408, 409, 425, 429, 500, 502, 503, 504}

_fake = os.environ.get("RL_TRAIN_FAKE_FAL")  # tests/fake_fal.py on this machine; anything else is refused
if _fake:
    if urllib.parse.urlparse(_fake).hostname not in ("127.0.0.1", "localhost"):
        raise SystemExit("RL_TRAIN_FAKE_FAL must point at 127.0.0.1")
    QUEUE_URL = REST_URL = _fake.rstrip("/")


class FalError(RuntimeError):
    def __init__(self, msg, status=None):
        super().__init__(msg)
        self.status = status


def _scrub(text, key):
    return (text or "").replace(key, "[key]") if key else (text or "")


def _request(method, url, *, key=None, auth=None, body=None, headers=None, timeout=60, retries=3, raw=False):
    """One HTTP call with retries on transient failures. The key only ever goes into the Authorization header."""
    hdrs = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if key:
        hdrs["Authorization"] = f"Key {key}"
    if auth:
        hdrs["Authorization"] = auth
    if isinstance(body, (dict, list)):
        body = json.dumps(body).encode()
        hdrs["Content-Type"] = "application/json"
    hdrs.update(headers or {})
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=body, method=method, headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
                if raw:
                    return data, dict(r.headers)
                return json.loads(data) if data else {}
        except urllib.error.HTTPError as e:
            detail = _scrub(e.read().decode("utf-8", "replace"), key)
            last = FalError(f"HTTP {e.code} from {method} {url.split('?')[0]}: {detail[:2000]}", e.code)
            if e.code not in TRANSIENT:
                raise last from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = FalError(f"{method} {url.split('?')[0]} failed: {_scrub(str(e), key)}")
        time.sleep(1.5 * (attempt + 1))
    raise last


# -- storage (fal CDN v3: a short-lived upload token from rest.fal.ai, then one POST or a multipart upload) ---------

def upload_file(key, path, content_type="application/zip", expires_s=7 * 86400):
    size, name = os.path.getsize(path), os.path.basename(path)
    tok = _request("POST", f"{REST_URL}/storage/auth/token?storage_type=fal-cdn-v3", key=key, body={})
    auth, base = f"{tok['token_type']} {tok['token']}", tok["base_url"]
    lifecycle = json.dumps({"expiration_duration_seconds": int(expires_s)})
    if size <= MULTIPART_THRESHOLD:
        with open(path, "rb") as f:
            data = f.read()
        return _request("POST", f"{base}/files/upload", auth=auth, body=data, timeout=600, headers={
            "Content-Type": content_type, "X-Fal-File-Name": name, "X-Fal-Object-Lifecycle": lifecycle})["access_url"]
    res = _request("POST", f"{base}/files/upload/multipart", auth=auth, headers={
        "Content-Type": content_type, "X-Fal-File-Name": name, "X-Fal-Object-Lifecycle": lifecycle})
    access, upload_id, parts = res["access_url"], res["uploadId"], []
    with open(path, "rb") as f:
        n = 1
        while chunk := f.read(PART_SIZE):
            _, hdrs = _request("PUT", f"{access}/multipart/{upload_id}/{n}", auth=auth, body=chunk, timeout=600,
                               raw=True, headers={"Content-Type": content_type, "Accept-Encoding": "identity"})
            parts.append({"partNumber": n, "etag": {k.lower(): v for k, v in hdrs.items()}.get("etag")})
            n += 1
    _request("POST", f"{access}/multipart/{upload_id}/complete", auth=auth, body={"parts": parts})
    return access


def download(url, dest, timeout=600):
    tmp, err = dest + ".part", None
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                while chunk := r.read(4 << 20):
                    f.write(chunk)
            os.replace(tmp, dest)
            return dest
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            err = e
            time.sleep(2 * (attempt + 1))
    raise FalError(f"download failed: {err}")


# -- queue -----------------------------------------------------------------------------------------------------

def submit(key, app, payload, retry):
    # No automatic retry unless asked: fal would otherwise start an hour-long job again (up to 10 attempts) when a
    # runner dies, and every attempt is billed.
    headers = {} if retry else {"X-Fal-No-Retry": "1"}
    return _request("POST", f"{QUEUE_URL}/{app.strip('/')}", key=key, body=payload, headers=headers)


def status(key, handle):
    return _request("GET", handle["status_url"] + "?logs=1", key=key)


def result(key, handle):
    return _request("GET", handle["response_url"], key=key, timeout=120)


def cancel(key, handle):
    try:
        _request("PUT", handle["cancel_url"], key=key, retries=1, timeout=15)
        return True
    except FalError:
        return False


def check_key(key, app):
    """Cheap auth probe (as the add-on does): a status read of a request id that doesn't exist. 401/403 = bad key."""
    try:
        _request("GET", f"{QUEUE_URL}/{app.strip('/')}/requests/00000000-0000-0000-0000-000000000000/status",
                 key=key, retries=1, timeout=15)
    except FalError as e:
        return e.status not in (401, 403)
    return True


# -- bundles ---------------------------------------------------------------------------------------------------

def make_zip(dest, files):
    """files: [(absolute path, name in zip)]. Fixed timestamps, so the same content gives the same hash."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for path, arc in sorted(files, key=lambda x: x[1]):
            info = zipfile.ZipInfo(arc, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            with open(path, "rb") as f:
                z.writestr(info, f.read())
    with open(dest, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def code_bundle(tmp):
    files = [(os.path.join(ROOT, "train.py"), "train.py"), (os.path.join(ROOT, "requirements.txt"), "requirements.txt")]
    print("rl-train: trainer bundle from", ROOT, flush=True)
    for n in sorted(os.listdir(os.path.join(ROOT, "rlpilot"))):
        if n.endswith(".py"):
            files.append((os.path.join(ROOT, "rlpilot", n), "rlpilot/" + n))
    path = os.path.join(tmp, "code.zip")
    return path, make_zip(path, files)


def model_bundle(tmp, model):
    """The MJCF's whole folder (meshes, info files; .blend and other large authoring files left out)."""
    folder = os.path.dirname(os.path.abspath(model))
    files = []
    for d, dirs, names in os.walk(folder):
        dirs[:] = [x for x in dirs if not x.startswith((".", "__"))]
        for n in names:
            if not n.lower().endswith((".blend", ".blend1", ".pyc")):
                p = os.path.join(d, n)
                files.append((p, os.path.relpath(p, folder).replace(os.sep, "/")))
    path = os.path.join(tmp, "model_%s.zip" % hashlib.sha256(folder.encode()).hexdigest()[:8])
    return path, make_zip(path, files), os.path.basename(model)


# -- the plan --------------------------------------------------------------------------------------------------

def slug(s):
    return "".join(c if c.isalnum() or c in "-." else "_" for c in str(s)).strip("_")


def plan(a):
    base = dict(model=a.model, config=a.config, set=list(a.set), seed=None, minutes=a.minutes, resume=a.resume,
                video=not a.no_video)
    jobs = []
    if a.jobs:
        with open(a.jobs, encoding="utf-8") as f:
            for i, j in enumerate(json.load(f)):
                d = dict(base, **{k: v for k, v in j.items() if k != "set"})
                d["set"] = list(a.set) + list(j.get("set") or [])
                d["name"] = slug(j.get("name") or f"{a.name}_{i}")
                jobs.append(d)
    else:
        axes = [[("seed", s) for s in a.seeds]] if a.seeds else []
        for sw in a.sweep:
            k, vals = sw.split("=", 1)
            axes.append([(k, v) for v in vals.split(",")])
        for combo in itertools.product(*axes):
            d = dict(base, set=list(a.set))
            parts = [a.name]
            for k, v in combo:
                if k == "seed":
                    d["seed"] = int(v)
                    parts.append(f"s{v}")
                else:
                    d["set"].append(f"{k}={v}")
                    parts.append(f"{k.split('.')[-1]}{v}")
            d["name"] = slug("_".join(parts))
            jobs.append(d)
    names = [(j.get("robot") or "") + "/" + j["name"] for j in jobs]
    if len(set(names)) != len(names):
        raise SystemExit("job names are not unique: " + ", ".join(sorted(n for n in names if names.count(n) > 1)))
    return jobs


def variant(j, config_text, resume_url, timeout_s):
    v = dict(name=j["name"], config_text=config_text, overrides=j["set"], video=j["video"], timeout_s=timeout_s)
    if j["seed"] is not None:
        v["seed"] = j["seed"]
    if j["minutes"]:
        v["minutes"] = j["minutes"]
    if resume_url:
        v["resume_url"] = resume_url
    return v


def jdir(out_root, j):
    """runs/<robot>/<name>/ when the job names its robot, else runs/<name>/."""
    return os.path.join(out_root, j.get("robot") or "", j["name"])


def save_run(d, r, extra):
    """Write one run's files into d in train.py's own layout."""
    os.makedirs(d, exist_ok=True)
    for key, rel in (("policy_url", "policy.pt"), ("log_url", "log.csv"), ("config_url", "config.yaml"),
                     ("train_log_url", "train.log")):
        if r.get(key):
            download(r[key], os.path.join(d, rel))
    if r.get("rollouts_url"):
        z = os.path.join(d, "rollouts.zip")
        download(r["rollouts_url"], z)
        with zipfile.ZipFile(z) as f:
            f.extractall(os.path.join(d, "rollouts"))
        os.remove(z)
    for p in r.get("previews") or []:
        download(p["url"], os.path.join(d, "rollouts", os.path.basename(p["name"])))
    info = {k: v for k, v in r.items() if not k.endswith("_url") and k not in ("previews", "result")}
    info.update(extra)
    with open(os.path.join(d, "job.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    if r.get("ok") and r.get("result_url"):  # last: result.json is what marks a run as finished
        download(r["result_url"], os.path.join(d, "result.json"))
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app", help="OWNER/anymachine-rl-train")
    ap.add_argument("--name", default="job")
    ap.add_argument("--model", default=os.path.join(ROOT, "model", "ringcrab.xml"))
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "ringcrab_earth.yaml"))
    ap.add_argument("--set", action="append", default=[], help="key.sub=value for every job")
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--sweep", action="append", default=[], help="key.sub=v1,v2,v3 (one axis of the grid)")
    ap.add_argument("--jobs", help="JSON list of jobs, instead of --seeds/--sweep")
    ap.add_argument("--minutes", type=float, default=0, help="training time budget per run (0 = all iterations)")
    ap.add_argument("--resume", help="policy.pt to start every job from")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--timeout", type=int, default=6600, help="the worker kills a run after this many seconds")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--pack", type=int, default=1, help="jobs per request, sharing one GPU")
    ap.add_argument("--retry", action="store_true", help="let fal retry a request whose runner died")
    ap.add_argument("--usd-per-hour", type=float, help="GPU price, to print a cost next to the GPU time")
    ap.add_argument("--poll", type=float, default=10)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cancel", action="store_true")
    a = ap.parse_args()

    jobs = plan(a)
    todo = [j for j in jobs if not os.path.exists(os.path.join(jdir(a.out, j), "result.json"))]
    print(f"rl-train: {len(jobs)} job(s), {len(jobs) - len(todo)} already finished in {a.out}", flush=True)
    tmp = os.path.join(a.out, "_fal_tmp", slug(a.name))
    code_zip, code_id = code_bundle(tmp)

    # Group into requests: --pack K puts up to K jobs with the same robot and resume point on one GPU.
    groups, by_key = [], {}
    for j in todo:
        k = (os.path.abspath(j["model"]), j["resume"] or "")
        if a.pack > 1 and k in by_key and len(by_key[k]) < a.pack:
            by_key[k].append(j)
        else:
            by_key[k] = [j]
            groups.append(by_key[k])
    for g in groups:
        print("  request:", ", ".join(f"{j['name']} [{' '.join(j['set'])} seed={j['seed']}]" for j in g), flush=True)
    if a.dry_run:
        print(f"dry run: code bundle {code_id} ({os.path.getsize(code_zip)} bytes); nothing sent")
        return
    if not a.app:
        raise SystemExit("--app OWNER/anymachine-rl-train is needed")

    key = None
    for name in ("FAL_SERVERLESS_KEY", "FAL_KEY"):
        k = os.environ.get(name)
        if k and check_key(k, a.app):
            key, key_name = k, name
            break
    if not key:
        raise SystemExit("no fal key in the environment that the app accepts (FAL_SERVERLESS_KEY or FAL_KEY)")
    print(f"rl-train: using {key_name} for {a.app}", flush=True)

    def handle_path(g):
        return os.path.join(jdir(a.out, g[0]), "request.json")

    if a.cancel:
        for g in groups:
            if os.path.exists(handle_path(g)):
                with open(handle_path(g), encoding="utf-8") as f:
                    ok = cancel(key, json.load(f))
                print("cancel", g[0]["name"], "sent" if ok else "not needed")
                os.remove(handle_path(g))
        return

    uploads = {}

    def up(path, ctype="application/zip"):
        if path not in uploads:
            uploads[path] = upload_file(key, path, ctype)
        return uploads[path]

    def payload(g):
        model_zip, model_id, entry = model_bundle(tmp, g[0]["model"])
        p = dict(code_url=up(code_zip), code_id=code_id, model_url=up(model_zip), model_id=model_id, model_entry=entry)
        resume_url = up(os.path.abspath(g[0]["resume"]), "application/octet-stream") if g[0]["resume"] else None
        vs = []
        for j in g:
            with open(j["config"], encoding="utf-8") as f:
                vs.append(variant(j, f.read(), resume_url, a.timeout))
        if a.pack > 1:
            p["variants"] = vs
        else:
            p.update(vs[0])
        return p

    endpoint = a.app.strip("/") + ("/pack" if a.pack > 1 else "")
    waiting, flying, failed, gpu_s, t0 = list(groups), [], [], 0.0, time.time()
    try:
        while waiting or flying:
            while waiting and len(flying) < a.concurrency:
                g = waiting.pop(0)
                hp = handle_path(g)
                if os.path.exists(hp):
                    with open(hp, encoding="utf-8") as f:
                        h = json.load(f)
                    print(f"[{g[0]['name']}] picking up request {h.get('request_id')}", flush=True)
                else:
                    h = submit(key, endpoint, payload(g), a.retry)
                    h = {k: h.get(k) for k in ("request_id", "status_url", "response_url", "cancel_url")}
                    os.makedirs(os.path.dirname(hp), exist_ok=True)
                    with open(hp, "w", encoding="utf-8") as f:
                        json.dump(h, f, indent=1)
                    print(f"[{g[0]['name']}] submitted {h['request_id']}", flush=True)
                flying.append(dict(group=g, handle=h, last="", t=time.time()))
            time.sleep(a.poll)
            for fl in list(flying):
                g = fl["group"]; name = (g[0].get("robot") or "") + "/" + g[0]["name"]
                try:
                    st = status(key, fl["handle"])
                except FalError as e:
                    if e.status == 404:  # a saved request that fal no longer knows: submit it again next time
                        print(f"[{name}] request not found on fal; rerun to submit it again", flush=True)
                        os.remove(handle_path(g))
                        flying.remove(fl)
                        failed += [j["name"] for j in g]
                    else:
                        print(f"[{name}] status check failed, will retry: {e}", flush=True)
                    continue
                logs = [l.get("message", "") for l in st.get("logs") or [] if l.get("message", "").startswith("[")]
                line = (f"{st.get('status')} q={st['queue_position']}" if st.get("status") == "IN_QUEUE"
                        else (logs[-1][:170] if logs else str(st.get("status"))))
                if line != fl["last"]:
                    print(f"[{time.time() - t0:6.0f}s] {name}: {line}", flush=True)
                    fl["last"] = line
                if st.get("status") != "COMPLETED":
                    continue
                flying.remove(fl)
                try:
                    res = result(key, fl["handle"])
                except FalError as e:
                    print(f"[{name}] FAILED: {e}", flush=True)
                    failed += [j["name"] for j in g]
                    os.remove(handle_path(g))
                    continue
                runs = res.get("runs") or [res]
                gpu_s += float(res.get("wall_seconds") or 0)
                for r in runs:
                    extra = dict(request_id=fl["handle"].get("request_id"), device=res.get("device"),
                                 versions=res.get("versions"), request_wall_seconds=res.get("wall_seconds"),
                                 packed_with=len(runs) - 1)
                    d = save_run(jdir(a.out, next(j for j in g if j["name"] == r["name"])), r, extra)
                    if r.get("ok"):
                        print(f"[{r['name']}] done in {r.get('train_seconds', 0) / 60:.1f} min -> {d}", flush=True)
                    else:
                        failed.append(r["name"])
                        print(f"[{r['name']}] FAILED: {r.get('error')}\n{(r.get('log_tail') or '')[-1500:]}", flush=True)
                os.remove(handle_path(g))
    except KeyboardInterrupt:
        print("\nstopped waiting; the requests keep running on fal. Rerun the same command to pick them up, or add "
              "--cancel to cancel them.", flush=True)
        return
    cost = f" (~${gpu_s / 3600 * a.usd_per_hour:.2f} at ${a.usd_per_hour}/h)" if a.usd_per_hour else ""
    print(f"rl-train: finished in {time.time() - t0:.0f}s, GPU time in requests {gpu_s:.0f}s{cost}; "
          f"failed: {failed or 'none'}", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
