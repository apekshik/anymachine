"""A stand-in for fal on 127.0.0.1, to test app.py's job code and client.py together without fal, a key or Docker.

It speaks the few calls client.py makes (storage token + upload, queue submit / status / result / cancel) and runs
each request through app.handle(), the same function the deployed endpoints call, on this machine's GPU.

    set RL_TRAIN_PYTHON=<python with torch, mujoco, warp>     (the interpreter that runs train.py)
    <python with fal installed> fal_app/tests/fake_fal.py WORKDIR [--port 8765]
    set RL_TRAIN_FAKE_FAL=http://127.0.0.1:8765  and  FAL_KEY=test   then run client.py --app test/rl-train ...

What it does not cover: the container image, fal's real queue and storage, EGL on Linux, /data.
"""
import builtins
import json
import os
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

work = os.path.abspath(sys.argv[1])
port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8765
os.environ.setdefault("RL_TRAIN_WORK", os.path.join(work, "worker"))
os.environ.setdefault("RL_TRAIN_SHARED", os.path.join(work, "data"))
os.environ.setdefault("RL_TRAIN_WARP_CACHE", os.path.join(work, "warp-cache"))
FILES = os.path.join(work, "cdn")
os.makedirs(FILES, exist_ok=True)
BASE = f"http://127.0.0.1:{port}"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app  # noqa: E402

LOGS, REQS, lock = [], {}, threading.Lock()
_print = builtins.print


def tee(*a, **k):  # the worker's prints are what fal shows as request logs
    LOGS.append(" ".join(str(x) for x in a))
    _print(*a, **k)


app.print = tee
DEVICE = app.gpu_name()
print("fake fal: loading warp cache:", app.load_warp_cache(DEVICE), "entries")
STACK = app.check_stack()
print("fake fal:", DEVICE, STACK, "on", BASE, flush=True)
gpu = threading.Lock()  # one runner: one request at a time, like max_multiplexing = 1


def store(path, content_type=None, name=None):
    fid = uuid.uuid4().hex[:12]
    name = name or os.path.basename(path)
    os.makedirs(os.path.join(FILES, fid))
    with open(path, "rb") as a, open(os.path.join(FILES, fid, name), "wb") as b:
        b.write(a.read())
    return f"{BASE}/cdn/get/{fid}/{name}"


def run(rid, body, pack):
    with gpu:
        REQS[rid]["status"] = "IN_PROGRESS"
        REQS[rid]["log_from"] = len(LOGS)
        try:
            model = (app.PackJob if pack else app.TrainJob)(**body)        # validate like the endpoint would
            out = app.handle(model.model_dump(), DEVICE, STACK, store)
            out = (app.PackResult if pack else app.TrainResult)(**out).model_dump()
            REQS[rid].update(result=out, code=200)
        except Exception as e:
            REQS[rid].update(result={"detail": repr(e)}, code=500)
        REQS[rid]["status"] = "COMPLETED"


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, obj=None, raw=None, ctype="application/json"):
        data = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def do_POST(self):
        path = self.path.split("?")[0]
        if not (self.headers.get("Authorization") or "").strip():
            return self.send(401, {"detail": "no key"})
        if path == "/storage/auth/token":
            self.body()
            return self.send(200, {"token_type": "Bearer", "token": "fake", "base_url": BASE + "/cdn"})
        if path == "/cdn/files/upload":
            fid, name = uuid.uuid4().hex[:12], os.path.basename(self.headers.get("X-Fal-File-Name") or "file")
            os.makedirs(os.path.join(FILES, fid))
            with open(os.path.join(FILES, fid, name), "wb") as f:
                f.write(self.body())
            return self.send(200, {"access_url": f"{BASE}/cdn/get/{fid}/{name}"})
        rid = str(uuid.uuid4())
        u = f"{BASE}/test/rl-train/requests/{rid}"
        REQS[rid] = dict(status="IN_QUEUE", no_retry=self.headers.get("X-Fal-No-Retry"))
        body = json.loads(self.body())
        threading.Thread(target=run, args=(rid, body, path.endswith("/pack")), daemon=True).start()
        self.send(200, dict(status="IN_QUEUE", request_id=rid, status_url=u + "/status", response_url=u,
                            cancel_url=u + "/cancel"))

    def do_GET(self):
        path = self.path.split("?")[0]
        if path.startswith("/cdn/get/"):
            p = os.path.join(FILES, *path[len("/cdn/get/"):].split("/")[:2])
            if not os.path.isfile(p):
                return self.send(404, {"detail": "no file"})
            with open(p, "rb") as f:
                return self.send(200, raw=f.read(), ctype="application/octet-stream")
        parts = path.strip("/").split("/")
        rid = parts[3] if len(parts) > 3 else ""
        r = REQS.get(rid)
        if r is None:
            return self.send(404, {"status": "NOT_FOUND"})
        if path.endswith("/status"):
            out = dict(status=r["status"], request_id=rid)
            if r["status"] == "IN_QUEUE":
                out["queue_position"] = sum(1 for x in REQS.values() if x["status"] == "IN_QUEUE") - 1
            elif "logs=1" in self.path:
                out["logs"] = [dict(message=m, timestamp="") for m in LOGS[r.get("log_from", 0):][-50:]]
            return self.send(200 if r["status"] == "COMPLETED" else 202, out)
        if r["status"] != "COMPLETED":
            return self.send(400, {"detail": "still in progress"})
        self.send(r["code"], r["result"])

    def do_PUT(self):
        self.body()
        self.send(202, {"status": "CANCELLATION_REQUESTED"})


ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
