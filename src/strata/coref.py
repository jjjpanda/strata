import argparse
import contextlib
import hashlib
import http.client
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

DEFAULT_PORT = 8766
DEFAULT_STATE = Path.home() / ".agents" / "strata-coref.json"
MODEL_DIR = Path.home() / ".agents" / "f-coref-e91dfff"
MODEL_URL = "https://github.com/jjjpanda/strata/releases/download/f-coref-e91dfff/f-coref.zip"
MODEL_SHA256 = "5839833fa111b6c1bb208ca871bf0e722d4778e879d7f7746452246426a45027"
DOWNLOAD_TIMEOUT = 60.0
CONNECT_TIMEOUT = 0.15
READ_TIMEOUT = 2.0
IDLE_SECONDS = 1800.0
START_WAIT = 15.0
START_POLL = 0.2
START_LOCK_TTL = 30.0
LOCK_BEAT = 5.0
OFF_VALUES = {"", "0", "off", "false", "none"}
OFF_HINT = "Pass --no-coref to score without it."
MISSING = f"fastcoref is not installed. Set it up as the strata README shows. {OFF_HINT}"
NOT_READY = f"fastcoref is not ready. It may be starting, busy, or downloading its model. Run `strata coref` to check. {OFF_HINT}"


class CorefError(RuntimeError):
    pass


def _clean_url(raw: str) -> str | None:
    stripped = raw.strip()
    return None if stripped.lower() in OFF_VALUES else stripped


def _default_idle() -> float:
    raw = os.environ.get("STRATA_COREF_IDLE")
    if raw is None:
        return IDLE_SECONDS
    try:
        return float(raw)
    except ValueError:
        return IDLE_SECONDS


def _read_state(state_path: Path | None = None) -> dict | None:
    path = state_path or DEFAULT_STATE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _state_url(state_path: Path | None = None) -> str | None:
    data = _read_state(state_path)
    val = data.get("url") if data else None
    return _clean_url(val) if isinstance(val, str) else None


def _lock_path(state_path: Path) -> Path:
    return state_path.with_suffix(".starting")


def endpoint(url: str | None = None, state_path: Path | None = None) -> str | None:
    if url is not None:
        return _clean_url(url)
    if "STRATA_COREF_URL" in os.environ:
        return _clean_url(os.environ["STRATA_COREF_URL"])
    return _state_url(state_path)


def _http_json(
    method: str,
    target: str,
    payload: dict | None = None,
    read_timeout: float = READ_TIMEOUT,
) -> dict | None:
    parts = urllib.parse.urlsplit(target)
    scheme = (parts.scheme or "http").lower()
    if scheme not in ("http", "https") or not parts.hostname:
        return None
    try:
        port = parts.port
    except ValueError:
        return None
    path = parts.path or "/"
    if parts.query:
        path = f"{path}?{parts.query}"
    conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parts.hostname, port, timeout=CONNECT_TIMEOUT)
    try:
        conn.connect()
        if conn.sock is not None:
            conn.sock.settimeout(read_timeout)
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            return None
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, http.client.HTTPException):
        return None
    finally:
        conn.close()


def _health_url(target: str) -> str | None:
    parts = urllib.parse.urlsplit(target)
    if not parts.netloc:
        return None
    scheme = parts.scheme or "http"
    return f"{scheme}://{parts.netloc}/health"


def _is_healthy(target: str) -> bool:
    url = _health_url(target)
    if not url:
        return False
    data = _http_json("GET", url, read_timeout=READ_TIMEOUT)
    return bool(data and data.get("ok") is True)


def _post_coref(target: str, text: str, read_timeout: float = START_WAIT) -> dict | None:
    parts = urllib.parse.urlsplit(target)
    if not parts.hostname:
        return None
    normalized = target if parts.path else urllib.parse.urlunsplit((parts.scheme or "http", parts.netloc, "/coref", parts.query, ""))
    data = _http_json("POST", normalized, {"text": text}, read_timeout)
    if not data:
        return None
    if isinstance(data.get("clusters_char"), list) and isinstance(data.get("clusters_str"), list):
        return data
    return None


def coref_python() -> str | None:
    if "STRATA_COREF_PYTHON" in os.environ:
        cleaned = _clean_url(os.environ["STRATA_COREF_PYTHON"])
        return cleaned if cleaned and Path(cleaned).is_file() else None
    rel = Path("Scripts/python.exe") if os.name == "nt" else Path("bin/python")
    candidate = Path(__file__).resolve().parents[2] / ".venv-coref" / rel
    if candidate.is_file():
        return str(candidate)
    if importlib.util.find_spec("fastcoref") is not None:
        return sys.executable
    return None


def _clear_stale_lock(lock_path: Path) -> bool:
    try:
        if time.time() - lock_path.stat().st_mtime < START_LOCK_TTL:
            return False
        lock_path.unlink(missing_ok=True)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return True


def _acquire_lock(lock_path: Path) -> str | None:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    for _ in range(2):
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if not _clear_stale_lock(lock_path):
                return None
            continue
        except OSError:
            return None
        try:
            os.write(fd, token.encode("ascii"))
        finally:
            os.close(fd)
        return token
    return None


def _owns_lock(lock_path: Path, token: str | None) -> bool:
    try:
        return token is not None and lock_path.read_text(encoding="ascii") == token
    except (OSError, ValueError):
        return False


def _release_lock(lock_path: Path, token: str | None) -> None:
    if _owns_lock(lock_path, token):
        with contextlib.suppress(OSError):
            lock_path.unlink(missing_ok=True)


def _spawn_daemon(state_path: Path, idle_seconds: float | None, token: str) -> subprocess.Popen | None:
    py = coref_python()
    if not py:
        return None
    cmd = [py, str(Path(__file__).resolve()), "--state", str(state_path), "--token", token]
    if idle_seconds is not None:
        cmd.extend(["--idle", str(idle_seconds)])
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
    else:
        kwargs["start_new_session"] = True
    try:
        return subprocess.Popen(cmd, **kwargs)
    except OSError:
        return None


def _wait_for_daemon(state_path: Path, wait: float, proc=None) -> str | None:
    deadline = time.monotonic() + max(0.0, wait)
    while True:
        url = _state_url(state_path)
        if url and _is_healthy(url):
            return url
        if proc is not None and proc.poll() is not None:
            url = _state_url(state_path)
            return url if url and _is_healthy(url) else None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(START_POLL, remaining))


def ensure_running(
    state_path: Path | None = None,
    wait: float = START_WAIT,
    idle_seconds: float | None = None,
) -> str | None:
    state = state_path or DEFAULT_STATE
    existing = _state_url(state)
    if existing and _is_healthy(existing):
        return existing
    lock = _lock_path(state)
    if token := _acquire_lock(lock):
        proc = _spawn_daemon(state, idle_seconds, token)
        if proc is None:
            _release_lock(lock, token)
            return None
        url = _wait_for_daemon(state, wait, proc)
        if url is None and proc.poll() is not None:
            _release_lock(lock, token)
        return url
    return _wait_for_daemon(state, wait)


def predict(
    text: str,
    url: str | None = None,
    state_path: Path | None = None,
    auto_start: bool = True,
) -> dict | None:
    if not text.strip():
        return None
    target = endpoint(url, state_path)
    fixed = url is not None or "STRATA_COREF_URL" in os.environ
    if fixed and target is None:
        return None
    deadline = time.monotonic() + START_WAIT
    data = _post_coref(target, text) if target else None
    if data is None and auto_start and not fixed and time.monotonic() < deadline:
        if coref_python() is None:
            raise CorefError(MISSING)
        started = ensure_running(state_path=state_path, wait=deadline - time.monotonic())
        data = _post_coref(started, text, max(READ_TIMEOUT, deadline - time.monotonic())) if started else None
    if data is None:
        raise CorefError(NOT_READY)
    return data


def make_handler(model, on_activity=None):
    touch = on_activity or (lambda: None)

    class Handler(BaseHTTPRequestHandler):
        timeout = 5

        def _send(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                touch()
                self._send(200, {"ok": True, "model": "biu-nlp/f-coref"})
                return
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/coref":
                self._send(404, {"error": "not found"})
                return
            touch()
            length = int(self.headers.get("Content-Length", 0))
            try:
                req = json.loads(self.rfile.read(length).decode("utf-8"))
            except (OSError, ValueError):
                self._send(400, {"error": "invalid json"})
                return
            text = req.get("text", "") if isinstance(req, dict) else ""
            if not isinstance(text, str) or not text.strip():
                self._send(200, {"clusters_str": [], "clusters_char": [], "latency_ms": 0.0})
                return
            t0 = time.perf_counter()
            pred = model.predict(texts=[text], max_tokens_in_batch=5000)[0]
            ms = (time.perf_counter() - t0) * 1000.0
            touch()
            self._send(200, {
                "clusters_str": pred.get_clusters(as_strings=True),
                "clusters_char": pred.get_clusters(as_strings=False),
                "latency_ms": round(ms, 2),
            })

        def log_message(self, format, *args) -> None:
            pass

    return Handler


class _CorefServer(HTTPServer):
    allow_reuse_address = os.name != "nt"


def _bind_server(host: str, port: int, handler_cls) -> HTTPServer | None:
    try:
        return _CorefServer((host, port), handler_cls)
    except OSError:
        if port != 0 and _is_healthy(f"http://{host}:{port}/health"):
            return None
        return _CorefServer((host, 0), handler_cls)


def _write_state(state_path: Path, payload: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_name(f"{state_path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, state_path)


def model_path(target: Path = MODEL_DIR, url: str = MODEL_URL, sha256: str = MODEL_SHA256) -> str:
    if target.is_dir():
        return str(target)
    print(f"strata-coref: downloading the model from {url}", file=sys.stderr, flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, ignore_cleanup_errors=True) as tmp:
        archive, files = Path(tmp) / "model.zip", Path(tmp) / "model"
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        with archive.open("rb") as saved:
            if hashlib.file_digest(saved, "sha256").hexdigest() != sha256:
                raise ValueError("model download does not match its checksum")
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(files)
        try:
            files.rename(target)
        except OSError:
            if not target.is_dir():
                raise
    return str(target)


def _keep_lock(lock: Path, token: str, stop: threading.Event) -> None:
    while _owns_lock(lock, token):
        with contextlib.suppress(OSError):
            os.utime(lock)
        if stop.wait(LOCK_BEAT):
            return


@contextlib.contextmanager
def _held(lock: Path, token: str):
    stop = threading.Event()
    beat = threading.Thread(target=_keep_lock, args=(lock, token, stop), daemon=True)
    beat.start()
    try:
        yield
    finally:
        stop.set()
        beat.join()
        _release_lock(lock, token)


def _claim_start(state: Path, lock: Path) -> str | None:
    deadline = time.monotonic() + START_LOCK_TTL + START_WAIT
    while time.monotonic() < deadline:
        token = _acquire_lock(lock)
        url = _state_url(state)
        if url and _is_healthy(url):
            _release_lock(lock, token)
            print(f"strata-coref: already running at {url}", flush=True)
            return None
        if token:
            return token
        time.sleep(START_POLL)
    raise SystemExit("strata-coref: another daemon is still starting")


def _load_model():
    import spacy
    from fastcoref import FCoref

    model = FCoref(model_path(), device="cpu", nlp=spacy.blank("en"))
    model.predict(texts=["Warm up sentence. It runs fast."])
    return model


def _serve_loop(server: HTTPServer, idle: float, get_last) -> None:
    while True:
        if idle > 0:
            remaining = idle - (time.monotonic() - get_last())
            if remaining <= 0:
                break
            server.timeout = min(1.0, remaining)
        else:
            server.timeout = 1.0
        server.handle_request()


def serve(
    port: int = DEFAULT_PORT,
    host: str = "127.0.0.1",
    state_path: Path | None = None,
    idle_seconds: float | None = None,
    model=None,
    token: str | None = None,
) -> None:
    state = state_path or DEFAULT_STATE
    lock = _lock_path(state)
    idle = _default_idle() if idle_seconds is None else idle_seconds
    if port != 0 and _is_healthy(f"http://{host}:{port}/health"):
        _write_state(state, {"url": f"http://{host}:{port}/coref"})
        _release_lock(lock, token)
        return
    if not _owns_lock(lock, token):
        token = _claim_start(state, lock)
    if token is None:
        return
    last_activity = [time.monotonic()]

    def touch() -> None:
        last_activity[0] = time.monotonic()

    with _held(lock, token):
        server = _bind_server(host, port, make_handler(model or _load_model(), on_activity=touch))
        if server is None:
            _write_state(state, {"url": f"http://{host}:{port}/coref"})
            return
        url = f"http://{host}:{server.server_port}/coref"
        _write_state(state, {"url": url, "pid": os.getpid()})
    touch()
    print(f"strata-coref: {url}", flush=True)
    try:
        _serve_loop(server, idle, lambda: last_activity[0])
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        saved = _read_state(state)
        if saved and saved.get("pid") == os.getpid() and saved.get("url") == url:
            state.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="strata-coref")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--state", type=Path, default=None)
    parser.add_argument("--idle", type=float, default=None)
    parser.add_argument("--token", default=None)
    args = parser.parse_args(argv)
    serve(port=args.port, host=args.host, state_path=args.state, idle_seconds=args.idle, token=args.token)


if __name__ == "__main__":
    main()
