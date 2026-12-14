import argparse
import http.client
import json
import os
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

DEFAULT_PORT = 8766
DEFAULT_STATE = Path.home() / ".agents" / "strata-coref.json"
CONNECT_TIMEOUT = 0.15
READ_TIMEOUT = 2.0
OFF_VALUES = {"", "0", "off", "false", "none"}


def _clean_url(raw: str) -> str | None:
    stripped = raw.strip()
    return None if stripped.lower() in OFF_VALUES else stripped


def endpoint(url: str | None = None, state_path: Path | None = None) -> str | None:
    if url is not None:
        return _clean_url(url)
    if "STRATA_COREF_URL" in os.environ:
        return _clean_url(os.environ["STRATA_COREF_URL"])
    path = state_path or DEFAULT_STATE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    val = data.get("url") if isinstance(data, dict) else None
    return _clean_url(val) if isinstance(val, str) else None


def predict(text: str, url: str | None = None, state_path: Path | None = None) -> dict | None:
    target = endpoint(url, state_path)
    if not target or not text.strip():
        return None
    parts = urllib.parse.urlsplit(target)
    if not parts.hostname:
        return None
    path = parts.path or "/coref"
    if parts.query:
        path = f"{path}?{parts.query}"
    conn = http.client.HTTPConnection(parts.hostname, parts.port or DEFAULT_PORT, timeout=CONNECT_TIMEOUT)
    try:
        conn.connect()
        if conn.sock is not None:
            conn.sock.settimeout(READ_TIMEOUT)
        body = json.dumps({"text": text}).encode("utf-8")
        conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            return None
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            return None
        if isinstance(data.get("clusters_char"), list) and isinstance(data.get("clusters_str"), list):
            return data
        return None
    except (OSError, ValueError, KeyError, http.client.HTTPException):
        return None
    finally:
        conn.close()


def make_handler(model):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"ok": True, "model": "biu-nlp/f-coref"})
                return
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/coref":
                self._send(404, {"error": "not found"})
                return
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
            self._send(200, {
                "clusters_str": pred.get_clusters(as_strings=True),
                "clusters_char": pred.get_clusters(as_strings=False),
                "latency_ms": round(ms, 2),
            })

        def log_message(self, format, *args) -> None:
            pass

    return Handler


def serve(port: int = DEFAULT_PORT, host: str = "127.0.0.1", state_path: Path | None = None) -> None:
    from fastcoref import FCoref

    model = FCoref(device="cpu")
    model.predict(texts=["Warm up sentence. It runs fast."])
    server = HTTPServer((host, port), make_handler(model))
    state = state_path or DEFAULT_STATE
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps({"url": f"http://{host}:{server.server_port}/coref", "pid": os.getpid()}), encoding="utf-8")
    print(f"strata-coref: http://{host}:{server.server_port}/coref", flush=True)
    try:
        server.serve_forever()
    finally:
        state.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="strata-coref")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--state", type=Path, default=None)
    args = parser.parse_args(argv)
    serve(port=args.port, host=args.host, state_path=args.state)


if __name__ == "__main__":
    main()
