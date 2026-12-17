import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .coref import CorefError
from .score import report, score
from .text import blocks, lines, words
from .tree import Parser

PAGE = Path(__file__).with_name("web.html")


def analyze(text: str, limits: dict, parser: Parser) -> dict:
    result = score(text, limits, parser)
    trees = parser.parse([s["text"] for s in result["sentences"]])
    for sentence, tree in zip(result["sentences"], trees):
        sentence["tokens"] = [{"form": t.form, "head": t.head, "rel": t.rel, "upos": t.upos} for t in tree.tokens]
    doc_blocks = [
        {
            "start": b[0].number,
            "end": b[-1].number,
            "lines": len(b),
            "words": sum(len(words(ln.text)) for ln in b),
            "kind": b[0].kind,
        }
        for b in blocks(lines(text))
    ]
    return {**result, "blocks": doc_blocks, "llm_feedback": report(result, False), "report": report(result, True)}


def handler(limits: dict, parser: Parser):
    busy = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send(PAGE.read_bytes(), "text/html; charset=utf-8")

        def do_POST(self):
            text = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8")
            try:
                with busy:
                    result = analyze(text, limits, parser)
            except CorefError as error:
                result = {"error": str(error)}
            self.send(json.dumps(result).encode("utf-8"), "application/json")

        def send(self, body: bytes, kind: str):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    return Handler


def build_server(port: int, limits: dict, parser: Parser) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), handler(limits, parser))


def serve(port: int, limits: dict) -> None:
    server = build_server(port, limits, Parser())
    print(f"strata: http://127.0.0.1:{port}", flush=True)
    server.serve_forever()
