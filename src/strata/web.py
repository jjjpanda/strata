import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from . import picks, weights
from .constants import PICKS, REPLIES
from .harvest import records
from .score import report, score
from .shape import fix
from .tree import Parser

PAGE = Path(__file__).with_name("web.html")
LABEL = Path(__file__).with_name("label.html")


def analyze(text: str, limits: dict, parser: Parser) -> dict:
    result = score(text, limits, parser)
    trees = parser.parse([s["text"] for s in result["sentences"]])
    for sentence, tree in zip(result["sentences"], trees):
        sentence["tokens"] = [{"form": t.form, "head": t.head, "rel": t.rel, "upos": t.upos} for t in tree.tokens]
    fixed = fix(text, limits, parser)
    return {**result, "report": report(result, True), "fixed": fixed,
            "fixed_passed": score(fixed, limits, parser)["passed"]}


class Labels:
    def __init__(self, replies: Path, log: Path):
        self.replies, self.log = replies, log

    def rows(self) -> dict:
        return {r["id"]: r for r in records(self.replies) if "values" in r} if self.replies.exists() else {}

    def triple(self) -> dict:
        shown = {frozenset(p["ids"]) for p in picks.history(self.log)}
        return picks.choose(list(self.rows().values()), weights.load(), shown) or {}

    def pick(self, body: dict) -> dict:
        return picks.record(self.log, self.rows(), body)


def handler(limits: dict, parser: Parser, labels: Labels):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/triple":
                self.reply(labels.triple())
            else:
                self.send((LABEL if self.path == "/label" else PAGE).read_bytes(), "text/html; charset=utf-8")

        def do_POST(self):
            text = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8")
            self.reply(labels.pick(json.loads(text)) if self.path == "/pick" else analyze(text, limits, parser))

        def reply(self, data):
            self.send(json.dumps(data).encode("utf-8"), "application/json")

        def send(self, body: bytes, kind: str):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    return Handler


def serve(port: int, limits: dict, replies: Path = REPLIES, log: Path = PICKS) -> None:
    server = HTTPServer(("127.0.0.1", port), handler(limits, Parser(), Labels(replies, log)))
    print(f"strata: http://127.0.0.1:{port}", flush=True)
    server.serve_forever()
