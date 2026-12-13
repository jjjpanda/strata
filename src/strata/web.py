import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from . import gemma
from .constants import EDITS, EXCERPTS, GEMMA_URL
from .harvest import records
from .score import report, score
from .shape import fix
from .tree import Parser

PAGE = Path(__file__).with_name("web.html")
EDIT = Path(__file__).with_name("edit.html")


def analyze(text: str, limits: dict, parser: Parser) -> dict:
    result = score(text, limits, parser)
    trees = parser.parse([s["text"] for s in result["sentences"]])
    for sentence, tree in zip(result["sentences"], trees):
        sentence["tokens"] = [{"form": t.form, "head": t.head, "rel": t.rel, "upos": t.upos} for t in tree.tokens]
    fixed = fix(text, limits, parser)
    return {**result, "report": report(result, True), "fixed": fixed,
            "fixed_passed": score(fixed, limits, parser)["passed"]}


class Edits:
    def __init__(self, excerpts: Path, log: Path, gemma_url: str = GEMMA_URL):
        self.excerpts, self.log, self.gemma_url = excerpts, log, gemma_url

    def next(self) -> dict:
        rows = list(records(self.excerpts)) if self.excerpts.exists() else []
        seen = {r.get("id") for r in records(self.log)} if self.log.exists() else set()
        done = sum(1 for r in rows if r.get("id") in seen)
        for row in rows:
            if row.get("id") not in seen:
                return {**row, "done": done, "total": len(rows)}
        return {"done": done, "total": len(rows)}

    def save(self, body: dict) -> dict:
        row = {
            "id": body["id"],
            "source": body.get("source", ""),
            "original": body["original"],
            "draft": body.get("draft", ""),
            "edited": body.get("edited", ""),
            "lost": body.get("lost", ""),
            "skipped": bool(body.get("skipped", False)),
        }
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(row) + "\n")
        return row


def route_post(path: str, raw: str, limits: dict, parser: Parser, edits: Edits):
    if path == "/":
        return analyze(raw, limits, parser)
    if path == "/score":
        result = score(raw, limits, parser)
        return {**result, "report": report(result, False)}
    body = json.loads(raw)
    if path == "/draft":
        return {"draft": gemma.draft(body["text"], url=edits.gemma_url)}
    if path == "/lost":
        return {"lost": gemma.lost(body["original"], body["rewrite"], url=edits.gemma_url)}
    if path == "/save":
        return edits.save(body)
    raise KeyError(path)


def handler(limits: dict, parser: Parser, edits: Edits):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/next":
                self.reply(edits.next())
            else:
                self.send((EDIT if self.path == "/edit" else PAGE).read_bytes(), "text/html; charset=utf-8")

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8")
            try:
                data = route_post(self.path, raw, limits, parser, edits)
            except OSError as error:
                self.reply({"error": str(error)}, 502)
            except (ValueError, KeyError) as error:
                self.reply({"error": str(error)}, 400)
            else:
                self.reply(data)

        def reply(self, data, status: int = 200):
            self.send(json.dumps(data).encode("utf-8"), "application/json", status)

        def send(self, body: bytes, kind: str, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    return Handler


def serve(port: int, limits: dict, excerpts: Path = EXCERPTS, edits: Path = EDITS, gemma_url: str = GEMMA_URL) -> None:
    server = HTTPServer(("127.0.0.1", port), handler(limits, Parser(), Edits(excerpts, edits, gemma_url)))
    print(f"strata: http://127.0.0.1:{port}", flush=True)
    server.serve_forever()
