import hashlib
import json
import sys
from pathlib import Path

from .constants import MIN_WORDS
from .score import score
from .text import words
from .tree import Parser

END = ("end_turn", "stop_sequence")
SKIP = {"subagents", "fixtures"}


def records(path: Path):
    with path.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                yield record


def joined(content, kind: str) -> str:
    if isinstance(content, str):
        return content
    return "\n\n".join(b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == kind)


def claude(path: Path):
    texts, session = {}, path.stem
    for r in records(path):
        message = r.get("message")
        if r.get("type") != "assistant" or r.get("isSidechain") or not isinstance(message, dict):
            continue
        session = r.get("sessionId", session)
        if message.get("stop_reason") in END and (text := joined(message.get("content"), "text")):
            key = message.get("id") or r.get("uuid")
            texts[key] = f"{texts[key]}\n\n{text}" if key in texts else text
    return [(session, text) for text in texts.values()]


def codex(path: Path):
    out, session = [], path.stem
    for r in records(path):
        p = r.get("payload") if isinstance(r.get("payload"), dict) else {}
        if r.get("type") == "session_meta":
            session = p.get("id", session)
        elif p.get("type") == "message" and p.get("role") == "assistant" and p.get("phase") == "final_answer":
            out.append(joined(p.get("content"), "output_text"))
    return [(session, text) for text in out if text]


def antigravity(path: Path):
    return [(path.parents[2].name, r["content"]) for r in records(path)
            if r.get("type") == "PLANNER_RESPONSE" and not r.get("tool_calls") and isinstance(r.get("content"), str)]


def sources(home: Path) -> list:
    return [("claude", home / ".claude" / "projects", "*.jsonl", claude),
            ("codex", home / ".codex" / "sessions", "*.jsonl", codex),
            ("codex", home / ".codex" / "archived_sessions", "*.jsonl", codex),
            ("antigravity", home / ".gemini" / "antigravity" / "brain", "transcript.jsonl", antigravity)]


def kept(path: Path, root: Path) -> bool:
    parts = path.relative_to(root).parts
    return not any(p.startswith(".tmp") or p in SKIP for p in parts) and not path.name.endswith(".tmp")


def replies(home: Path):
    for source, root, pattern, reader in sources(home):
        for path in sorted(root.rglob(pattern)) if root.is_dir() else []:
            if not kept(path, root):
                continue
            for session, text in reader(path):
                if len(words(text)) >= MIN_WORDS:
                    key = hashlib.sha1(f"{source}\0{session}\0{text}".encode()).hexdigest()[:16]
                    yield {"id": key, "source": source, "session": session, "text": text}


def done(out: Path) -> set:
    return {r.get("id") for r in records(out)} if out.exists() else set()


def harvest(home: Path, out: Path, limit: int | None = None, parser: Parser | None = None) -> int:
    seen = done(out)
    todo = [r for r in {r["id"]: r for r in replies(home) if r["id"] not in seen}.values()][:limit]
    out.parent.mkdir(parents=True, exist_ok=True)
    parser = parser or (Parser() if todo else None)
    with out.open("a", encoding="utf-8") as sink:
        for n, row in enumerate(todo, 1):
            print(f"\rstrata: scored {n}/{len(todo)}", end="", file=sys.stderr, flush=True)
            sink.write(json.dumps({**row, "values": score(row["text"], {}, parser, {})["values"]}) + "\n")
            sink.flush()
    if todo:
        print(file=sys.stderr)
    return len(todo)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def rescore_picks(picks_path: Path | None, by_id: dict) -> int:
    if not picks_path or not picks_path.exists():
        return 0
    pick_rows = list(records(picks_path))
    updated = 0
    for p in pick_rows:
        if "ids" in p and all(i in by_id for i in p["ids"]):
            p["values"] = [by_id[i] for i in p["ids"]]
            updated += 1
    write_jsonl(picks_path, pick_rows)
    return updated


def rescore(replies_path: Path, picks_path: Path | None = None, parser: Parser | None = None) -> tuple[int, int]:
    if not replies_path.exists():
        return 0, 0
    rows = list(records(replies_path))
    parser = parser or (Parser() if any("text" in r for r in rows) else None)
    for row in rows:
        if "text" in row:
            row["values"] = score(row["text"], {}, parser, {})["values"]
    write_jsonl(replies_path, rows)
    by_id = {r["id"]: r["values"] for r in rows if "id" in r and "values" in r}
    return len(rows), rescore_picks(picks_path, by_id)
