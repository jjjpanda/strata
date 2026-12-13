import json
import urllib.request
from pathlib import Path

from .constants import GEMMA_MODEL, GEMMA_TIMEOUT, GEMMA_URL
from .harvest import records
from .score import report, score
from .tree import Parser

DRAFT_PROMPT = (
    "Rewrite this text so a busy reader can scan it fast. "
    "Break dense paragraphs into short lines, numbered steps, or bullet lists with blank lines between blocks. "
    "Cut filler, meta-chatter, and low-value details like long commit hashes, while keeping core facts, paths, symbols, numbers, caveats, and next actions. "
    "Use plain, direct phrasing. "
    "Return only the rewritten text, with no preamble or commentary."
)

LOST_PROMPT = (
    "Compare the original text and the rewrite. "
    "List only important facts, risks, caveats, or required actions that were dropped or distorted, as short bullets. "
    "Ignore trimmed filler, minor context, or shortened wording that keeps the main point. "
    "If nothing important was lost, reply with exactly: None."
)


def messages(system: str, user: str, examples: list[tuple[str, str]] = ()) -> list[dict]:
    out = [{"role": "system", "content": system}]
    for before, after in examples:
        out.extend([{"role": "user", "content": before}, {"role": "assistant", "content": after}])
    out.append({"role": "user", "content": user})
    return out


def _post(msgs: list[dict], url: str = GEMMA_URL, model: str = GEMMA_MODEL, timeout: int = GEMMA_TIMEOUT) -> str:
    payload = json.dumps({
        "model": model,
        "messages": msgs,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def chat(
    system: str,
    user: str,
    url: str = GEMMA_URL,
    model: str = GEMMA_MODEL,
    timeout: int = GEMMA_TIMEOUT,
    examples: list[tuple[str, str]] = (),
) -> str:
    return _post(messages(system, user, examples), url=url, model=model, timeout=timeout)


def draft(
    text: str,
    url: str = GEMMA_URL,
    model: str = GEMMA_MODEL,
    examples: list[tuple[str, str]] = (),
) -> str:
    return chat(DRAFT_PROMPT, text, url=url, model=model, examples=examples)


def revise(
    text: str,
    candidate: str,
    feedback: str,
    url: str = GEMMA_URL,
    model: str = GEMMA_MODEL,
    examples: list[tuple[str, str]] = (),
) -> str:
    msgs = messages(DRAFT_PROMPT, text, examples) + [
        {"role": "assistant", "content": candidate},
        {"role": "user", "content": f"Fix these readability issues and return only the rewrite:\n{feedback}"},
    ]
    return _post(msgs, url=url, model=model)


def lost(original: str, rewrite: str, url: str = GEMMA_URL, model: str = GEMMA_MODEL) -> str:
    return chat(LOST_PROMPT, f"Original:\n{original}\n\nRewrite:\n{rewrite}", url=url, model=model)


def demos(path: Path, limit: int = 8) -> list[tuple[str, str]]:
    if not path.exists():
        return []
    pairs = [(r["original"], r["edited"]) for r in records(path) if not r.get("skipped") and r.get("edited", "").strip()]
    return pairs[:limit]


def distill_row(
    row: dict,
    examples: list[tuple[str, str]],
    url: str,
    model: str,
    attempts: int,
    parser: Parser,
) -> dict:
    cand = draft(row["text"], url=url, model=model, examples=examples)
    res = score(cand, parser=parser)
    for _ in range(max(0, attempts - 1)):
        if res["passed"]:
            break
        cand = revise(row["text"], cand, report(res), url=url, model=model, examples=examples)
        res = score(cand, parser=parser)
    lost_out = lost(row["text"], cand, url=url, model=model)
    no_loss = lost_out.strip().lower().rstrip(".") == "none"
    kept = bool(res["passed"] and no_loss)
    return {
        "id": row["id"],
        "source": row.get("source", ""),
        "original": row["text"],
        "edited": cand,
        "lost": lost_out,
        "passed": res["passed"],
        "kept": kept,
        "loss": res["loss"],
        "words": res["words"],
    }


def distill(
    excerpts: Path,
    edits: Path,
    out: Path,
    url: str = GEMMA_URL,
    model: str = GEMMA_MODEL,
    limit: int | None = None,
    attempts: int = 2,
    parser: Parser | None = None,
) -> dict:
    examples = demos(edits)
    seen = {r.get("id") for path in (edits, out) if path.exists() for r in records(path)}
    todo = [r for r in records(excerpts) if r.get("id") not in seen] if excerpts.exists() else []
    if limit is not None:
        todo = todo[:limit]
    parser = parser or (Parser() if todo else None)
    passed_count = kept_count = 0
    if todo:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as sink:
            for index, row in enumerate(todo, 1):
                entry = distill_row(row, examples, url, model, attempts, parser)
                sink.write(json.dumps(entry, ensure_ascii=False) + "\n")
                sink.flush()
                passed_count += int(entry["passed"])
                kept_count += int(entry["kept"])
                if index % 10 == 0 or index == len(todo):
                    print(f"distill: {index}/{len(todo)} kept={kept_count}", flush=True)
    return {"processed": len(todo), "kept": kept_count, "passed": passed_count}
