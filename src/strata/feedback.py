import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import dialog
from .constants import (
    ANSWERS,
    ASKED,
    BACKOFF,
    BAND,
    CLAMP,
    HARD_MIN_WORDS,
    IDEA_MIN_WORDS,
    PREFS,
    QUESTION,
    QUIET,
    SHRINK,
    WHOLE_BAND,
)


def load(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def near(value: float, limit: float, whole: bool) -> bool:
    return 0 <= value - limit <= WHOLE_BAND if whole else BAND[0] <= value / limit <= BAND[1]


def borderline(result: dict) -> dict:
    limits, defaults = result["limits"], result["defaults"]
    skipped = {"hard_words"} if result.get("counted_words", HARD_MIN_WORDS) < HARD_MIN_WORDS else set()
    if result.get("words", IDEA_MIN_WORDS) < IDEA_MIN_WORDS:
        skipped.add("idea_words")
    return {rule: value for rule, value in result["values"].items()
            if rule not in skipped and limits.get(rule) and near(value, limits[rule], isinstance(defaults.get(rule), int))}


def history() -> dict[str, tuple[int, float]]:
    """Each rule's answer count and last answer time since its latest reset."""
    seen: dict[str, tuple[int, float]] = {}
    try:
        rows = ANSWERS.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return seen
    for line in rows:
        try:
            row = json.loads(line)
            for rule in row.get("reset", []):
                seen.pop(rule, None)
            for rule in row.get("rules", []):
                seen[rule] = (seen.get(rule, (0, 0))[0] + 1, float(row["time"]))
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
    return seen


def due(rule: str, seen: dict) -> bool:
    count, last = seen.get(rule, (0, 0))
    return not count or count <= len(BACKOFF) and time.time() - last >= BACKOFF[count - 1]


def ask(reply: str, result: dict, prefs: Path) -> None:
    seen = history()
    values = {rule: value for rule, value in borderline(result).items() if due(rule, seen)}
    if not values or time.time() - load(ASKED, 0) < QUIET:
        return
    save(ASKED, time.time())
    save(QUESTION, {"reply": reply, "prefs": str(prefs.resolve()), "values": values,
                    "limits": {rule: result["limits"][rule] for rule in values},
                    "defaults": {rule: result["defaults"][rule] for rule in values}})
    detach: dict[str, Any] = ({"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                               else {"start_new_session": True})
    subprocess.Popen([sys.executable, "-I", "-m", "strata", "ask", str(QUESTION)],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **detach)


def learn(prefs: dict, question: dict, good: bool) -> dict:
    prefs = dict(prefs)
    for rule, value in question["values"].items():
        limit, default = question["limits"][rule], question.get("defaults", {}).get(rule)
        whole = isinstance(default, int)
        if good and value > limit:
            prefs[rule] = value
        elif not good and value <= limit:
            prefs[rule] = value - 1 if whole else round(value * SHRINK, 2)
        else:
            continue
        if default:
            prefs[rule] = min(max(prefs[rule], default * CLAMP[0]), default * CLAMP[1])
        if whole:
            prefs[rule] = round(prefs[rule])
    return prefs


def keep(row: dict) -> None:
    ANSWERS.parent.mkdir(parents=True, exist_ok=True)
    with ANSWERS.open("a", encoding="utf-8") as out:
        out.write(json.dumps({**row, "time": time.time()}) + "\n")


def reset(rules: list[str]) -> None:
    keep({"reset": rules})


def answer(path: str) -> None:
    question = load(Path(path), None)
    Path(path).unlink(missing_ok=True)
    if not question:
        return
    near = ", ".join(f"{rule} {value}/{question['limits'][rule]}" for rule, value in question["values"].items())
    good = dialog.ask(question["reply"], f"Near the limit: {near}\nWas this reply good?")
    if good is not None:
        keep({"reply": question["reply"], "good": good, "rules": list(question["values"])})
        prefs = Path(question.get("prefs", PREFS))
        save(prefs, learn(load(prefs, {}), question, good))
