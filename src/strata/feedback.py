import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import dialog

HOME = Path.home() / ".agents"
PREFS = HOME / "prose.json"
ASKED = HOME / "prose-asked.json"
QUESTION = HOME / "prose-question.json"
BAND = (0.85, 1.15)
QUIET = 3600


def load(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def near(value: float, limit: float, whole: bool) -> bool:
    return 0 <= value - limit <= 1 if whole else BAND[0] <= value / limit <= BAND[1]


def borderline(result: dict) -> dict:
    limits, defaults = result["limits"], result["defaults"]
    return {rule: value for rule, value in result["values"].items()
            if limits.get(rule) and near(value, limits[rule], isinstance(defaults.get(rule), int))}


def ask(reply: str, result: dict, prefs: Path) -> None:
    values = borderline(result)
    if not values or time.time() - load(ASKED, 0) < QUIET:
        return
    save(ASKED, time.time())
    save(QUESTION, {"reply": reply, "prefs": str(prefs.resolve()), "values": values,
                    "limits": {rule: result["limits"][rule] for rule in values},
                    "defaults": {rule: result["defaults"][rule] for rule in values}})
    detach: dict[str, Any] = ({"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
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
            prefs[rule] = value - 1 if whole else round(value * 0.95, 2)
        else:
            continue
        if default:
            prefs[rule] = min(max(prefs[rule], default / 2), default * 2)
        if whole:
            prefs[rule] = round(prefs[rule])
    return prefs


def answer(path: str) -> None:
    question = load(Path(path), None)
    Path(path).unlink(missing_ok=True)
    if not question:
        return
    near = ", ".join(f"{rule} {value}/{question['limits'][rule]}" for rule, value in question["values"].items())
    good = dialog.ask(question["reply"], f"Near the limit: {near}\nWas this reply good?")
    if good is not None:
        prefs = Path(question.get("prefs", PREFS))
        save(prefs, learn(load(prefs, {}), question, good))
