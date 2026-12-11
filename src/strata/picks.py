import json
import random
import time
from collections import defaultdict
from pathlib import Path

from .constants import HOLD_BAND, LIMITS, TRIPLE_TRIES
from .harvest import records
from .weights import entropy


def close(rule: str, values: list) -> bool:
    if isinstance(LIMITS[rule], int):
        return len(set(values)) == 1
    return max(values) - min(values) <= HOLD_BAND * max(values)


def differ(rule: str, triple: list[dict]) -> bool:
    return any(len({r["values"].get(k) for r in triple}) > 1 for k in LIMITS if k != rule)


def sessions(replies: list[dict]) -> list[list[dict]]:
    groups = defaultdict(list)
    for r in replies:
        groups[(r["source"], r["session"])].append(r)
    return [g for g in groups.values() if len(g) >= 3]


def candidate(groups: list, rng: random.Random):
    group, rule = rng.choice(groups), rng.choice(list(LIMITS))
    anchor = rng.choice(group)
    near = [r for r in group if r is not anchor and close(rule, [anchor["values"][rule], r["values"][rule]])]
    if len(near) < 2:
        return None
    triple = [anchor, *rng.sample(near, 2)]
    ok = close(rule, [r["values"][rule] for r in triple]) and differ(rule, triple)
    return (rule, triple) if ok else None


def choose(replies: list[dict], weights: dict, shown: set, rng: random.Random | None = None):
    rng, groups = rng or random.Random(), sessions(replies)
    found = [c for c in (candidate(groups, rng) for _ in range(TRIPLE_TRIES if groups else 0))
             if c and frozenset(r["id"] for r in c[1]) not in shown]
    if not found:
        return None
    rule, triple = max(found, key=lambda c: entropy(weights, c[1])) if weights else rng.choice(found)
    rng.shuffle(triple)
    return {"axis": rule, "replies": [{k: r[k] for k in ("id", "source", "text", "values")} for r in triple]}


def history(path: Path) -> list[dict]:
    return [r for r in records(path) if "ids" in r] if path.exists() else []


def record(path: Path, replies: dict, pick: dict) -> dict:
    ids, chosen = list(pick["ids"]), pick.get("chosen")
    row = {"time": time.time(), "axis": pick["axis"], "ids": ids,
           "chosen": ids.index(chosen) if chosen in ids else None,
           "values": [replies[i]["values"] for i in ids]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row) + "\n")
    return row
