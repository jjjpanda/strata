import json
import math
from pathlib import Path

from . import constants
from .constants import FIT_PULL, FIT_RATE, FIT_STEPS, LIMITS

RULES = list(LIMITS)


def load(path: Path | None = None) -> dict:
    try:
        saved = json.loads((path or constants.WEIGHTS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {rule: float(w) for rule, w in saved.items() if rule in LIMITS} if isinstance(saved, dict) else {}


def save(weights: dict, path: Path | None = None) -> None:
    path = path or constants.WEIGHTS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(weights, indent=2), encoding="utf-8")


def features(values: dict) -> list[float]:
    return [values.get(rule, 0) / LIMITS[rule] for rule in RULES]


def chances(weights: list[float], options: list[list[float]]) -> list[float]:
    utility = [-sum(w * f for w, f in zip(weights, option)) for option in options]
    top = max(utility)
    raw = [math.exp(u - top) for u in utility]
    return [r / sum(raw) for r in raw]


def entropy(weights: dict, triple: list[dict]) -> float:
    probs = chances([weights.get(rule, 1.0) for rule in RULES], [features(r["values"]) for r in triple])
    return -sum(p * math.log(p) for p in probs if p > 0)


def gradient(w: list[float], data: list) -> list[float]:
    grad = [FIT_PULL * (x - 1) for x in w]
    for options, chosen in data:
        probs = chances(w, options)
        for k in range(len(w)):
            expected = sum(p * option[k] for p, option in zip(probs, options))
            grad[k] += (options[chosen][k] - expected) / len(data)
    return grad


def fit(picks: list[dict], steps: int = FIT_STEPS, rate: float = FIT_RATE) -> dict:
    data = [([features(v) for v in p["values"]], p["chosen"]) for p in picks if p.get("chosen") is not None]
    w = [1.0] * len(RULES)
    for _ in range(steps if data else 0):
        w = [x - rate * g for x, g in zip(w, gradient(w, data))]
    return {rule: round(x, 4) for rule, x in zip(RULES, w)}
