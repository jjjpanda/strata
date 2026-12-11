import json
import re
from collections import Counter
from pathlib import Path

from .constants import HARD_EXAMPLES, HARD_SYLLABLES, LIMITS, LOSS_BELOW
from .text import blocks, lines, words
from .tree import Parser, Token
from .weights import load as load_weights

PAUSE = re.compile(r"[,;:()\u2013\u2014]|\s-\s")
COMMON = set(Path(__file__).with_name("common.txt").read_text(encoding="utf-8").split())


def syllables(word: str) -> int:
    w = word.lower()
    n = len(re.findall(r"[aeiouy]+", w)) - (w.endswith("e") and not w.endswith(("le", "ee", "ye")))
    n -= w.endswith("ed") and not w.endswith(("ted", "ded"))
    return max(n, 1)


def hard(token: Token) -> bool:
    w = token.form
    return (w.isalpha() and w[1:].islower() and token.upos != "PROPN" and syllables(w) >= HARD_SYLLABLES
            and w.lower() not in COMMON and token.lemma not in COMMON)


class Flags:
    def __init__(self, limits: dict):
        self.limits, self.problems, self.values = limits, [], dict.fromkeys(limits, 0)

    def __call__(self, rule, line, value, fix, text=""):
        self.values[rule] = max(self.values.get(rule, 0), value)
        if value > self.limits[rule]:
            self.problems.append({"rule": rule, "line": line, "value": value, "limit": self.limits[rule],
                                  "fix": fix, "text": text, "severity": value / self.limits[rule]})


def whole(flag: Flags, every: list[str], trees: list) -> float:
    tokens = [t for tree in trees for t in tree.tokens if t.form.isalpha()]
    difficult = Counter(t.form.lower() for t in tokens if hard(t))
    share = round(sum(difficult.values()) / len(tokens), 2) if tokens else 0
    flag("reply_words", None, len(every), "Cut the reply to what the user needs.")
    flag("hard_words", None, share,
         f"Use short common words instead of: {', '.join(w for w, _ in difficult.most_common(HARD_EXAMPLES))}.")
    return share


def sentence(flag: Flags, line, text: str, tree) -> dict:
    count, (gap, word, head) = len(words(text)), tree.gap()
    flag("sentence_words", line.number, count, "Split it into short lines.", text)
    breath = max(PAUSE.split(text), key=lambda part: len(words(part)))
    flag("breath_words", line.number, len(words(breath)),
         f"Add a pause in '{' '.join(words(breath)[:4])} ...': a comma, a new line or a bullet.", text)
    flag("gap", line.number, gap, f"Put '{word}' next to '{head}'.", text)
    return {"line": line.number, "kind": line.kind, "text": text, "words": count,
            "clauses": tree.count(), "gap": gap, "diagram": tree.diagram()}


def group_ideas(units: list, trees: list) -> dict:
    ideas = {}
    for (line, text), tree in zip(units, trees):
        key = (line.number, text if text in line.alone else "")
        count, worst = ideas.get(key, (0, None))
        ideas[key] = (count + tree.count(), worst if worst and worst[0].count() >= tree.count() else (tree, text))
    return ideas


def line_ideas(flag: Flags, ideas: dict, every: list[str]) -> None:
    for (number, _), (count, (tree, text)) in ideas.items():
        flag("line_ideas", number, count,
             f"Put one idea on each line. Break before '{tree.split_point()}'. Use a new line, a bullet or an arrow."
             if tree.count() > 1 else "Put each sentence on its own line.", text)
    total = sum(count for count, _ in ideas.values())
    flag("idea_words", None, round(len(every) / total, 2) if total else 0, "Cut words that do not add to an idea.")


def block_sizes(flag: Flags, parsed: list) -> None:
    for block in blocks(parsed):
        span = f"lines {block[0].number}-{block[-1].number}"
        flag("block_words", block[0].number, sum(len(words(line.text)) for line in block),
             f"Break {span} into bullets or short lines.")
        flag("block_lines", block[0].number, len(block), f"Add a blank line or bullets inside {span}.")


def loss(flag: Flags, weights: dict) -> float:
    excess = sum(weights.get(p["rule"], 1) * (p["severity"] - 1) for p in flag.problems)
    below = sum(weights.get(rule, 1) * min(value / flag.limits[rule], 1) for rule, value in flag.values.items())
    return round(excess + LOSS_BELOW * below, 3)


def score(markdown: str, limits: dict | None = None, parser: Parser | None = None, weights: dict | None = None) -> dict:
    weights = load_weights() if weights is None else weights
    limits = {key: int(value) if isinstance(LIMITS.get(key), int) and float(value).is_integer() else value
              for key, value in {**LIMITS, **(limits or {})}.items()}
    parsed = lines(markdown)
    units = [(line, s) for line in parsed for s in line.sentences]
    trees = (parser or Parser()).parse([s for _, s in units])
    flag, every = Flags(limits), [w for line in parsed for w in words(line.text)]
    share = whole(flag, every, trees)
    sentences = [sentence(flag, line, text, tree) for (line, text), tree in zip(units, trees)]
    line_ideas(flag, group_ideas(units, trees), every)
    block_sizes(flag, parsed)
    flag.problems.sort(key=lambda p: -p["severity"])
    return {"passed": not flag.problems, "loss": loss(flag, weights), "limits": limits, "defaults": LIMITS, "words": len(every),
            "hard_words": share, "values": flag.values, "sentences": sentences, "problems": flag.problems}


def report(result: dict, detail: bool = False) -> str:
    worst = {}
    for p in result["problems"]:
        worst.setdefault(p["rule"], {k: p[k] for k in ("value", "limit", "line") if p[k] is not None})
    rows = ["PASS" if result["passed"] else f"FAIL {json.dumps(worst)}"]
    if not detail:
        return rows[0]
    for p in result["problems"]:
        rows += ["", f"{'reply' if p['line'] is None else 'line ' + str(p['line'])}: {p['rule']} {p['value']}/{p['limit']}. {p['fix']}"]
        rows += [s["diagram"] for s in result["sentences"] if p["text"] and (s["line"], s["text"]) == (p["line"], p["text"])][:1]
    rows += ["", f"limits {json.dumps(result['limits'])}", f"defaults {json.dumps(result['defaults'])}"]
    return "\n".join(rows)
