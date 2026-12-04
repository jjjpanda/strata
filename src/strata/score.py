import json
import re
from collections import Counter
from pathlib import Path

from .text import blocks, lines, words
from .tree import Parser, Token

COMMON = set(Path(__file__).with_name("common.txt").read_text(encoding="utf-8").split())

LIMITS = {
    "reply_words": 150,
    "hard_words": 0.06,
    "sentence_words": 29,
    "line_ideas": 2,
    "idea_words": 7.0,
    "gap": 22,
    "block_words": 61,
    "block_lines": 4,
}


def syllables(word: str) -> int:
    w = word.lower()
    n = len(re.findall(r"[aeiouy]+", w)) - (w.endswith("e") and not w.endswith(("le", "ee", "ye")))
    n -= w.endswith("ed") and not w.endswith(("ted", "ded"))
    return max(n, 1)


def hard(token: Token) -> bool:
    w = token.form
    return (w.isalpha() and w[1:].islower() and token.upos != "PROPN" and syllables(w) >= 3
            and w.lower() not in COMMON and token.lemma not in COMMON)


def score(markdown: str, limits: dict | None = None, parser: Parser | None = None) -> dict:
    limits = {key: int(value) if isinstance(LIMITS.get(key), int) and float(value).is_integer() else value
              for key, value in {**LIMITS, **(limits or {})}.items()}
    parsed = lines(markdown)
    units = [(line, s) for line in parsed for s in line.sentences]
    trees = (parser or Parser()).parse([s for _, s in units])
    problems, values = [], dict.fromkeys(limits, 0)

    def flag(rule, line, value, fix, text=""):
        values[rule] = max(values.get(rule, 0), value)
        if value > limits[rule]:
            problems.append({"rule": rule, "line": line, "value": value, "limit": limits[rule],
                             "fix": fix, "text": text, "severity": value / limits[rule]})

    every = [w for line in parsed for w in words(line.text)]
    tokens = [t for tree in trees for t in tree.tokens if t.form.isalpha()]
    difficult = Counter(t.form.lower() for t in tokens if hard(t))
    share = round(sum(difficult.values()) / len(tokens), 2) if tokens else 0
    flag("reply_words", None, len(every), "Cut the reply to what the user needs.")
    flag("hard_words", None, share,
         f"Use short common words instead of: {', '.join(w for w, _ in difficult.most_common(5))}.")

    sentences, ideas = [], {}
    for (line, text), tree in zip(units, trees):
        count, (gap, word, head) = len(words(text)), tree.gap()
        sentences.append({"line": line.number, "kind": line.kind, "text": text, "words": count,
                          "clauses": tree.count(), "gap": gap, "diagram": tree.diagram()})
        flag("sentence_words", line.number, count, "Split it into short lines.", text)
        flag("gap", line.number, gap, f"Put '{word}' next to '{head}'.", text)
        key = (line.number, text if text in line.alone else "")
        count, worst = ideas.get(key, (0, None))
        ideas[key] = (count + tree.count(), worst if worst and worst[0].count() >= tree.count() else (tree, text))

    for (number, _), (count, (tree, text)) in ideas.items():
        flag("line_ideas", number, count,
             f"Put one idea on each line. Break before '{tree.split_point()}'. Use a new line, a bullet or an arrow."
             if tree.count() > 1 else "Put each sentence on its own line.", text)
    total = sum(count for count, _ in ideas.values())
    flag("idea_words", None, round(len(every) / total, 2) if total else 0, "Cut words that do not add to an idea.")

    for block in blocks(parsed):
        span = f"lines {block[0].number}-{block[-1].number}"
        flag("block_words", block[0].number, sum(len(words(l.text)) for l in block),
             f"Break {span} into bullets or short lines.")
        flag("block_lines", block[0].number, len(block), f"Add a blank line or bullets inside {span}.")

    problems.sort(key=lambda p: -p["severity"])
    return {"passed": not problems, "limits": limits, "defaults": LIMITS, "words": len(every), "hard_words": share,
            "values": values, "sentences": sentences, "problems": problems}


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
