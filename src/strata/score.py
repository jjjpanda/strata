import json
import re
from collections import Counter
from pathlib import Path

from . import coref, macro
from .constants import HARD_EXAMPLES, HARD_MIN_WORDS, HARD_SYLLABLES, IDEA_MIN_WORDS, LIMITS, LOSS_BELOW
from .markdown import code_terms
from .text import Unit, blocks, lines, units, words
from .tree import Parser, Token, Tree

PAUSE = re.compile(r"[,;:()\u2013\u2014]|\s-\s")
COMMON = set(Path(__file__).with_name("common.txt").read_text(encoding="utf-8").split())


def syllables(word: str) -> int:
    w = word.lower()
    n = len(re.findall(r"[aeiouy]+", w)) - (w.endswith("e") and not w.endswith(("le", "ee", "ye")))
    n -= w.endswith("ed") and not w.endswith(("ted", "ded"))
    return max(n, 1)


def parts(token: Token) -> list[tuple[str, str]]:
    forms = token.form.lower().split("-")
    lemmas = token.lemma.lower().split("-")
    if len(lemmas) != len(forms):
        lemmas = forms
    return [(w, lm) for w, lm in zip(forms, lemmas, strict=True) if w.isalpha()]


def hard(word: str, lemma: str) -> bool:
    return syllables(word) >= HARD_SYLLABLES and word not in COMMON and lemma not in COMMON


class Flags:
    def __init__(self, limits: dict):
        self.limits, self.problems, self.values = limits, [], dict.fromkeys(limits, 0)

    def __call__(self, rule, line, value, fix, text=""):
        self.values[rule] = max(self.values.get(rule, 0), value)
        limit = self.limits[rule]
        if value > limit:
            severity = value / limit if limit > 0 else 1 + value / (LIMITS.get(rule) or 1)
            self.problems.append({"rule": rule, "line": line, "value": value, "limit": limit,
                                  "fix": fix, "text": text, "severity": severity})


def whole(flag: Flags, every: list[str], trees: list, terms: list[str]) -> tuple[float, int]:
    items = [item for tree in trees for t in tree.tokens for item in parts(t)]
    difficult = Counter(w for w, lm in items if hard(w, lm))
    share = sum(difficult.values()) / max(len(items), HARD_MIN_WORDS)
    flag("reply_words", None, len(every), "Cut the reply to what the user needs.")
    flag("hard_words", None, share,
         f"Use short common words instead of: {', '.join(w for w, _ in difficult.most_common(HARD_EXAMPLES))}.")
    top = ", ".join(term for term, _ in Counter(terms).most_common(HARD_EXAMPLES))
    flag("code_spans", None, len(terms), f"Cut inline code terms or use plain words: {top}.")
    return share, len(items)


def idea_count(unit: Unit, tree: Tree) -> int:
    if unit.label and not any(t.rel == "nsubj" for t in tree.tokens):
        return 0
    return tree.count()


def clause_groups(unit: Unit, tree: Tree) -> tuple[list[list[int]], list[list]]:
    if len(unit.spans) == 1:
        return [[0]], [[]]
    ends, at = [], -1
    for _, part in unit.spans:
        at += 1 + len(part)
        ends.append(at)
    span_units = [[] for _ in unit.spans]
    k = 0
    for i, pos in enumerate(tree.offsets(unit.text), 1):
        while k + 1 < len(ends) and pos > ends[k]:
            k += 1
        if tree.token(i).rel not in ("punct", "cc"):
            span_units[k].append(tree.unit_of(i))
    groups = [[0]]
    for k in range(len(unit.spans) - 1):
        a, b = span_units[k], span_units[k + 1]
        if a and b and a[-1] != b[0] and set(a).isdisjoint(b):
            groups.append([k + 1])
        else:
            groups[-1].append(k + 1)
    return groups, span_units


def sentence(flag: Flags, unit: Unit, tree: Tree, groups: list[list[int]]) -> dict:
    count, (gap, word, head) = len(words(unit.text)), tree.gap()
    flag("sentence_words", unit.line, count, "Split it into short lines.", unit.text)
    chunks = [" ".join(unit.spans[k][1] for k in g) for g in groups]
    parts = [p for c in chunks for p in PAUSE.split(c)]
    breath = max(parts, key=lambda part: len(words(part)))
    flag("breath_words", unit.line, len(words(breath)),
         f"Add a pause in '{' '.join(words(breath)[:4])} ...': a comma, a new line or a bullet.", unit.text)
    flag("gap", unit.line, gap, f"Put '{word}' next to '{head}'.", unit.text)
    return {"line": unit.line, "kind": unit.kind, "text": unit.text, "words": count,
            "clauses": idea_count(unit, tree), "gap": gap, "diagram": tree.diagram()}


def group_ideas(parsed_units: list[Unit], trees: list[Tree], grouped: list) -> dict:
    ideas = {}
    for unit, tree, (groups, span_units) in zip(parsed_units, trees, grouped):
        for g in groups:
            line_no = unit.spans[g[0]][0]
            g_count = idea_count(unit, tree) if len(groups) == 1 else max(len({cu for k in g for cu in span_units[k]}), 1)
            key = (line_no, id(unit) if unit.alone else 0)
            count, worst = ideas.get(key, (0, None))
            ideas[key] = (count + g_count, worst if worst and worst[0] >= g_count else (g_count, tree, unit.text))
    return ideas


def line_ideas(flag: Flags, ideas: dict, total: int, every: list[str]) -> None:
    for (number, _), (count, (worst_count, tree, text)) in ideas.items():
        flag("line_ideas", number, count,
             f"Put one idea on each line. Break before '{tree.split_point()}'. Use a new line, a bullet or an arrow."
             if worst_count > 1 else "Put each sentence on its own line.", text)
    if len(every) >= IDEA_MIN_WORDS:
        flag("idea_words", None, len(every) / max(total, 1), "Cut words that do not add to an idea.")


def block_sizes(flag: Flags, parsed: list) -> None:
    for block in blocks(parsed):
        span = f"lines {block[0].number}-{block[-1].number}"
        flag("block_words", block[0].number, sum(len(words(line.text)) for line in block),
             f"Break {span} into bullets or short lines.")
        flag("block_lines", block[0].number, len(block), f"Add a blank line or bullets inside {span}.")


def ratio(value: float, limit: float) -> float:
    if limit > 0:
        return min(value / limit, 1)
    return 1.0 if value > limit else 0.0


def loss(flag: Flags) -> float:
    excess = sum(p["severity"] - 1 for p in flag.problems)
    below = sum(ratio(value, flag.limits[rule]) for rule, value in flag.values.items())
    return round(excess + LOSS_BELOW * below, 3)


def score(
    markdown: str,
    limits: dict | None = None,
    parser: Parser | None = None,
    coref_url: str | None = None,
    coref_data: dict | None = None,
) -> dict:
    limits = {key: int(value) if isinstance(LIMITS.get(key), int) and float(value).is_integer() else value
              for key, value in {**LIMITS, **(limits or {})}.items()}
    parsed = lines(markdown)
    parsed_units = units(parsed)
    trees = (parser or Parser()).parse([u.text for u in parsed_units])
    if coref_data is None and parsed_units:
        coref_data = coref.predict(markdown, url=coref_url)
    macro_res, clauses = macro.analyze(markdown, parsed_units, trees, coref_data, COMMON)
    grouped = [clause_groups(u, t) for u, t in zip(parsed_units, trees)]
    flag, every = Flags(limits), [w for line in parsed for w in words(line.text)]
    terms = code_terms(markdown)
    share, counted = whole(flag, every, trees, terms)
    sentences = [sentence(flag, u, t, groups) for u, t, (groups, _) in zip(parsed_units, trees, grouped)]
    line_ideas(flag, group_ideas(parsed_units, trees, grouped), sum(map(idea_count, parsed_units, trees)), every)
    block_sizes(flag, parsed)
    names = ", ".join(macro_res["peak_topics"][:6])
    fix_text = f"{macro_res['peak_live']} topics open at once ({names}). Finish one before starting another, or cut side threads."
    flag("peak_live", macro_res["peak_line"], macro_res["peak_live"], fix_text)
    flag.problems.sort(key=lambda p: -p["severity"])
    questions = sum(s["text"].rstrip().endswith("?") for s in sentences)
    return {"passed": not flag.problems, "loss": loss(flag), "limits": limits, "defaults": LIMITS, "words": len(every),
            "hard_words": share, "counted_words": counted, "code_terms": terms, "questions": questions,
            "values": flag.values, "sentences": sentences, "clauses": clauses, "problems": flag.problems, "macro": macro_res}


def shown(value):
    return round(value, 4) if isinstance(value, float) else value


def outline(result: dict) -> str:
    rows = []
    for number, c in enumerate(result["clauses"], 1):
        parent = "" if c["parent"] is None else f" ->{c['parent'] + 1}"
        topics = f" [{', '.join(c['topics'])}]" if c["topics"] else ""
        rows.append(f"{number}. L{c['line']} {c['role']} {c['words']}w{parent}{topics}: {c['text']}")
    return "\n".join(rows)


def report(result: dict, detail: bool = False) -> str:
    worst = {}
    for p in result["problems"]:
        worst.setdefault(p["rule"], {k: shown(p[k]) for k in ("value", "limit", "line") if p[k] is not None})
    rows = ["PASS" if result["passed"] else f"FAIL {json.dumps(worst)}"]
    if not detail:
        return rows[0]
    for p in result["problems"]:
        rows += ["", f"{'reply' if p['line'] is None else 'line ' + str(p['line'])}: {p['rule']} {shown(p['value'])}/{p['limit']}. {p['fix']}"]
        rows += [s["diagram"] for s in result["sentences"] if p["text"] and (s["line"], s["text"]) == (p["line"], p["text"])][:1]
    macro_res = result.get("macro", {})
    if macro_res.get("topics_count"):
        spans = ", ".join(f"{tp['label']} (L{tp['first_line']}-L{tp['last_line']})" for tp in macro_res["topics"])
        rows += ["", f"macro [{macro_res['source']}] peak_live={macro_res['peak_live']} topic_jump={macro_res['topic_jump']}: {spans}"]
    rows += ["", f"counts clauses={len(result.get('clauses', []))} code_spans={len(result.get('code_terms', []))} questions={result.get('questions', 0)}"]
    rows += ["", f"limits {json.dumps(result['limits'])}", f"defaults {json.dumps(result['defaults'])}"]
    return "\n".join(rows)
