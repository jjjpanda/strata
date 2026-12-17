import re

from .constants import SHAPE_MIN_WORDS, SHAPE_TIGHT_WORDS
from .markdown import spans
from .score import LIMITS, PAUSE
from .text import (
    ARROW,
    CODE,
    HEADING,
    ITEM,
    LINK,
    QUOTE,
    SENTENCE,
    URL,
    WIKI,
    blocks,
    lines,
    words,
)
from .tree import Parser, Tree

SLOT = re.compile(r"Ph(\d+)q")
KEEP = re.compile("|".join(p.pattern for p in (CODE, LINK, WIKI, URL, SLOT)))
EMPHASIS = {"bold", "italic", "bold_italic", "strike"}
MARKS = re.compile(r"[*_~]+")
OPENING = re.compile(r"(?:(?<![^\s(\[{])[*_~]+|[(\[{]\s*)+$")
TIGHT = {"acl", "ccomp", "csubj", "xcomp"}


def protect(text: str) -> tuple[str, list[str]]:
    kept = []

    def slot(match):
        kept.append(match.group(0))
        return f"Ph{len(kept) - 1}q"

    return KEEP.sub(slot, text), kept


def tight(tree: Tree, clause: int) -> bool:
    return tree.token(clause).rel in TIGHT and len(tree.span(clause)) < SHAPE_TIGHT_WORDS


def group(tree: Tree, i: int):
    clause = tree.owner[i]
    while clause and tight(tree, clause):
        clause = tree.parent(clause)
    return ("hidden", clause) if tree.hidden.get(clause, clause) <= i < clause else clause


def depth(tree: Tree, key) -> int:
    if isinstance(key, tuple):
        return depth(tree, key[1]) + 1
    token = tree.token(key)
    if token.head == 0:
        return 0
    return depth(tree, tree.parent(key)) + (token.rel != "conj")


def pieces(tree: Tree, sentence: str) -> list[tuple[int, str]]:
    starts, last = [], None
    for i, at in enumerate(tree.offsets(sentence), 1):
        if tree.token(i).rel == "punct" or MARKS.fullmatch(tree.token(i).form):
            continue
        if group(tree, i) != last:
            last = group(tree, i)
            starts.append([depth(tree, last), at if starts else 0, False])
        starts[-1][2] |= i in tree.clauses
    cuts = [uncut(sentence, at) for _, at, _ in starts] + [len(sentence)]
    out = [[d, sentence[at:end].strip(), head] for (d, _, head), at, end in zip(starts, cuts, cuts[1:])]
    return merged(out)


def uncut(sentence: str, at: int) -> int:
    before, after = sentence[:at], sentence[at:]
    if before and after and not before[-1].isspace() and not after[0].isspace():
        head = before.split()[-1]
        if SLOT.search(head + after.split(maxsplit=1)[0]):
            at -= len(head)
    opening = OPENING.search(sentence[:at])
    return opening.start() if opening else at


def merged(out: list[list]) -> list[tuple[int, str]]:
    for n in range(len(out) - 1, -1, -1):
        if len(out) > 1 and len(words(out[n][1])) < SHAPE_MIN_WORDS:
            other = n + 1 if n + 1 < len(out) else n - 1
            keep = out[n] if out[n][2] else out[other]
            pair = (out[n][1], out[other][1]) if other > n else (out[other][1], out[n][1])
            out[other] = [keep[0], " ".join(pair).strip(), keep[2]]
            del out[n]
    return [(d, text) for d, text, _ in out]


def nest(rows: list[tuple[int, str]]) -> list[tuple[int, str]]:
    out, top = [], -1
    for d, text in rows:
        top = min(d, top + 1)
        out.append((top, text))
    return out


def shaped_rows(tree: Tree, part: tuple[str, str, str], split: bool) -> list[tuple[int, str]]:
    lead, sentence, tail = part
    rows = pieces(tree, sentence) if split and tree.count() > 1 else [(0, sentence.strip())]
    rows[0] = (rows[0][0], lead + rows[0][1])
    return [*rows[:-1], (rows[-1][0], rows[-1][1] + tail)]


def emphasized(text: str) -> list[tuple[str, str]]:
    return [(char, tag) for part, tag in spans(text.strip()) if tag in EMPHASIS for char in part]


def intact(raw: str, texts: list[str]) -> bool:
    if any(text.count("`") % 2 for text in texts):
        return False
    return emphasized(ITEM.sub("", raw)) == [pair for text in texts for pair in emphasized(text)]


def reflow(raw: str, trees: list[Tree], sentences: list[tuple[str, str, str]], split: bool, kept: list[str]) -> list[str] | None:
    lead = ITEM.match(raw)
    indent = re.match(r"\s*", raw).group(0)
    rows = [row for tree, part in zip(trees, sentences) for row in shaped_rows(tree, part, split)]
    if [int(n) for _, text in rows for n in SLOT.findall(text)] != list(range(len(kept))):
        return None
    if lead:
        rows = rows[:1] + [(d + 1, text) for d, text in rows[1:]]
    rows = [(d, SLOT.sub(lambda m: kept[int(m.group(1))], text)) for d, text in nest(rows)]
    if not intact(raw, [text for _, text in rows]):
        return None
    if lead:
        base = indent + " " * (len(lead.group(0)) - len(indent))
        return [f"{lead.group(0)}{rows[0][1]}"] + [f"{base}{'  ' * (d - 1)}- {text}" for d, text in rows[1:]]
    return [f"{indent}{'  ' * d}- {text}" for d, text in rows]


def editable(raw: str) -> bool:
    return not (QUOTE.match(raw) or HEADING.match(raw) or ARROW.search(raw))


def crowded(every: list, limits: dict) -> set[int]:
    full = [b for b in blocks(every)
            if sum(len(words(line.text)) for line in b) > limits["block_words"] or len(b) > limits["block_lines"]]
    return {line.number for b in full for line in b}


def with_tails(body: str) -> list[tuple[str, str, str]]:
    out, lead = [], ""
    for piece in SENTENCE.split(body):
        if words(piece):
            out.append((lead, piece, ""))
            lead = ""
        elif out:
            out[-1] = (*out[-1][:2], f"{out[-1][2]} {piece}")
        else:
            lead += f"{piece} "
    return out


def work(every: list, raws: list[str]) -> dict:
    out = {}
    for line in every:
        raw = raws[line.number - 1]
        if line.plain and line.kind in ("prose", "item") and editable(raw):
            body, kept = protect(ITEM.sub("", raw).strip())
            out[line.number] = (raw, with_tails(body), kept)
    return out


def needs_split(trees: list[Tree], sentences: list[str], limits: dict) -> bool:
    breaths = (len(words(part)) for s in sentences for part in PAUSE.split(s))
    return sum(t.count() for t in trees) > limits["line_ideas"] or max(breaths, default=0) > limits["breath_words"]


def fix(markdown: str, limits: dict | None = None, parser: Parser | None = None) -> str:
    limits = {**LIMITS, **(limits or {})}
    raws, every = markdown.splitlines(), lines(markdown)
    full, todo = crowded(every, limits), work(every, raws)
    trees = iter((parser or Parser()).parse([s for _, sentences, _ in todo.values() for _, s, _ in sentences]))
    for number, (raw, sentences, kept) in todo.items():
        shaped = [next(trees) for _ in sentences]
        split = needs_split(shaped, [s for _, s, _ in sentences], limits)
        if split or (number in full and (len(sentences) > 1 or not ITEM.match(raw))):
            raws[number - 1] = "\n".join(reflow(raw, shaped, sentences, split, kept) or [raw])
    return "\n".join(raws) + ("\n" if markdown.endswith("\n") else "")
