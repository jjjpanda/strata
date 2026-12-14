import re
from dataclasses import dataclass, field

from .constants import (
    CODE_INLINE_WORDS,
    CODE_LINE_SIGNS,
    CODE_LINE_WORDS,
    DRAWING_LETTERS,
)

FENCE = re.compile(r"^\s*(```|~~~)")
ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+")
QUOTE = re.compile(r"^\s*(?:>\s?)+")
TREE = re.compile(r"^[\s│├└─┬┴┼┌┐┘╰╭|`'+\\-]*[│├└─┬┴┼┌┐┘╰╭][\s│├└─┬┴┼┌┐┘╰╭-]*")
LINK = re.compile(r"!?\[([^\]]*)\]\((?:<[^>\n]*>|[^\s)]*|[^)\n]*[/\\][^)\n]*\.[A-Za-z0-9]{1,8}(?:#[^\s)]*)?)\)")
WIKI = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")
DATA = re.compile(r"^\s*[\[{]\s*[\"{\[]")
STRING = re.compile(r'"((?:[^"\\]|\\.)*)"')
URL = re.compile(r"<?https?://\S+>?")
CODE = re.compile(r"`[^`\n]+`")
QUOTED = re.compile(r'"([^"]*\s[^"]*)"|“([^”]*\s[^”]*)”')
ARROW = re.compile(r"\s*(?:->|→|=>|⇒|<-|←)\s*")
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=\S)")
WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*|\d+(?:[.,]\d+)*%?")
SYMBOLS = re.compile(r"[─-╿]+|[-+=|*_~#<>^/\\]{3,}")
SIGN = re.compile(
    r"[={}\\]|\w\(|[);]\s*$|\w{2,}\.\w{2,}|&&|\|\||>>|(?<!\S)--?[A-Za-z][A-Za-z0-9-]*|[A-Za-z0-9]+_[A-Za-z0-9]+|~/|(?<!\S)/[A-Za-z0-9-]+|(?<!\S)\.[A-Za-z][A-Za-z0-9_-]+"
)
OPEN = re.compile(r"[({]\s*$")


@dataclass
class Line:
    number: int
    kind: str
    text: str
    sentences: list[str] = field(default_factory=list)
    alone: set[str] = field(default_factory=set)
    plain: bool = False


@dataclass
class Unit:
    line: int
    kind: str
    text: str
    spans: list[tuple[int, str]]
    alone: bool = False


def words(text: str) -> list[str]:
    return WORD.findall(text)


def inline_code(match: re.Match) -> str:
    inner = match.group(0)[1:-1]
    if len(words(inner)) < CODE_INLINE_WORDS or drawing(inner) or len(SIGN.findall(inner)) >= CODE_LINE_SIGNS or OPEN.search(inner):
        return "code"
    return inner


def clean(text: str) -> str:
    text = CODE.sub(inline_code, URL.sub("link", LINK.sub(r"\1", text)))
    return " ".join(text.replace("*", "").replace("__", "").split())


def drawing(line: str) -> bool:
    shown = [c for c in line if not c.isspace()]
    return bool(shown) and sum(c.isalpha() for c in shown) < len(shown) * DRAWING_LETTERS


def split(text: str) -> list[str]:
    return [s for part in ARROW.split(text) for s in SENTENCE.split(part) if words(s)]


def cells(line: str) -> list[str]:
    if DATA.match(line):
        return STRING.findall(line)
    return line.strip().strip("|").split("|")


def is_code(line: str) -> bool:
    cleaned = SYMBOLS.sub(" ", line)
    w = words(cleaned)
    if not w or drawing(cleaned) or len(SIGN.findall(cleaned)) >= CODE_LINE_SIGNS or OPEN.search(cleaned):
        return True
    return len(w) < CODE_LINE_WORDS and (
        bool(SIGN.search(cleaned)) or any(ch in cleaned for ch in "_:/") or (len(w) <= 2 and cleaned.strip().endswith((";", ",")))
    )


def unplain(line: str, code_block: bool) -> str:
    cleaned = SYMBOLS.sub(" ", line)
    if is_code(line) or (code_block and len(words(cleaned)) < CODE_LINE_WORDS):
        return ""
    return cleaned


def line_kind(line: str) -> str:
    if HEADING.match(line):
        return "heading"
    return "item" if ITEM.match(line) or TREE.match(line) else "prose"


def read(number: int, raw: str, fenced: bool, code_block: bool = False) -> Line:
    line = WIKI.sub(r"\1", QUOTE.sub("", raw))
    if line.strip().startswith("|") or DATA.match(line):
        pieces = [clean(c) for c in cells(line)]
        sentences = [s for p in pieces for s in split(p)]
        return Line(number, "cell", " ".join(pieces), sentences, set(sentences))
    plain = not fenced and not drawing(line)
    line = line if plain else unplain(line, code_block)
    if not line.strip():
        return Line(number, "break", "")
    kind = line_kind(line)
    text = clean(TREE.sub("", ITEM.sub("", HEADING.sub("", line))))
    quoted = [s for m in QUOTED.finditer(text) for s in split(m.group(1) or m.group(2))]
    outer = " ".join(QUOTED.sub("", text).split())
    return Line(number, kind, text, split(outer) + quoted, set(quoted), plain)


def lines(markdown: str) -> list[Line]:
    raws = markdown.splitlines()
    fences = [i for i, raw in enumerate(raws) if FENCE.match(raw)]
    pairs = list(zip(fences[0::2], fences[1::2]))
    fence_set = {i for pair in pairs for i in pair}
    code_lines = set()
    for start, end in pairs:
        nonempty = [raws[i] for i in range(start + 1, end) if raws[i].strip()]
        if nonempty and sum(is_code(r) for r in nonempty) * 2 >= len(nonempty):
            code_lines.update(range(start + 1, end))
    out, fenced = [], False
    for number, raw in enumerate(raws, 1):
        if number - 1 in fence_set:
            fenced = not fenced
            out.append(Line(number, "break", ""))
        else:
            out.append(read(number, raw, fenced, (number - 1) in code_lines))
    return out


def iter_split(pattern: re.Pattern, text: str):
    pos = 0
    for m in pattern.finditer(text):
        yield pos, text[pos:m.start()]
        pos = m.end()
    yield pos, text[pos:]


def piece_units(text: str, run: list[Line], base: int, alone: bool) -> list[Unit]:
    out = []
    for p_start, part in iter_split(ARROW, text):
        for s_start, seg in iter_split(SENTENCE, part):
            row = base + text[:p_start + s_start].count("\n")
            spans = [(run[row + k].number, p.strip()) for k, p in enumerate(seg.split("\n")) if p.strip()]
            flat = " ".join(p for _, p in spans)
            if words(flat):
                out.append(Unit(spans[0][0], "prose", flat, spans, alone))
    return out


def prose_units(run: list[Line]) -> list[Unit]:
    joined = "\n".join(line.text for line in run)
    quoted = [u for m in QUOTED.finditer(joined)
              for u in piece_units(m.group(1) or m.group(2), run, joined[:m.start()].count("\n"), True)]
    outer = QUOTED.sub(lambda m: "\n" * m.group(0).count("\n"), joined)
    return piece_units(outer, run, 0, False) + quoted


def units(parsed: list[Line]) -> list[Unit]:
    out, run = [], []
    for line in parsed:
        if line.kind == "prose":
            run.append(line)
        else:
            if run:
                out.extend(prose_units(run))
                run = []
            if line.kind != "break":
                out.extend(Unit(line.number, line.kind, s, [(line.number, s)], s in line.alone) for s in line.sentences)
    if run:
        out.extend(prose_units(run))
    return out


def blocks(parsed: list[Line]) -> list[list[Line]]:
    out, current = [], None
    for line in parsed:
        if line.kind == "break":
            current = None
        elif current is None:
            current = [line]
            out.append(current)
        else:
            current.append(line)
    return out
