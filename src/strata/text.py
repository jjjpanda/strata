import re
from dataclasses import dataclass, field

from .constants import CODE_LINE_SIGNS, CODE_LINE_WORDS, DRAWING_LETTERS

FENCE = re.compile(r"^\s*(```|~~~)")
ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+")
QUOTE = re.compile(r"^\s*(?:>\s?)+")
TREE = re.compile(r"^[\s│├└─┬┴┼┌┐┘╰╭|`'+\\-]*[│├└─┬┴┼┌┐┘╰╭][\s│├└─┬┴┼┌┐┘╰╭-]*")
LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
WIKI = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")
DATA = re.compile(r"^\s*[\[{]\s*[\"{\[]")
STRING = re.compile(r'"((?:[^"\\]|\\.)*)"')
URL = re.compile(r"<?https?://\S+>?")
CODE = re.compile(r"`[^`\n]+`")
QUOTED = re.compile(r'"([^"]*\s[^"]*)"|“([^”]*\s[^”]*)”')
ARROW = re.compile(r"\s*(?:->|→|=>|⇒|<-|←)\s*")
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=\S)")
WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*|\d+(?:[.,]\d+)*%?")
SYMBOLS = re.compile(r"[─-╿]+|[-+=|*_~#<>^/\\]{2,}")
SIGN = re.compile(r"[={}\\]|\w\(|[);]\s*$|\w{2,}\.\w{2,}")
OPEN = re.compile(r"[({]\s*$")


@dataclass
class Line:
    number: int
    kind: str
    text: str
    sentences: list[str] = field(default_factory=list)
    alone: set[str] = field(default_factory=set)


def words(text: str) -> list[str]:
    return WORD.findall(text)


def clean(text: str) -> str:
    text = CODE.sub("code", URL.sub("link", LINK.sub(r"\1", text)))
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


def lines(markdown: str) -> list[Line]:
    raws = markdown.splitlines()
    fences = [i for i, raw in enumerate(raws) if FENCE.match(raw)]
    fences = set(fences[:len(fences) // 2 * 2])
    out, fenced = [], False
    for number, raw in enumerate(raws, 1):
        if number - 1 in fences:
            fenced = not fenced
            out.append(Line(number, "break", ""))
            continue
        line = WIKI.sub(r"\1", QUOTE.sub("", raw))
        if line.strip().startswith("|") or DATA.match(line):
            pieces = [clean(c) for c in cells(line)]
            sentences = [s for p in pieces for s in split(p)]
            out.append(Line(number, "cell", " ".join(pieces), sentences, set(sentences)))
            continue
        if fenced or drawing(line):
            line = SYMBOLS.sub(" ", line)
            if len(words(line)) < CODE_LINE_WORDS or len(SIGN.findall(line)) >= CODE_LINE_SIGNS or OPEN.search(line):
                line = ""
        if not line.strip():
            out.append(Line(number, "break", ""))
            continue
        kind = "heading" if HEADING.match(line) else "item" if ITEM.match(line) or TREE.match(line) else "prose"
        text = clean(TREE.sub("", ITEM.sub("", HEADING.sub("", line))))
        quoted = [s for m in QUOTED.finditer(text) for s in split(m.group(1) or m.group(2))]
        out.append(Line(number, kind, text, split(QUOTED.sub("quote", text)) + quoted, set(quoted)))
    return out


def blocks(parsed: list[Line]) -> list[list[Line]]:
    out, current = [], None
    for line in parsed:
        if line.kind in ("break", "heading", "cell"):
            current = None
        elif line.kind == "item" or current is None:
            current = [line]
            out.append(current)
        else:
            current.append(line)
    return out
