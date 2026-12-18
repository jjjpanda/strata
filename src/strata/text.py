import re
from dataclasses import dataclass, field

from .constants import (
    CODE_INLINE_WORDS,
    CODE_LINE_SIGNS,
    CODE_LINE_WORDS,
    DRAWING_LETTERS,
)

OPEN_FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
CLOSE_FENCE = re.compile(r"^\s*(`{3,}|~{3,})[ \t]*$")
ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+")
QUOTE = re.compile(r"^\s*(?:>\s?)+")
TREE = re.compile(r"^[\s│├└─┬┴┼┌┐┘╰╭|`'+\\-]*[│├└─┬┴┼┌┐┘╰╭][\s│├└─┬┴┼┌┐┘╰╭-]*")
LINK = re.compile(r"!?\[([^\]]*)\]\((?:<[^>\n]*>|[^\s)]*|[^)\n]*[/\\][^)\n]*\.[A-Za-z0-9]{1,8}(?:#[^\s)]*)?)\)")
WIKI = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")
DATA = re.compile(r"^\s*[\[{]\s*[\"{\[]")
STRING = re.compile(r'"((?:[^"\\]|\\.)*)"')
URL = re.compile(r"<?https?://[^\s`]+>?")
CODE = re.compile(r"`[^`\n]+`")
QUOTED = re.compile(r'"([^"]*\s[^"]*)"|“([^”]*\s[^”]*)”')
LABEL_START, LABEL_END = "\ue002", "\ue003"
LABEL_SPAN = re.compile(rf"{LABEL_START}[^{LABEL_END}]*{LABEL_END}")
ARROW = re.compile(r"\s*(?:->|→|=>|⇒|<-|←)\s*")
BOLD = r"(?P<mark>\*{2,3}|_{2,3})(?=\S)(?:(?!(?P=mark)).)*"
BOLD_WORDS = re.compile(r"(\*{2,3}|_{2,3})(?=[^\s*_])(.+?)(?<=[^\s*_])\1")
BOLD_LINE = re.compile(rf"^\s*{BOLD}\S(?P=mark)\s*$")
LABEL = re.compile(rf"^(?:\[[ xX]\])?(?P<lead>[^\w*\[`]*)(?P<name>{BOLD}(?:[.:!?](?P=mark)|\S(?P=mark)(?:\s*:|\s+[—–-])))(?=\s+\S)")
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
    label: bool = False

    def __post_init__(self):
        if self.text.startswith(LABEL_START) and self.text.endswith(LABEL_END):
            self.label = True
        if LABEL_START in self.text or LABEL_END in self.text:
            self.text = self.text.replace(LABEL_START, "").replace(LABEL_END, "")
            self.spans = [(n, part.replace(LABEL_START, "").replace(LABEL_END, "")) for n, part in self.spans]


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


def labelled(text: str) -> str:
    found = LABEL.match(text)
    if not found or any(m.start() < found.end() < m.end() for pat in (LINK, CODE) for m in pat.finditer(text)):
        return clean(text)
    return f"{found['lead']}{LABEL_START}{clean(found['name'])}{LABEL_END} {clean(text[found.end():])}"


def drawing(line: str) -> bool:
    shown = [c for c in BOLD_WORDS.sub(r"\2", line) if not c.isspace()]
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


def line_kind(line: str, opens: bool) -> str:
    if HEADING.match(line) or (opens and BOLD_LINE.match(line)):
        return "heading"
    return "item" if ITEM.match(line) or TREE.match(line) else "prose"


def _split_plain(text: str, base: int):
    for p_start, part in iter_split(ARROW, text):
        for s_start, seg in iter_split(SENTENCE, part):
            yield base + p_start + s_start, seg


def _split_segments(text: str):
    pos = 0
    for m in LABEL_SPAN.finditer(text):
        yield from _split_plain(text[pos:m.start()], pos)
        yield m.start(), m.group(0)
        pos = m.end()
    yield from _split_plain(text[pos:], pos)


def _split_located(text: str) -> list[tuple[int, str]]:
    out = []
    for start, seg in _split_segments(text):
        flat = " ".join(seg.split())
        if words(flat):
            out.append((start + (len(seg) - len(seg.lstrip())), flat))
    return out


def _quote_gaps(text: str) -> tuple[str, list[tuple[int, int]]]:
    gaps: list[tuple[int, int]] = []
    shift = 0
    for m in QUOTED.finditer(text):
        nl_count = m.group(0).count("\n")
        delta = (m.end() - m.start()) - nl_count
        gaps.append((m.start() - shift + nl_count, delta))
        shift += delta
    outer = QUOTED.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    return outer, gaps


def source_offset(pos: int, gaps: list[tuple[int, int]]) -> int:
    shift = 0
    for cut, delta in gaps:
        if pos >= cut:
            shift += delta
        else:
            break
    return pos + shift


def read(number: int, raw: str, fenced: bool, code_block: bool = False, opens: bool = True) -> Line:
    line = WIKI.sub(r"\1", QUOTE.sub("", raw))
    if line.strip().startswith("|") or DATA.match(line):
        pieces = [clean(c) for c in cells(line)]
        sentences = [s for p in pieces for s in split(p)]
        return Line(number, "cell", " ".join(pieces), sentences, set(sentences))
    plain = not fenced and not drawing(line)
    line = line if plain else unplain(line, code_block)
    if not line.strip():
        return Line(number, "break", "")
    kind = line_kind(line, opens)
    text = labelled(TREE.sub("", ITEM.sub("", HEADING.sub("", line))))
    outer, gaps = _quote_gaps(text)
    items = [(source_offset(off, gaps), s) for off, s in _split_located(outer)]
    quoted = []
    for m in QUOTED.finditer(text):
        inner = m.group(1) or m.group(2)
        c_start = m.start(1) if m.group(1) is not None else m.start(2)
        for off, s in _split_located(inner):
            items.append((c_start + off, s))
            quoted.append(s)
    sentences = [s for _, s in sorted(items, key=lambda item: item[0])]
    return Line(number, kind, text, sentences, set(quoted), plain)


def indent_width(raw: str) -> int:
    col = 0
    for ch in raw:
        if ch == " ":
            col += 1
        elif ch == "\t":
            col += 4 - (col % 4)
        else:
            break
    return col


def _block_code_lines(raws: list[str], ranges: list[range] | list[list[int]]) -> set[int]:
    code_lines: set[int] = set()
    for r in ranges:
        nonempty = [raws[i] for i in r if raws[i].strip()]
        if nonempty and sum(is_code(line) for line in nonempty) * 2 >= len(nonempty):
            code_lines.update(r)
    return code_lines


def _fenced_ranges(raws: list[str]) -> tuple[set[int], set[int], set[int]]:
    fence_set: set[int] = set()
    ranges: list[range] = []
    opened: tuple[str, int, int] | None = None
    for i, raw in enumerate(raws):
        if opened is not None:
            m = CLOSE_FENCE.match(raw)
            if m and m.group(1)[0] == opened[0] and len(m.group(1)) >= opened[1]:
                fence_set.update((opened[2], i))
                ranges.append(range(opened[2] + 1, i))
                opened = None
        else:
            m = OPEN_FENCE.match(raw)
            if m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
                opened = (m.group(1)[0], len(m.group(1)), i)
    if opened is not None:
        fence_set.add(opened[2])
        ranges.append(range(opened[2] + 1, len(raws)))
    fenced_lines = {i for r in ranges for i in r}
    return fence_set, fenced_lines, _block_code_lines(raws, ranges)


def _pop_list_cols(raw: str, w: int, in_para: bool, list_cols: list[int]) -> None:
    if in_para and not (HEADING.match(raw) or QUOTE.match(raw) or ITEM.match(raw)):
        return
    while list_cols and w < list_cols[-1]:
        list_cols.pop()


def _step_non_code(raw: str, w: int, list_cols: list[int]) -> bool:
    m_item = ITEM.match(raw)
    if m_item:
        col = len(m_item.group(0).expandtabs(4))
        while list_cols and col <= list_cols[-1]:
            list_cols.pop()
        list_cols.append(col)
        return True
    if HEADING.match(raw) or QUOTE.match(raw):
        if HEADING.match(raw) and w == 0:
            list_cols.clear()
        return False
    return True


def _indented_code(raws: list[str], skip: set[int]) -> tuple[set[int], set[int]]:
    indented: set[int] = set()
    runs: list[list[int]] = []
    in_para = False
    in_code = False
    list_cols: list[int] = []
    for i, raw in enumerate(raws):
        if i in skip:
            in_para = in_code = False
            if raw.strip():
                _pop_list_cols(raw, indent_width(raw), in_para, list_cols)
            continue
        if not raw.strip():
            in_para = False
            continue
        w = indent_width(raw)
        _pop_list_cols(raw, w, in_para, list_cols)
        threshold = (list_cols[-1] + 4) if list_cols else 4
        if (in_code or not in_para) and w >= threshold:
            indented.add(i)
            if not in_code:
                runs.append([])
            runs[-1].append(i)
            in_code, in_para = True, False
        else:
            in_code = False
            in_para = _step_non_code(raw, w, list_cols)
    return indented, _block_code_lines(raws, runs)


def lines(markdown: str) -> list[Line]:
    raws = markdown.splitlines()
    fence_set, fenced_lines, fence_code = _fenced_ranges(raws)
    indented, indent_code = _indented_code(raws, fence_set | fenced_lines)
    code_lines = fence_code | indent_code
    out = []
    for number, raw in enumerate(raws, 1):
        idx = number - 1
        if idx in fence_set:
            out.append(Line(number, "break", ""))
        else:
            opens = not out or out[-1].kind != "prose"
            out.append(read(number, raw, idx in fenced_lines or idx in indented, idx in code_lines, opens))
    return out


def iter_split(pattern: re.Pattern, text: str):
    pos = 0
    for m in pattern.finditer(text):
        yield pos, text[pos:m.start()]
        pos = m.end()
    yield pos, text[pos:]


def located_units(text: str, run: list[Line], base: int, alone: bool) -> list[tuple[int, Unit]]:
    out = []
    for start, seg in _split_segments(text):
        row = base + text[:start].count("\n")
        spans = [(run[row + k].number, p.strip()) for k, p in enumerate(seg.split("\n")) if p.strip()]
        flat = " ".join(p for _, p in spans)
        if words(flat):
            offset = start + (len(seg) - len(seg.lstrip()))
            out.append((offset, Unit(spans[0][0], "prose", flat, spans, alone)))
    return out


def prose_units(run: list[Line]) -> list[Unit]:
    joined = "\n".join(line.text for line in run)
    outer, gaps = _quote_gaps(joined)
    items = [(source_offset(off, gaps), u) for off, u in located_units(outer, run, 0, False)]
    for m in QUOTED.finditer(joined):
        inner = m.group(1) or m.group(2)
        c_start = m.start(1) if m.group(1) is not None else m.start(2)
        base = joined[:m.start()].count("\n")
        for off, u in located_units(inner, run, base, True):
            items.append((c_start + off, u))
    return [u for _, u in sorted(items, key=lambda item: item[0])]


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
