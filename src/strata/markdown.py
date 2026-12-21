import re

import mistune

from .text import LINK, TREE, WIKI

STYLES = {"strong": "bold", "emphasis": "italic", "strikethrough": "strike", "link": "link", "image": "link"}
SPACED_LINK = r"(?=!?\[[^\[\]]*\]\([^()<\"\n]* [^()\n]*\))" + LINK.pattern
TREE_BREAK = r"(?:\\| *)\n[ \t]+(?=" + TREE.pattern.removeprefix("^") + ")"
WIKI_INLINE = mistune.InlineParser()
WIKI_INLINE.rules = ["escape", "codespan"]


def parse_ref(inline, match, state) -> int:
    wiki = WIKI.fullmatch(match[0].lstrip("!"))
    ref = wiki or LINK.fullmatch(match[0])
    child = state.copy()
    child.src = ref[1]
    child.in_link = True
    state.append_token({"type": "link", "children": (WIKI_INLINE if wiki else inline).render(child)})
    return match.end()


def parse_tree_break(inline, match, state) -> int:
    state.append_token({"type": "softbreak"})
    state.append_token({"type": "text", "raw": match[0].partition("\n")[2]})
    return match.end()


def dedent(tokens: list[dict]) -> None:
    for token in tokens:
        if text := token.get("text"):
            indent = len(text) - len(text.lstrip(" "))
            token["text"] = re.sub(rf"(?m)^ {{0,{indent}}}", "", text)
        dedent(token.get("children", []))


def trees(md) -> None:
    md.inline.register("tree_break", TREE_BREAK, parse_tree_break, before="linebreak", start_chars=("\n", "\\"))
    md.before_render_hooks.append(lambda _, state: dedent(state.tokens))


def refs(md) -> None:
    md.inline.register("ref", f"!?{WIKI.pattern}|{SPACED_LINK}", parse_ref, before="link", start_chars=("!", "["))


PARSE = mistune.create_markdown(renderer=None, plugins=["strikethrough", refs, trees])


def style(base: str, kind: str) -> str:
    tag = STYLES.get(kind, base)
    if base in ("link", "strike"):
        return base
    if {base, tag} in ({"bold", "italic"}, {"bold_italic", "bold"}, {"bold_italic", "italic"}):
        return "bold_italic"
    return tag


def inline_spans(tokens: list[dict], base: str = ""):
    for token in tokens:
        kind = token["type"]
        if "children" in token:
            yield from inline_spans(token["children"], style(base, kind))
        elif kind in ("softbreak", "linebreak"):
            yield "\n", base
        else:
            yield token["raw"], "code" if kind == "codespan" else base


def prefix_spans(parts, first: str, rest: str, prefix_tag: str):
    prefix, fresh = first, True
    for text, tag in parts:
        for line in text.splitlines(keepends=True):
            if fresh:
                yield prefix, prefix_tag
                prefix = rest
            yield line, tag
            fresh = line.endswith("\n")


def list_spans(token: dict, base: str):
    attrs = token["attrs"]
    for number, item in enumerate(token["children"], attrs.get("start", 1)):
        marker = f"{number}{token['bullet']} " if attrs["ordered"] else "• "
        parts = block_spans(item["children"] or [{"type": "blank_line"}], base)
        yield from prefix_spans(parts, marker, " " * len(marker), "bullet")


def block_spans(tokens: list[dict], base: str = ""):
    previous = ""
    for token in tokens:
        kind = token["type"]
        if previous == "list" and kind != "blank_line":
            yield "\n", base
        previous = kind
        if kind == "list":
            yield from list_spans(token, base)
        elif kind == "block_quote":
            yield from prefix_spans(block_spans(token["children"], "quote"), "│ ", "│ ", "quote_bar")
        elif "children" in token:
            tag = "heading" if kind == "heading" else base
            yield from inline_spans(token["children"], tag)
            yield "\n", tag
        elif kind == "blank_line":
            yield "\n", base
        elif kind == "thematic_break":
            yield "---\n", base
        else:
            tag = "code" if kind == "block_code" else base
            for line in token["raw"].splitlines() or [""]:
                yield line + "\n", tag


def _code_terms(tokens: list[dict]) -> list[str]:
    out = []
    for token in tokens:
        if token["type"] == "codespan":
            out.append(token["raw"])
        elif "children" in token:
            out.extend(_code_terms(token["children"]))
    return out


def code_terms(markdown: str) -> list[str]:
    return _code_terms(PARSE(markdown))


def spans(markdown: str) -> list[tuple[str, str]]:
    return list(block_spans(PARSE(markdown)))
