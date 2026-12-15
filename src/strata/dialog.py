import ctypes
import ctypes.wintypes
import re
import sys

import mistune

from .constants import TIMEOUT_MS
from .text import LINK, TREE, WIKI

BG, PANEL, BORDER, FG, ACCENT, MUTED = "#18181b", "#27272a", "#3f3f46", "#f4f4f5", "#38bdf8", "#a1a1aa"
BUTTONS = (
    ("Skip", None, PANEL, MUTED, BORDER, FG),
    ("Bad", False, "#451a1a", "#fca5a5", "#7f1d1d", "#ffffff"),
    ("Good", True, "#143a24", "#86efac", "#166534", "#ffffff"),
)
STYLES = {"strong": "bold", "emphasis": "italic", "strikethrough": "strike", "link": "link", "image": "link"}
SPACED_LINK = r"(?=!?\[[^\[\]]*\]\([^()<\"\n]* [^()\n]*\))" + LINK.pattern
TREE_BREAK = r"(?:\\| *)\n[ \t]+(?=" + TREE.pattern.removeprefix("^") + ")"


def parse_ref(inline, match, state) -> int:
    ref = WIKI.fullmatch(match[0].lstrip("!")) or LINK.fullmatch(match[0])
    state.append_token({"type": "link", "children": [{"type": "text", "raw": ref[1]}]})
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


def spans(markdown: str) -> list[tuple[str, str]]:
    return list(block_spans(PARSE(markdown)))


def work_area(root) -> tuple[int, int, int, int]:
    if sys.platform == "win32":
        rect = ctypes.wintypes.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
            return rect.left, rect.top, rect.right, rect.bottom
    return 0, 0, root.winfo_screenwidth(), root.winfo_screenheight() - 48


def dark_titlebar(hwnd: int) -> None:
    try:
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(ctypes.c_int(1)), 4)
    except Exception:
        pass


def show_no_activate(root, x: int, y: int, width: int, height: int, prev_fg: int = 0) -> None:
    root.geometry(f"{width}x{height}+{x}+{y}")
    root.update_idletasks()
    if sys.platform == "win32":
        user32 = ctypes.windll.user32
        hwnd = user32.GetParent(root.winfo_id()) or root.winfo_id()
        dark_titlebar(hwnd)
        root.attributes("-topmost", True)
        root.deiconify()
        root.update()
        if prev_fg and prev_fg != hwnd:
            user32.SetForegroundWindow(prev_fg)
        user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0010 | 0x0001 | 0x0002)
        return
    root.attributes("-topmost", True)
    root.deiconify()


def build_body(parent, root, markdown: str, prompt: str):
    import tkinter as tk
    from tkinter import font

    size = min(max(11, root.winfo_screenheight() // 84), 13)
    family = font.nametofont("TkDefaultFont").actual("family")
    mono = font.nametofont("TkFixedFont").actual("family")
    fonts = {
        "body": font.Font(family=family, size=size),
        "bold": font.Font(family=family, size=size, weight="bold"),
        "italic": font.Font(family=family, size=size, slant="italic"),
        "bold_italic": font.Font(family=family, size=size, weight="bold", slant="italic"),
        "heading": font.Font(family=family, size=size + 3, weight="bold"),
        "code": font.Font(family=mono, size=size),
    }

    def zoom(step: int) -> None:
        base = min(max(fonts["body"].cget("size") + step, 9), 48)
        for name, item in fonts.items():
            item.configure(size=base + 3 if name == "heading" else base)

    for key, step in (("<Control-plus>", 1), ("<Control-equal>", 1), ("<Control-minus>", -1)):
        root.bind(key, lambda _, s=step: zoom(s))
    root.bind("<Control-MouseWheel>", lambda e: zoom(1 if e.delta > 0 else -1))
    root.bind("<Control-Button-4>", lambda _: zoom(1))
    root.bind("<Control-Button-5>", lambda _: zoom(-1))

    body = tk.Frame(parent, bg=BG)
    body.pack(fill="both", expand=True)
    scroll = tk.Scrollbar(body, bg=PANEL, troughcolor=BG, relief="flat", width=12)
    scroll.pack(side="right", fill="y")
    text = tk.Text(
        body,
        wrap="word",
        bg=BG,
        fg=FG,
        insertbackground=FG,
        relief="flat",
        padx=18,
        pady=12,
        spacing1=2,
        spacing2=3,
        spacing3=4,
        font=fonts["body"],
        highlightthickness=0,
        height=1,
        yscrollcommand=scroll.set,
    )
    scroll.configure(command=text.yview)
    text.tag_configure("heading", font=fonts["heading"], foreground="#ffffff", spacing1=8, spacing3=4)
    text.tag_configure("bold", font=fonts["bold"], foreground="#ffffff")
    text.tag_configure("italic", font=fonts["italic"])
    text.tag_configure("bold_italic", font=fonts["bold_italic"], foreground="#ffffff")
    text.tag_configure("strike", overstrike=True, foreground=MUTED)
    text.tag_configure("code", font=fonts["code"], background=PANEL, foreground="#ce9178")
    text.tag_configure("bullet", foreground=ACCENT)
    text.tag_configure("quote_bar", foreground=ACCENT)
    text.tag_configure("quote", foreground=MUTED)
    text.tag_configure("link", foreground=ACCENT, underline=True)
    for chunk, tag in spans(markdown):
        text.insert("end", chunk, tag or ())
    text.config(state="disabled")
    text.pack(side="left", fill="both", expand=True)

    label = tk.Label(parent, text=prompt, bg=BG, fg=MUTED, font=fonts["body"], justify="left", anchor="w", padx=18)
    return text, label, fonts


def ask(markdown: str, prompt: str) -> bool | None:
    import tkinter as tk

    prev_fg = ctypes.windll.user32.GetForegroundWindow() if sys.platform == "win32" else 0
    root = tk.Tk()
    root.withdraw()
    root.title("strata: reply check (Ctrl +/- to zoom)")
    root.configure(bg=BG)
    root.resizable(True, True)
    root.minsize(420, 280)

    choice: list[bool | None] = [None]
    timer: list[str | None] = [None]
    interacted = [False]
    timeout = TIMEOUT_MS

    def answer(value: bool | None) -> None:
        choice[0] = value
        root.destroy()

    def schedule() -> None:
        if interacted[0]:
            return
        if timer[0]:
            root.after_cancel(timer[0])
        timer[0] = root.after(timeout, lambda: answer(None))

    def pause(permanent: bool = False) -> None:
        if permanent:
            interacted[0] = True
        if timer[0]:
            root.after_cancel(timer[0])
            timer[0] = None

    _, label, fonts = build_body(root, root, markdown, prompt)

    bar = tk.Frame(root, bg=BG)
    bar.pack(side="bottom", fill="x", padx=14, pady=(4, 12))
    for name, value, bg, fg, active_bg, active_fg in BUTTONS:
        tk.Button(
            bar,
            text=name,
            command=lambda v=value: answer(v),
            bg=bg,
            fg=fg,
            activebackground=active_bg,
            activeforeground=active_fg,
            relief="flat",
            padx=16,
            pady=6,
            font=fonts["body"],
        ).pack(side="left", expand=True, fill="x", padx=6)
    label.pack(side="bottom", fill="x", pady=(6, 4))

    left, top, right, bottom = work_area(root)
    work_w, work_h = right - left, bottom - top
    width = min(720, max(540, work_w * 40 // 100))
    height = min(560, max(380, work_h * 48 // 100))
    root.protocol("WM_DELETE_WINDOW", lambda: answer(None))
    root.bind("<Configure>", lambda _: label.config(wraplength=max(240, root.winfo_width() - 36)))
    root.bind("<Escape>", lambda _: answer(None))
    root.bind("<Enter>", lambda _: pause(False))
    root.bind("<Leave>", lambda _: schedule())
    root.bind("<ButtonPress>", lambda _: pause(True))
    root.bind("<Key>", lambda _: pause(True))

    show_no_activate(root, right - width - 20, bottom - height - 20, width, height, prev_fg)
    schedule()
    root.mainloop()
    return choice[0]
