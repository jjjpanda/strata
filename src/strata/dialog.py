import ctypes
import ctypes.wintypes
import re
import sys

from .constants import TIMEOUT_MS
from .text import LINK, WIKI

BG, PANEL, BORDER, FG, ACCENT, MUTED = "#18181b", "#27272a", "#3f3f46", "#f4f4f5", "#38bdf8", "#a1a1aa"
BUTTONS = (
    ("Skip", None, PANEL, MUTED, BORDER, FG),
    ("Bad", False, "#451a1a", "#fca5a5", "#7f1d1d", "#ffffff"),
    ("Good", True, "#143a24", "#86efac", "#166534", "#ffffff"),
)
INLINE = re.compile(rf"\*\*([^*]+)\*\*|`([^`]+)`|{LINK.pattern}|{WIKI.pattern}")


def inline_spans(text: str, base: str = "") -> list[tuple[str, str]]:
    out, pos = [], 0
    for match in INLINE.finditer(text):
        if match.start() > pos:
            out.append((text[pos:match.start()], base))
        g1, g2, g3, g4 = match.groups()
        if g1:
            out.append((g1, "bold"))
        elif g2:
            out.append((g2, "code"))
        elif g3:
            out.append((g3, "link"))
        elif g4:
            out.append((g4, "link"))
        pos = match.end()
    if pos < len(text):
        out.append((text[pos:], base))
    return out


def spans(markdown: str) -> list[tuple[str, str]]:
    out, fenced = [], False
    for line in markdown.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if fenced:
            out.append((line + "\n", "code"))
            continue
        if heading := re.match(r"#{1,6}\s+(.*)", line):
            parts = inline_spans(heading[1], "heading")
            if parts and parts[-1][1] == "heading":
                parts[-1] = (parts[-1][0] + "\n", "heading")
            else:
                parts.append(("\n", "heading"))
            out.extend(parts)
            continue
        if bullet := re.match(r"(\s*)[-*+]\s+(.*)", line):
            out.append((bullet[1] + "• ", "bullet"))
            out.extend(inline_spans(bullet[2]))
            out.append(("\n", ""))
            continue
        out.extend(inline_spans(line))
        out.append(("\n", ""))
    return out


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
    text.tag_configure("code", font=fonts["code"], background=PANEL, foreground="#ce9178")
    text.tag_configure("bullet", foreground=ACCENT)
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
