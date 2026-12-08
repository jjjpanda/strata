import re

from .constants import TIMEOUT_MS

BG, FG, PANEL, ACCENT, MUTED = "#1e1e1e", "#d4d4d4", "#2a2a2a", "#4fc1ff", "#8a8a8a"
INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")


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
            out.append((heading[1] + "\n", "heading"))
            continue
        if bullet := re.match(r"(\s*)[-*+]\s+(.*)", line):
            out.append((bullet[1] + "• ", "bullet"))
            line = bullet[2]
        for part in INLINE.split(line):
            if part.startswith("**") and part.endswith("**") and len(part) > 4:
                out.append((part[2:-2], "bold"))
            elif part.startswith("`") and part.endswith("`") and len(part) > 2:
                out.append((part[1:-1], "code"))
            elif part:
                out.append((part, ""))
        out.append(("\n", ""))
    return out


def ask(markdown: str, prompt: str) -> bool | None:
    import tkinter as tk
    from tkinter import font

    root = tk.Tk()
    choice: list[bool | None] = [None]
    size = max(12, root.winfo_screenheight() // 72)
    family = font.nametofont("TkDefaultFont").actual("family")
    mono = font.nametofont("TkFixedFont").actual("family")
    fonts = {"body": font.Font(family=family, size=size), "bold": font.Font(family=family, size=size, weight="bold"),
             "heading": font.Font(family=family, size=size, weight="bold"), "code": font.Font(family=mono, size=size)}
    root.title("strata: reply check (Ctrl +/- or Ctrl+wheel to zoom)")
    root.configure(bg=BG)
    root.attributes("-topmost", True)
    width, height = root.winfo_screenwidth() * 50 // 100, root.winfo_screenheight() * 60 // 100
    root.geometry(f"{width}x{height}")
    root.minsize(360, 240)

    def zoom(step):
        base = min(max(fonts["body"].cget("size") + step, 8), 48)
        for name, item in fonts.items():
            item.configure(size=base + 4 if name == "heading" else base)

    for key, step in (("<Control-plus>", 1), ("<Control-equal>", 1), ("<Control-minus>", -1)):
        root.bind(key, lambda _, s=step: zoom(s))
    root.bind("<Control-MouseWheel>", lambda e: zoom(1 if e.delta > 0 else -1))
    root.bind("<Control-Button-4>", lambda _: zoom(1))
    root.bind("<Control-Button-5>", lambda _: zoom(-1))
    zoom(0)

    text = tk.Text(root, wrap="word", bg=BG, fg=FG, insertbackground=FG, relief="flat", padx=20, pady=14,
                   font=fonts["body"], highlightthickness=0, height=1)
    text.tag_configure("heading", font=fonts["heading"], foreground="#ffffff", spacing1=6, spacing3=4)
    text.tag_configure("bold", font=fonts["bold"], foreground="#ffffff")
    text.tag_configure("code", font=fonts["code"], background=PANEL, foreground="#ce9178")
    text.tag_configure("bullet", foreground=ACCENT)
    for chunk, tag in spans(markdown):
        text.insert("end", chunk, tag or ())
    text.config(state="disabled")

    label = tk.Label(root, text=prompt, bg=BG, fg=MUTED, font=fonts["body"], justify="center")
    root.bind("<Configure>", lambda _: label.config(wraplength=max(200, root.winfo_width() - 32)))

    def answer(value):
        choice[0] = value
        root.destroy()

    bar = tk.Frame(root, bg=BG)
    bar.pack(side="bottom", fill="x", padx=12, pady=(4, 14))
    for name, value in (("Good", True), ("Bad", False), ("Skip", None)):
        tk.Button(bar, text=name, command=lambda v=value: answer(v), bg=PANEL, fg=FG, activebackground="#3a3a3a",
                  activeforeground="#ffffff", relief="flat", padx=20, pady=6,
                  font=fonts["body"]).pack(side="left", expand=True, fill="x", padx=6)
    label.pack(side="bottom", fill="x", pady=(8, 4))
    text.pack(fill="both", expand=True)
    root.after(TIMEOUT_MS, lambda: answer(None))
    root.mainloop()
    return choice[0]
