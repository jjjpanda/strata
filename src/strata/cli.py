import argparse
import json
import sys
from pathlib import Path

from . import feedback, picks, weights
from .constants import EDITS, EXCERPTS, GEMMA_URL, MODELS, PICKS, REPLIES, REWRITER_SFT, SFT_EPOCHS, SYNTH, WEIGHTS
from .harvest import harvest, rescore
from .score import LIMITS, report, score
from .shape import fix
from .web import serve


def build() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strata", description="Score how hard a Markdown reply is to read.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ask").add_argument("file", help="Question file saved by --ask")
    served = commands.add_parser("serve", help="Open a local page to paste text and see its analysis")
    served.add_argument("--port", type=int, default=8765)
    served.add_argument("--prefs", type=Path, default=feedback.PREFS, help="User limits file")
    served.add_argument("--excerpts", type=Path, default=EXCERPTS)
    served.add_argument("--edits", type=Path, default=EDITS)
    served.add_argument("--gemma", default=GEMMA_URL)
    harvested = commands.add_parser("harvest", help="Score agent replies from local transcripts")
    harvested.add_argument("--limit", type=int, help="Score at most this many new replies")
    harvested.add_argument("--out", type=Path, default=REPLIES)
    fitted = commands.add_parser("weights", help="Fit rule weights from your picks")
    fitted.add_argument("--picks", type=Path, default=PICKS)
    fitted.add_argument("--out", type=Path, default=WEIGHTS)
    rescored = commands.add_parser("rescore", help="Recompute saved reply and pick values")
    rescored.add_argument("--replies", type=Path, default=REPLIES)
    rescored.add_argument("--picks", type=Path, default=PICKS)
    distilled = commands.add_parser("distill", help="Rewrite excerpts with Gemma using saved edits as examples")
    distilled.add_argument("--excerpts", type=Path, default=EXCERPTS)
    distilled.add_argument("--edits", type=Path, default=EDITS)
    distilled.add_argument("--out", type=Path, default=SYNTH)
    distilled.add_argument("--gemma", default=GEMMA_URL)
    distilled.add_argument("--limit", type=int)
    distilled.add_argument("--attempts", type=int, default=3)
    distilled.add_argument("--prefs", type=Path, default=feedback.PREFS, help="User limits file")
    trained = commands.add_parser("train", help="Train a LoRA SFT rewriter on human and distilled edits")
    trained.add_argument("--edits", type=Path, default=EDITS)
    trained.add_argument("--synth", type=Path, default=SYNTH)
    trained.add_argument("--models", type=Path, default=MODELS, help="Folder with the base model")
    trained.add_argument("--out", type=Path)
    trained.add_argument("--epochs", type=int, default=SFT_EPOCHS)
    rewritten = commands.add_parser("rewrite", help="Rewrite a file with the trained rewriter")
    rewritten.add_argument("file")
    rewritten.add_argument("--models", type=Path, default=MODELS)
    rewritten.add_argument("--adapter", type=Path)
    rewritten.add_argument("--base", action="store_true", help="Use the base model without the adapter")
    for name in ("check", "score", "fix", "loss"):
        command = commands.add_parser(name)
        command.add_argument("file", help="Markdown file, or - for stdin")
        command.add_argument("--write", action="store_true", help="fix: rewrite the file in place")
        command.add_argument("--detail", action="store_true", help="Add sentence diagrams, fixes, limits and defaults")
        command.add_argument("--ask", action="store_true", help="Ask the user about a reply near a limit")
        command.add_argument("--prefs", type=Path, default=feedback.PREFS, help="User limits file")
        for key in LIMITS:
            command.add_argument(f"--{key.replace('_', '-')}", type=float, dest=key)
    return parser


def run(argv: list[str] | None = None) -> int:
    args = build().parse_args(argv)
    if args.command == "ask":
        feedback.answer(args.file)
        return 0
    if args.command in ("distill", "train", "rewrite"):
        return model_cmd(args)
    if args.command in ("harvest", "weights", "rescore"):
        return learned(args)
    prefs = {key: value for key, value in feedback.load(args.prefs, {}).items() if key in LIMITS}
    if args.command == "serve":
        serve(args.port, prefs, args.excerpts, args.edits, args.gemma)
        return 0
    reply = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8")
    limits = {**prefs, **{key: getattr(args, key) for key in LIMITS if getattr(args, key) is not None}}
    return fixed(args, reply, limits) if args.command == "fix" else checked(args, reply, limits)


def model_cmd(args) -> int:
    if args.command == "distill":
        from .gemma import distill
        prefs = {key: value for key, value in feedback.load(args.prefs, {}).items() if key in LIMITS}
        print(json.dumps(distill(args.excerpts, args.edits, args.out, args.gemma, limit=args.limit, attempts=args.attempts, limits=prefs)))
        return 0
    if args.command == "train":
        from .train import train
        out = args.out or (args.models / REWRITER_SFT)
        print(f"strata: adapter saved in {train([args.edits, args.synth], args.models, out, args.epochs)}")
        return 0
    from .train import rewrite
    text = Path(args.file).read_text(encoding="utf-8")
    adapter = None if args.base else (args.adapter or (args.models / REWRITER_SFT))
    print(rewrite(text, args.models, adapter))
    return 0


def learned(args) -> int:
    if args.command == "harvest":
        print(f"strata: {harvest(Path.home(), args.out, args.limit)} new replies in {args.out}")
        return 0
    if args.command == "rescore":
        n_replies, n_picks = rescore(args.replies, args.picks)
        print(json.dumps({"replies": n_replies, "picks": n_picks}, indent=2))
        return 0
    chosen = [p for p in picks.history(args.picks) if p.get("chosen") is not None]
    fit = weights.fit(chosen)
    if chosen:
        weights.save(fit, args.out)
    print(json.dumps({"picks": len(chosen), "weights": fit}, indent=2))
    return 0


def checked(args, reply: str, limits: dict) -> int:
    result = score(reply, limits)
    if args.ask:
        try:
            feedback.ask(reply, result, args.prefs)
        except Exception:
            pass
    if args.command == "loss":
        print(result["loss"])
        return 0
    if args.command == "score":
        shaped = {} if result["passed"] else {"fixed": fix(reply, limits)}
        print(json.dumps({**result, "report": report(result), **shaped}, ensure_ascii=False, indent=2))
        return 0
    print(report(result, args.detail))
    return 0 if result["passed"] else 1


def fixed(args, reply: str, limits: dict) -> int:
    shaped = fix(reply, limits)
    if args.write and args.file != "-":
        Path(args.file).write_text(shaped, encoding="utf-8")
    else:
        print(shaped, end="")
    return 0 if score(shaped, limits)["passed"] else 1


def main() -> None:
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        code = run()
    except Exception as error:
        print(f"strata: {error}", file=sys.stderr)
        code = 2
    sys.exit(code)
