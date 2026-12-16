import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import coref, feedback, picks, weights
from .constants import COREF_PORT, PICKS, REPLIES, WEIGHTS
from .harvest import harvest, rescore
from .score import LIMITS, report, score
from .shape import fix
from .web import serve

REPLY_FAILED = 3


def build() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strata", description="Score how hard a Markdown reply is to read.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ask").add_argument("file", help="Question file saved by --ask")
    served = commands.add_parser("serve", help="Open a local page to paste text and see its analysis")
    served.add_argument("--port", type=int, default=8765)
    served.add_argument("--prefs", type=Path, default=feedback.PREFS, help="User limits file")
    corefed = commands.add_parser("coref", help="Run the local fastcoref daemon")
    corefed.add_argument("--port", type=int, default=COREF_PORT)
    corefed.add_argument("--idle", type=float, default=None)
    harvested = commands.add_parser("harvest", help="Score agent replies from local transcripts")
    harvested.add_argument("--limit", type=int, help="Score at most this many new replies")
    harvested.add_argument("--out", type=Path, default=REPLIES)
    fitted = commands.add_parser("weights", help="Fit rule weights from your picks")
    fitted.add_argument("--picks", type=Path, default=PICKS)
    fitted.add_argument("--out", type=Path, default=WEIGHTS)
    rescored = commands.add_parser("rescore", help="Recompute saved reply and pick values")
    rescored.add_argument("--replies", type=Path, default=REPLIES)
    rescored.add_argument("--picks", type=Path, default=PICKS)
    for name in ("check", "score", "fix", "loss"):
        command = commands.add_parser(name)
        command.add_argument("file", help="Markdown file, or - for stdin")
        command.add_argument("--write", action="store_true", help="fix: rewrite the file in place")
        command.add_argument("--detail", action="store_true", help="Add sentence diagrams, fixes, limits and defaults")
        command.add_argument("--ask", action="store_true", help="Ask the user about a reply near a limit")
        command.add_argument("--prefs", type=Path, default=feedback.PREFS, help="User limits file")
        for key in LIMITS:
            command.add_argument(f"--{key.replace('_', '-')}", type=float, dest=key)
    for name in ("check", "score", "fix", "loss", "serve", "harvest", "rescore"):
        commands.choices[name].add_argument("--no-coref", action="store_true", help="Score without fastcoref")
    return parser


def daemon(args) -> int:
    python = coref.coref_python()
    if python is None:
        raise coref.CorefError(coref.MISSING)
    idle = [] if args.idle is None else ["--idle", str(args.idle)]
    return int(subprocess.call([python, coref.__file__, "--port", str(args.port), *idle]) != 0)


def run(argv: list[str] | None = None) -> int:
    args = build().parse_args(argv)
    if getattr(args, "no_coref", False):
        os.environ["STRATA_COREF_URL"] = "off"
    if args.command == "ask":
        feedback.answer(args.file)
        return 0
    if args.command == "coref":
        return daemon(args)
    if args.command in ("harvest", "weights", "rescore"):
        return learned(args)
    prefs = {key: value for key, value in feedback.load(args.prefs, {}).items() if key in LIMITS}
    if args.command == "serve":
        serve(args.port, prefs)
        return 0
    reply = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8")
    limits = {**prefs, **{key: getattr(args, key) for key in LIMITS if getattr(args, key) is not None}}
    return fixed(args, reply, limits) if args.command == "fix" else checked(args, reply, limits)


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
    return 0 if result["passed"] else REPLY_FAILED


def fixed(args, reply: str, limits: dict) -> int:
    shaped = fix(reply, limits)
    passed = score(shaped, limits)["passed"]
    if args.write and args.file != "-":
        Path(args.file).write_text(shaped, encoding="utf-8")
    else:
        print(shaped, end="")
    return 0 if passed else REPLY_FAILED


def main() -> None:
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        code = run()
    except SystemExit as stop:
        code = 1 if stop.code else 0
    except Exception as error:
        print(f"strata: {error}", file=sys.stderr)
        code = 1
    sys.exit(code)
