import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import coref, feedback
from .constants import COREF_PORT
from .score import LIMITS, outline, report, score
from .web import serve

REPLY_FAILED = 3


def build() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strata", description="Score how hard a Markdown reply is to read.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ask").add_argument("file", help="Question file saved by --ask")
    served = commands.add_parser("serve", help="Open a local page to paste text and see its analysis")
    served.add_argument("--port", type=int, default=8765)
    served.add_argument("--prefs", type=Path, default=feedback.PREFS, help="User limits file")
    resetting = commands.add_parser("reset", help="Let --ask tune settled rules again")
    resetting.add_argument("rule", nargs="?", choices=list(LIMITS), help="Rule to reset; all if omitted")
    corefed = commands.add_parser("coref", help="Run the local fastcoref daemon")
    corefed.add_argument("--port", type=int, default=COREF_PORT)
    corefed.add_argument("--idle", type=float, default=None)
    for name in ("check", "score", "loss"):
        command = commands.add_parser(name)
        command.add_argument("file", help="Markdown file, or - for stdin")
        command.add_argument("--detail", action="store_true", help="Add sentence diagrams, limits and defaults")
        command.add_argument("--ask", action="store_true", help="Ask the user about a reply near a limit")
        command.add_argument("--prefs", type=Path, default=feedback.PREFS, help="User limits file")
        for key in LIMITS:
            command.add_argument(f"--{key.replace('_', '-')}", type=float, dest=key)
    for name in ("check", "score", "loss", "serve"):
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
    if args.command == "reset":
        feedback.reset([args.rule] if args.rule else list(LIMITS))
        return 0
    if args.command == "coref":
        return daemon(args)
    prefs = {key: value for key, value in feedback.load(args.prefs, {}).items() if key in LIMITS}
    if args.command == "serve":
        serve(args.port, prefs)
        return 0
    reply = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8")
    limits = {**prefs, **{key: getattr(args, key) for key in LIMITS if getattr(args, key) is not None}}
    return checked(args, reply, limits)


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
        listed = {} if result["passed"] else {"outline": outline(result)}
        print(json.dumps({**result, "report": report(result), **listed}, ensure_ascii=False, indent=2))
        return 0
    print(report(result, args.detail))
    return 0 if result["passed"] else REPLY_FAILED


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
