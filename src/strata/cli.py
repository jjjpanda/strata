import argparse
import json
import sys
from pathlib import Path

from . import feedback
from .score import LIMITS, report, score


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="strata", description="Score how hard a Markdown reply is to read.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ask").add_argument("file", help="Question file saved by --ask")
    for name in ("check", "score"):
        command = commands.add_parser(name)
        command.add_argument("file", help="Markdown file, or - for stdin")
        command.add_argument("--detail", action="store_true", help="Add sentence diagrams, fixes, limits and defaults")
        command.add_argument("--ask", action="store_true", help="Ask the user about a reply near a limit")
        command.add_argument("--prefs", type=Path, default=feedback.PREFS, help="User limits file")
        for key in LIMITS:
            command.add_argument(f"--{key.replace('_', '-')}", type=float, dest=key)
    args = parser.parse_args(argv)
    if args.command == "ask":
        feedback.answer(args.file)
        return 0
    prefs = {key: value for key, value in feedback.load(args.prefs, {}).items() if key in LIMITS}
    reply = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8")
    result = score(reply, {**prefs, **{key: getattr(args, key) for key in LIMITS if getattr(args, key) is not None}})
    if args.ask:
        try:
            feedback.ask(reply, result, args.prefs)
        except Exception:
            pass
    if args.command == "score":
        print(json.dumps({**result, "report": report(result)}, ensure_ascii=False, indent=2))
        return 0
    print(report(result, args.detail))
    return 0 if result["passed"] else 1


def main() -> None:
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        code = run()
    except Exception as error:
        print(f"strata: {error}", file=sys.stderr)
        code = 2
    sys.exit(code)
