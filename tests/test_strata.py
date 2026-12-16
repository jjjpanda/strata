import hashlib
import io
import json
import random
import socket
import threading
import time
import zipfile
from http.server import HTTPServer
from urllib.request import urlopen

import pytest

from strata import (
    LIMITS,
    Parser,
    constants,
    coref,
    dialog,
    feedback,
    harvest,
    macro,
    picks,
    report,
    score,
    weights,
)
from strata.cli import main, run
from strata.markdown import spans
from strata.shape import fix
from strata.text import blocks, lines
from strata.web import analyze, build_server
from strata.weights import RULES, chances, features


@pytest.fixture(scope="module")
def parser():
    return Parser()


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    for name in ("PREFS", "ASKED", "QUESTION", "ANSWERS"):
        monkeypatch.setattr(feedback, name, tmp_path / f"{name}.json")
    monkeypatch.setattr(constants, "WEIGHTS", tmp_path / "weights.json")
    monkeypatch.setenv("STRATA_COREF_URL", "off")
    monkeypatch.setattr(coref, "DEFAULT_STATE", tmp_path / "coref.json")
    return tmp_path


def rules(result):
    return {p["rule"] for p in result["problems"]}


def test_joined_clauses_fail_and_point_to_the_split(parser):
    result = score("Run the test, and if it fails, check the log.", parser=parser)
    assert rules(result) == {"line_ideas"}
    assert "Break before 'and if it fails'" in report(result, detail=True)
    assert "if it fails  (advcl)" in report(result, detail=True)


def test_lines_and_arrows_split_for_free(parser):
    assert score("Run the test\nIf fail -> check the log", parser=parser)["passed"]


def test_waste_fails_and_the_distilled_reply_passes(parser):
    bad = "The tests are failing, landed just now; we need to rerun. Give the go ahead if we're aligned."
    assert "line_ideas" in rules(score(bad, parser=parser))
    assert score("tests failing\nrerun?", parser=parser)["passed"]


def test_wordy_ideas_fail(parser):
    assert "idea_words" in rules(score("Basically, at this point in time we would really like to go ahead with the plan.", parser=parser))


def test_code_and_drawings_are_breaks():
    parsed = lines("```\nx = 1\n```\n+--+--+\n- item `code` [link](http://x.y)")
    assert [line.kind for line in parsed] == ["break"] * 4 + ["item"]
    assert parsed[-1].text == "item code link"
    code = "```\nresult = run(args, timeout=30)\nfor name in sorted(names): print(name)\nuser.profile.update(name, email, phone, city, zip)\n```"
    assert all(line.kind == "break" for line in lines(code))


def test_spaced_markdown_links_keep_label_only():
    assert lines("Reused [oven ssl cert.md](doc/notes/kanban/tasks/oven ssl cert.md) here.")[0].text == "Reused oven ssl cert.md here."


def test_shell_blocks_are_breaks_while_prose_stays_prose():
    shell_block = (
        "```sh\n"
        "sudo apt update && sudo apt install -y openssh-server\n"
        "mkdir -p ~/.ssh\n"
        "chmod 700 ~/.ssh\n"
        "printf '%s\\n' 'ssh-ed25519 AAAA key' >> ~/.ssh/authorized_keys\n"
        "sudo systemctl start ssh\n"
        "cat /etc/ssh/ssh_host_ed25519_key.pub\n"
        "```"
    )
    assert all(line.kind == "break" for line in lines(shell_block))
    prose_block = "```\nA knee-length dress ... worn in climbing poses today so we check it carefully.\n```"
    assert lines(prose_block)[1].kind == "prose"


def test_wikilinks_and_data_lines():
    assert lines("[[2026-11-20|lent]] it to [[Sam]]")[0].text == "lent it to Sam"
    assert [line.kind for line in lines('{"a": 1}\n[{"b": 2}]\n[x] done')] == ["cell", "cell", "prose"]


def test_table_cells_are_scored(parser):
    parsed = lines("| rule | limit |\n|---|---|\n| gap | 22 |")
    assert [line.sentences for line in parsed] == [["rule", "limit"], [], ["gap", "22"]]
    assert score("| step | result |\n|---|---|\n| build | it failed, so we rerun it |", parser=parser)["passed"]


LONG = ("Because the build failed on the second stage after the cache was cleared, which we did not expect "
        "since the config had not changed, I think we should rerun it, although that may take an hour.")


@pytest.mark.parametrize("hidden", [f"| {LONG} |", f"~~~\n{LONG}", f'["{LONG}"]', f"```\n{LONG}\n```",
                                    f"# {LONG}", f"{'─' * 400} {LONG}", f"{'+-' * 200} {LONG}"])
def test_prose_cannot_hide(parser, hidden):
    assert not score(hidden, parser=parser)["passed"]


def test_fenced_bad_example_fails(tmp_path, capsys):
    fenced = tmp_path / "fenced.md"
    fenced.write_text("```\nThe tests are failing, landed just now; we need to rerun. Give the go ahead if we are aligned.\n```", encoding="utf-8")
    assert run(["check", str(fenced), "--line-ideas", "4"]) == 3
    assert '"line_ideas": {"value": 5' in capsys.readouterr().out


def test_list_items_link_to_the_item_before(parser):
    [tree] = parser.parse(["We need apples, pears, plums, grapes, lemons, limes, melons, berries, peaches, cherries, figs and a few ripe dates."])
    assert tree.gap()[0] < 6


def test_wall_of_text_fails(parser):
    wall = "\n".join(["The hook reads the reply and checks each line."] * 6)
    assert {"block_words", "block_lines"} <= rules(score(wall, {"block_words": 50}, parser))
    assert "block_lines" in rules(score("\n".join(f"- Step {n} is done." for n in range(6)), parser=parser))


def test_a_list_is_one_block():
    assert [len(b) for b in blocks(lines("- one\n- two\n  more\n\npara"))] == [3, 1]


def test_hard_words_are_named(parser):
    result = score("Kubernetes necessitates comprehensive documentation.", parser=parser)
    assert "hard_words" in rules(result)
    assert "necessitates" in report(result, detail=True)
    assert score("Another important example is different every family history.", parser=parser)["hard_words"] == 0


def test_quote_is_its_own_idea_group():
    quoted = 'Your example passes ("The tests are failing, landed just now; we need to rerun.").'
    assert score(quoted, {"line_ideas": 3})["values"]["line_ideas"] == 3
    assert score(quoted)["words"] == 14


def test_check_exit_codes(tmp_path, capsys):
    good, bad = tmp_path / "good.md", tmp_path / "bad.md"
    good.write_text("Run the test.", encoding="utf-8")
    bad.write_text("Run the test, and if it fails, check the log.", encoding="utf-8")
    assert run(["check", str(good)]) == 0
    assert capsys.readouterr().out == "PASS\n"
    assert run(["check", str(bad)]) == 3
    assert capsys.readouterr().out == 'FAIL {"line_ideas": {"value": 3, "limit": 2, "line": 1}}\n'
    assert run(["check", str(bad), "--line-ideas", "3"]) == 0
    capsys.readouterr()
    assert run(["score", str(bad), "--line-ideas", "2.5"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["values"]["line_ideas"] == 3 and "line_ideas" in out["report"]
    assert run(["score", str(good)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["defaults"] == LIMITS and out["values"].keys() == LIMITS.keys() and "fixed" not in out


def test_empty_reply_has_every_value():
    assert score("")["values"] == dict.fromkeys(LIMITS, 0)


def test_prefs_are_user_limits_and_flags_override(tmp_path, capsys):
    reply = tmp_path / "reply.md"
    reply.write_text("Run the test, and if it fails, check the log.", encoding="utf-8")
    feedback.save(feedback.PREFS, {"line_ideas": 3, "unknown": 1})
    assert run(["check", str(reply)]) == 0
    assert run(["check", str(reply), "--line-ideas", "2"]) == 3
    feedback.save(tmp_path / "mine.json", {"line_ideas": 2})
    assert run(["check", str(reply), "--prefs", str(tmp_path / "mine.json")]) == 3


def test_ask_saves_one_question_an_hour(tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(feedback.subprocess, "Popen", lambda *a, **k: started.append(a))
    result = {"values": {"line_ideas": 3}, "limits": {"line_ideas": 2}, "defaults": {"line_ideas": 2}}
    feedback.ask("reply", result, tmp_path / "mine.json")
    feedback.ask("reply", result, tmp_path / "mine.json")
    assert len(started) == 1
    question = feedback.load(feedback.QUESTION, None)
    assert question["values"] == {"line_ideas": 3} and question["prefs"] == str(tmp_path / "mine.json")


def test_spans():
    markdown = (
        "# Title\n"
        "## See [docs](https://example.com) now\n"
        "- **tests** `x`\n"
        "- Check [guide](file:///C:/my%20docs/a.md) and [[Note]]\n"
        "- Open [[Target|Alias]] here\n"
        "Read [spaced](C:/my folder/file.py)\n"
        "```\na = 1\n```"
    )
    assert spans(markdown) == [
        ("Title", "heading"), ("\n", "heading"),
        ("See ", "heading"), ("docs", "link"), (" now", "heading"), ("\n", "heading"),
        ("• ", "bullet"), ("tests", "bold"), (" ", ""), ("x", "code"), ("\n", ""),
        ("• ", "bullet"), ("Check ", ""), ("guide", "link"), (" and ", ""), ("Note", "link"), ("\n", ""),
        ("• ", "bullet"), ("Open ", ""), ("Alias", "link"), (" here", ""), ("\n", ""),
        ("  ", "bullet"), ("Read ", ""), ("spaced", "link"), ("\n", ""), ("\n", ""),
        ("a = 1\n", "code"),
    ]


def test_spans_inline_and_blocks():
    markdown = (
        "*italic* _under_ foo_bar_baz **bold** __ubold__ ***both*** ~~strike~~ `inline_code()`\n"
        "1. First item\n"
        "> Quoted **text**\n"
        "~~~\ncode\n~~~"
    )
    assert spans(markdown) == [
        ("italic", "italic"), (" ", ""), ("under", "italic"), (" foo_bar_baz ", ""),
        ("bold", "bold"), (" ", ""), ("ubold", "bold"), (" ", ""),
        ("both", "bold_italic"), (" ", ""), ("strike", "strike"), (" ", ""),
        ("inline_code()", "code"), ("\n", ""),
        ("1. ", "bullet"), ("First item", ""), ("\n", ""), ("\n", ""),
        ("│ ", "quote_bar"), ("Quoted ", "quote"), ("text", "bold"), ("\n", "quote"),
        ("code\n", "code"),
    ]


@pytest.mark.parametrize("markdown, expected", [
    ("- a\n  more\n\n  ```\n  x\n  y\n  ```\n  > q\n  > r", "• a\n  more\n  \n  x\n  y\n  │ q\n  │ r\n"),
    ("10. a\n    - b\n      c", "10. a\n    • b\n      c\n"),
    ("\n- a\n\n# H", "\n• a\n\nH\n"),
    ("- a\n# H", "• a\n\nH\n"),
    ("- a\n\n> q", "• a\n\n│ q\n"),
    ("- a\n\n```\nx\n```", "• a\n\nx\n"),
    ("100. a\n\n    x", "100. a\n\nx\n"),
    ("- a\n\n---\n* b\n\n+ c\n\nd", "• a\n\n---\n• b\n\n• c\n\nd\n"),
    ("> ```\n> x\n> ```\npara", "│ x\npara\n"),
    ("> - a\n>\n> # H", "│ • a\n│ \n│ H\n"),
    ("└ a\n  └ b\n    └ c", "└ a\n  └ b\n    └ c\n"),
    ("  ├ a\n  │ └ b  \n  └ **c**\n    └ d\\\n      └ e", "├ a\n│ └ b\n└ c\n  └ d\n    └ e\n"),
    ("- x\n  ├ a\n    └ b\n\n> y\n>   └ c", "• x\n  ├ a\n    └ b\n\n│ y\n│   └ c\n"),
    ("a\n    b", "a\nb\n"),
])
def test_spans_layout(markdown, expected):
    assert "".join(text for text, _ in spans(markdown)) == expected


def test_borderline():
    result = {"values": {"a": 9.0, "b": 20.0, "c": 5, "i": 3, "j": 1, "k": 2},
              "limits": {"a": 10, "b": 10, "c": 0, "i": 2, "j": 2, "k": 2}, "defaults": {"i": 2, "j": 2, "k": 2}}
    assert feedback.borderline(result) == {"a": 9.0, "i": 3, "k": 2}


def test_learn():
    question = {"values": {"a": 11, "b": 9}, "limits": {"a": 10, "b": 10}}
    assert feedback.learn({}, question, True) == {"a": 11}
    assert feedback.learn({"a": 10}, question, False) == {"a": 10, "b": 8.55}


def test_learn_bounds():
    question = {"values": {"a": 9, "b": 1}, "limits": {"a": 4, "b": 1}, "defaults": {"a": 2, "b": 2}}
    assert feedback.learn({}, question, True) == {"a": 4}
    assert feedback.learn({}, question, False) == {"b": 1}


@pytest.mark.parametrize("text", [
    "The tests are failing and the file(s) landed just now so we need to rerun them all today",
    "The tests are failing and the file(s), e.g. logs, landed just now so we need to rerun them",
    "The fix has three parts and each part needs a test:"])
def test_fenced_prose_with_one_sign_is_scored(text):
    assert lines(f"```\n{text}\n```")[1].kind == "prose"


def test_fenced_repro_fails(tmp_path):
    fenced = tmp_path / "fenced.md"
    fenced.write_text("```\nThe tests are failing and the file(s) landed just now so we need to rerun them all today\n```", encoding="utf-8")
    assert run(["check", str(fenced)]) == 3


def test_typo_flag_is_an_error():
    with pytest.raises(SystemExit):
        run(["check", "-", "--lin-ideas", "1"])


def test_whole_limits_show_as_int(parser):
    assert score("Run the test.", {"line_ideas": 4.0}, parser)["limits"]["line_ideas"] == 4


def test_bad_lowers_a_whole_limit_by_one():
    question = {"values": {"i": 4}, "limits": {"i": 4}, "defaults": {"i": 3}}
    assert feedback.learn({}, question, False) == {"i": 3}


def test_long_breath_fails(parser):
    assert "breath_words" in rules(score("We rerun the whole build on the main machine every night so that the team sees the result in the morning", parser=parser))
    assert "breath_words" not in rules(score("We rerun the build every night, so the team sees it at nine.", parser=parser))


def test_fix_nests_clauses_and_passes(parser):
    shaped = fix("Run the test, and if it fails, check the log.\n\n```\nkeep, and if so, this\n```", parser=parser)
    assert shaped.splitlines()[:3] == ["- Run the test,", "  - and if it fails,", "- check the log."]
    assert shaped.endswith("```\nkeep, and if so, this\n```")
    assert score(shaped, parser=parser)["passed"]


def test_fix_keeps_code_links_and_items(parser):
    shaped = fix("- I think `make` broke, so we wait until [the build](http://x.y) is green.\n- ok", parser=parser)
    assert shaped.splitlines()[0] == "- I think `make` broke,"
    assert "[the build](http://x.y)" in shaped and shaped.endswith("\n- ok")
    assert all(line.startswith(("- ", "  ")) for line in shaped.splitlines())


def test_fix_leaves_good_text_alone(parser):
    good = "# Plan\n\nRun the test.\n> quoted, and if so, kept as is."
    assert fix(good, parser=parser) == good


@pytest.mark.parametrize("extra", ["🎉", "✅ 🎉", "...", ":)", "Ph3q is here.", "Ph0q uses `x`.", "It is a`x`b."])
def test_fix_keeps_wordless_tails_and_slot_lookalikes(parser, extra):
    long = "The cache was stale so the build failed, and the server restarted because the disk was full, so the log was lost."
    shaped = fix(f"{long} {extra}", parser=parser)
    assert shaped.count("\n") > 1 and shaped.endswith(extra)


@pytest.mark.parametrize("text, kept", [
    ("I ran the test and `x`ing the file, and the server restarted.", "`x`ing"),
    ("the cache was stale, Ph3qx it, if it fails, so the log was lost.", "Ph3qx"),
    ("🎉 ! The cache was stale so the build failed, and the disk was full, so the log was lost.", "🎉 ! The cache"),
])
def test_fix_never_cuts_glued_code_or_leads(parser, text, kept):
    shaped = fix(text, {"line_ideas": 1}, parser)
    assert kept in shaped and " ".join(shaped.replace("- ", "").split()) == text


def test_fix_command_writes(tmp_path):
    reply = tmp_path / "reply.md"
    reply.write_text("Run the test, and if it fails, check the log.\n", encoding="utf-8")
    assert run(["fix", str(reply), "--write"]) == 0
    assert reply.read_text(encoding="utf-8").startswith("- Run the test,\n")


def test_score_command_offers_the_fix(tmp_path, capsys):
    bad = tmp_path / "bad.md"
    bad.write_text("Run the test, and if it fails, check the log.", encoding="utf-8")
    run(["score", str(bad)])
    assert json.loads(capsys.readouterr().out)["fixed"].startswith("- Run the test,\n")


def test_page_analysis_has_trees_and_blocks(parser):
    result = analyze("Run the test, and if it fails, check the log.", {}, parser)
    assert [t["form"] for t in result["sentences"][0]["tokens"]][:2] == ["Run", "the"]
    assert not result["passed"] and "fixed" not in result
    assert result["blocks"] and result["llm_feedback"].startswith("FAIL")


def test_loss_keeps_falling_below_the_limits_and_grows_with_excess(parser, tmp_path, capsys):
    short, longer = (score(text, parser=parser) for text in ("Run the test.", "Run the test on the build box."))
    assert short["passed"] and longer["passed"] and 0 < short["loss"] < longer["loss"] < 1
    one, two = (score("Run the test, and if it fails, check the log.", {"line_ideas": n}, parser)["loss"] for n in (2, 1))
    assert 0 < one < two
    reply = tmp_path / "reply.md"
    reply.write_text("Run the test, and if it fails, check the log.", encoding="utf-8")
    assert run(["loss", str(reply)]) == 0 and float(capsys.readouterr().out) == one


def test_answers_are_kept_for_training(tmp_path, monkeypatch):
    monkeypatch.setattr(dialog, "ask", lambda reply, text: False)
    question = tmp_path / "q.json"
    for _ in range(2):
        feedback.save(question, {"reply": "Run it.", "values": {"i": 3}, "limits": {"i": 2}, "prefs": str(tmp_path / "p.json")})
        feedback.answer(str(question))
    rows = [json.loads(line) for line in feedback.ANSWERS.read_text(encoding="utf-8").splitlines()]
    assert [(r["reply"], r["good"]) for r in rows] == [("Run it.", False)] * 2


SAMPLE = "We moved the cache into the build step so the tests run faster and the logs stay small for every new branch."


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def assistant(content, stop, sidechain=False, key="m1"):
    return {"type": "assistant", "sessionId": "s1", "isSidechain": sidechain,
            "message": {"id": key, "role": "assistant", "stop_reason": stop, "content": content}}


def test_claude_keeps_final_text_only(tmp_path):
    path = tmp_path / "s1.jsonl"
    write(path, [{"type": "user", "message": {"role": "user", "content": "hi"}}, "", "{bad",
                 assistant([{"type": "text", "text": "Let me look."}], "tool_use", key="m0"),
                 assistant([{"type": "tool_use", "name": "Read"}], "tool_use", key="m0"),
                 assistant([{"type": "thinking", "thinking": "hmm"}], "end_turn"),
                 assistant([{"type": "text", "text": "First part."}], "end_turn"),
                 assistant([{"type": "text", "text": "Second part."}], "end_turn"),
                 assistant([{"type": "text", "text": "Side."}], "end_turn", True, "m2")])
    assert harvest.claude(path) == [("s1", "First part.\n\nSecond part.")]


def test_codex_keeps_final_answers(tmp_path):
    path = tmp_path / "rollout.jsonl"
    message = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done."}]}
    write(path, [{"type": "session_meta", "payload": {"id": "c1"}},
                 {"type": "response_item", "payload": {**message, "phase": "commentary"}},
                 {"type": "response_item", "payload": {"type": "reasoning", "summary": []}},
                 {"type": "response_item", "payload": {**message, "phase": "final_answer"}}])
    assert harvest.codex(path) == [("c1", "Done.")]


def test_antigravity_keeps_replies_without_tool_calls(tmp_path):
    path = tmp_path / "a1" / ".system_generated" / "logs" / "transcript.jsonl"
    write(path, [{"type": "USER_INPUT", "source": "USER_EXPLICIT", "content": "hi"},
                 {"type": "PLANNER_RESPONSE", "content": "Looking.", "tool_calls": [{"name": "view_file"}]},
                 {"type": "PLANNER_RESPONSE", "content": "All set.", "thinking": "ok"}])
    assert harvest.antigravity(path) == [("a1", "All set.")]


def transcripts(home):
    project = home / ".claude" / "projects" / "p"
    write(project / "s1.jsonl", [assistant([{"type": "text", "text": text}], "end_turn", key=text[:9])
                                 for text in (SAMPLE, "Note: " + SAMPLE, "Too short to keep.")])
    write(project / "s1" / "subagents" / "a.jsonl", [assistant([{"type": "text", "text": SAMPLE}], "end_turn")])
    write(home / ".codex" / "sessions" / ".tmp" / "x.jsonl", [assistant([{"type": "text", "text": SAMPLE}], "end_turn")])
    final = {"type": "message", "role": "assistant", "phase": "final_answer", "content": [{"type": "output_text", "text": SAMPLE}]}
    write(home / ".codex" / "archived_sessions" / "r.jsonl", [{"type": "response_item", "payload": final}])
    return home


def test_replies_skip_short_subagent_and_tmp_text(tmp_path):
    rows = list(harvest.replies(transcripts(tmp_path)))
    assert [r["source"] for r in rows] == ["claude", "claude", "codex"]
    assert rows[0]["session"] == "s1" and rows[2]["session"] == "r" and len({r["id"] for r in rows}) == 3


def test_harvest_scores_resumes_and_limits(tmp_path, parser):
    home, out = transcripts(tmp_path / "home"), tmp_path / "replies.jsonl"
    assert harvest.harvest(home, out, 1, parser) == 1
    assert harvest.harvest(home, out, None, parser) == 2
    assert harvest.harvest(home, out, None, parser) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3 and all(r["values"].keys() == LIMITS.keys() for r in rows)


def reply(key, session="s", **values):
    return {"id": key, "source": "claude", "session": session, "text": key, "values": {**dict.fromkeys(RULES, 1), **values}}


def test_close_bins():
    assert picks.close("line_ideas", [3, 3, 3]) and not picks.close("line_ideas", [3, 3, 4])
    assert picks.close("idea_words", [10.0, 9.5, 9.1]) and not picks.close("idea_words", [10.0, 8.0, 9.5])


def test_triples_share_a_session_and_hold_one_axis():
    replies = [reply(f"a{n}", reply_words=100 + n, line_ideas=n % 2 + 2) for n in range(6)]
    replies += [reply("b0", "other"), reply("b1", "other")]
    for seed in range(20):
        triple = picks.choose(replies, {}, set(), random.Random(seed))
        rows, axis = triple["replies"], triple["axis"]
        assert all(r["id"].startswith("a") for r in rows)
        assert picks.close(axis, [r["values"][axis] for r in rows]) and picks.differ(axis, rows)


def test_no_triple_without_three_in_a_session():
    assert picks.choose([reply("a"), reply("b"), reply("c", "t")], {}, set()) is None
    assert picks.choose([reply(k) for k in "abc"], {}, set()) is None


def test_weights_pick_the_least_sure_triple():
    sure = [reply(f"s{n}", "x", block_lines=10 * n) for n in range(3)]
    unsure = [reply(f"u{n}", "y", gap=10 + n * 0.1) for n in range(3)]
    first = picks.choose(sure + unsure, {"block_lines": 1.0}, set(), random.Random(0))
    assert {r["id"][0] for r in first["replies"]} == {"u"}
    shown = {frozenset(r["id"] for r in unsure)}
    assert {r["id"][0] for r in picks.choose(sure + unsure, {"block_lines": 1.0}, shown)["replies"]} == {"s"}


def test_pick_log(tmp_path):
    log, rows = tmp_path / "picks.jsonl", {r["id"]: r for r in (reply("a", gap=3), reply("b"), reply("c"))}
    picks.record(log, rows, {"axis": "gap", "ids": ["a", "b", "c"], "chosen": "b"})
    picks.record(log, rows, {"axis": "gap", "ids": ["c", "b", "a"], "chosen": None})
    saved = picks.history(log)
    assert [(p["chosen"], p["axis"]) for p in saved] == [(1, "gap"), (None, "gap")]
    assert saved[0]["values"][0]["gap"] == 3


def synthetic(truth, count, rng):
    out = []
    for _ in range(count):
        values = [{rule: rng.uniform(0, 2) * limit for rule, limit in LIMITS.items()} for _ in range(3)]
        probs = chances([truth.get(rule, 1.0) for rule in RULES], [features(v) for v in values])
        out.append({"ids": ["a", "b", "c"], "values": values, "chosen": rng.choices(range(3), probs)[0]})
    return out


def test_fit_recovers_order_of_known_weights():
    fit = weights.fit(synthetic({"line_ideas": 4, "reply_words": 0, "gap": -2}, 300, random.Random(1)))
    assert fit["line_ideas"] > fit["block_lines"] > fit["reply_words"] > fit["gap"]
    assert fit["gap"] < 0 and fit["line_ideas"] > 2


def test_weights_command_and_weighted_loss(tmp_path, capsys, parser):
    log = tmp_path / "picks.jsonl"
    write(log, synthetic({"line_ideas": 4}, 40, random.Random(2)))
    assert run(["weights", "--picks", str(log), "--out", str(constants.WEIGHTS)]) == 0
    assert json.loads(capsys.readouterr().out)["picks"] == 40
    assert weights.load().keys() == LIMITS.keys()
    weights.save({"line_ideas": 3})
    bad = "Run the test, and if it fails, check the log."
    heavy, plain = score(bad, parser=parser), score(bad, parser=parser, weights={})
    excess = sum(p["severity"] - 1 for p in plain["problems"] if p["rule"] == "line_ideas")
    assert heavy["loss"] - plain["loss"] == pytest.approx(2 * (excess + constants.LOSS_BELOW), abs=0.01)


def test_serve_routes(parser):
    server = build_server(0, {}, parser)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    idle = socket.create_connection(("127.0.0.1", server.server_port))
    try:
        html = urlopen(f"{url}/", timeout=5).read()
        assert b"Sentence diagrams" in html and b"/edit" not in html
        data = json.loads(urlopen(url, b"Run the test, and if it fails, check the log.").read())
        assert not data["passed"] and "FAIL" in data["report"]
        assert "fixed" not in data and data["blocks"] and data["sentences"][0]["tokens"]
    finally:
        idle.close()
        server.shutdown()


def test_mid_clause_line_chopping_fails_while_clause_breaks_pass(parser):
    chopped = ("We rerun the\nwhole build on\nthe main machine\nevery night so\n"
               "that the team\nsees the result\nin the morning.")
    bad = score(chopped, parser=parser)
    assert not bad["passed"] and {"breath_words", "idea_words", "block_lines"} <= rules(bad)
    assert bad["sentences"][0]["clauses"] == 2
    good = score("Run the test,\nand if it fails,\ncheck the log.", parser=parser)
    assert good["passed"] and good["sentences"][0]["clauses"] == 3


def test_fenced_short_prose_fails_while_real_code_block_is_skipped(parser):
    prose = ("```\nWhen in the Course\nof human events,\nit becomes necessary\n"
             "for one people\nto dissolve the\npolitical bands which\n"
             "have connected them\nwith another, they\nshould declare why.\n```")
    assert not score(prose, parser=parser)["passed"]
    code = "```\nimport os\ndef greet(name):\n    x = name.strip()\n    return None\n```"
    parsed = lines(code)
    assert all(line.kind == "break" for line in parsed) and score(code, parser=parser)["words"] == 0


def test_inline_backticks_and_fake_links_cannot_hide_prose(parser):
    backtick = "`When in the Course of human events it becomes necessary for one people to dissolve the political bands which have connected them with another.`"
    fake_link = "[link](When in the Course of human events it becomes necessary for one people to dissolve the political bands.)"
    assert not score(backtick, parser=parser)["passed"]
    assert not score(fake_link, parser=parser)["passed"]
    assert lines("- run `uv run pytest -q` for [the build](http://x.y)")[0].text == "run code for the build"


def test_hard_words_are_case_insensitive_and_unrounded(parser):
    assert "hard_words" in rules(score("Kubernetes Necessitates Comprehensive Documentation.", parser=parser))
    assert "hard_words" in rules(score("KUBERNETES NECESSITATES", parser=parser))
    half = "We need a good test run on the main box right now so it necessitates care."
    assert "hard_words" in rules(score(f"{half} {half}", parser=parser))


def test_one_hard_word_passes_in_a_short_reply(parser):
    for tail in ("", "\n\nBuilds took 10, 12, 14, 16, 18 and 20 minutes.\n\nTests took 11, 13, 15 and 17 minutes."):
        result = score(f"Kubernetes is updated.{tail}", parser=parser)
        assert "hard_words" not in rules(result) and "hard_words" not in feedback.borderline(result)


def test_quote_adds_no_phantom_token(parser):
    result = score('"Run the test."', parser=parser)
    assert result["words"] == 3 and len(result["sentences"]) == 1


def test_headings_and_tables_do_not_reset_blocks(parser):
    glued = "# Step\n| a | b |\nOne.\nTwo.\nThree."
    assert "block_lines" in rules(score(glued, parser=parser))
    spaced = "# Step\n\n| a | b |\n\nOne.\nTwo.\nThree."
    assert "block_lines" not in rules(score(spaced, parser=parser))


def test_rescore_updates_cached_replies_and_picks(tmp_path, parser, capsys):
    replies_path, picks_path = tmp_path / "replies.jsonl", tmp_path / "picks.jsonl"
    ids = ["r1", "r2", "r3"]
    texts = ["Run it.", "Check it.", "Run the test, and if it fails, check the log."]
    write(replies_path, [{"id": i, "text": t, "values": dict.fromkeys(RULES, 0)} for i, t in zip(ids, texts)])
    write(picks_path, [{"ids": ids, "chosen": 0, "values": [dict.fromkeys(RULES, 0)] * 3}])
    assert run(["rescore", "--replies", str(replies_path), "--picks", str(picks_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {"replies": 3, "picks": 1}
    saved_replies = [json.loads(line) for line in replies_path.read_text(encoding="utf-8").splitlines()]
    saved_picks = [json.loads(line) for line in picks_path.read_text(encoding="utf-8").splitlines()]
    assert saved_replies[2]["values"]["line_ideas"] == 3
    assert saved_picks[0]["values"][2]["line_ideas"] == 3


def test_macro_cleaning_guards_and_normalization():
    text = "I checked `alpha.py` and `beta.py` on Jan 12, 2026. It failed."
    a_start, a_end = text.index("`alpha.py`"), text.index("`alpha.py`") + len("`alpha.py`")
    b_start, b_end = text.index("`beta.py`"), text.index("`beta.py`") + len("`beta.py`")
    it_start, it_end = text.index("It"), text.index("It") + 2
    j_start, j_end = text.index("Jan 12, 2026"), text.index("Jan 12, 2026") + len("Jan 12, 2026")
    i_start, i_end = 0, 1
    fake_coref = {
        "clusters_char": [
            [[i_start, i_end], [it_start, it_end]],
            [[j_start, j_end], [j_start, j_end]],
            [[a_start, a_end], [b_start, b_end], [it_start, it_end]],
        ],
        "clusters_str": [
            ["I", "It"],
            ["Jan 12, 2026", "Jan 12, 2026"],
            ["`alpha.py`", "`beta.py`", "It"],
        ],
    }
    cleaned = macro.clean_clusters(text, fake_coref)
    assert len(cleaned) == 2
    assert cleaned[0][0]["code"] == "`alpha.py`"
    assert [m["norm"] for m in cleaned[1]] == ["`beta.py`", "it"]
    assert macro.norm_hyphen("fast - coref") == "fast-coref"


def test_macro_ud_fallback_shell_nouns_and_chop_resistance(parser):
    dense = (
        "Alice built the auth module.\n"
        "Bob wrote the billing service.\n"
        "Carol tested the gateway router.\n"
        "Alice deleted the auth module while Bob saved the billing service and Carol closed the gateway router.\n"
        "This thing takes time and one way fixes the issue."
    )
    chopped = (
        "Alice built\nthe auth module.\n"
        "Bob wrote\nthe billing service.\n"
        "Carol tested\nthe gateway router.\n"
        "Alice deleted\nthe auth module while Bob saved\nthe billing service and Carol closed\nthe gateway router."
    )
    res_dense = score(dense, parser=parser)
    res_chop = score(chopped, parser=parser)
    assert res_dense["macro"]["source"] == "ud"
    assert res_dense["macro"]["peak_live"] >= 3
    assert "thing" not in {t["label"] for t in res_dense["macro"]["topics"]}
    assert res_chop["macro"]["peak_live"] >= res_dense["macro"]["peak_live"]


def test_macro_mock_coref_server_and_report_detail(parser):
    text = (
        "Alpha service handles auth.\n"
        "Beta worker runs jobs.\n"
        "Gamma proxy routes traffic.\n"
        "Delta cache stores tokens.\n"
        "Epsilon queue buffers tasks.\n"
        "It retries Alpha, Beta, Gamma, Delta, and Epsilon."
    )

    class MockModel:
        def predict(self, texts, max_tokens_in_batch=5000):
            class Pred:
                def get_clusters(self, as_strings=True):
                    if as_strings:
                        return [["Alpha", "Alpha"], ["Beta", "Beta"], ["Gamma", "Gamma"], ["Delta", "Delta"], ["Epsilon", "Epsilon"]]
                    pairs = []
                    for word in ("Alpha", "Beta", "Gamma", "Delta", "Epsilon"):
                        p1 = text.index(word)
                        p2 = text.index(word, p1 + 1)
                        pairs.append([[p1, p1 + len(word)], [p2, p2 + len(word)]])
                    return pairs

            return [Pred()]

    server = HTTPServer(("127.0.0.1", 0), coref.make_handler(MockModel()))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/coref"
    try:
        res = score(text, parser=parser, coref_url=url)
    finally:
        server.shutdown()
    assert res["macro"]["source"] == "hybrid"
    assert res["macro"]["peak_live"] >= 5
    assert "peak_live" in rules(res)
    detailed = report(res, detail=True)
    assert "macro [hybrid]" in detailed
    assert res["macro"]["peak_topics"][0] in detailed


def test_cli_peak_live_override_and_web_analyze(tmp_path, capsys, parser):
    text = (
        "Alpha starts.\nBeta starts.\nGamma starts.\n"
        "Alpha ends, Beta ends, Gamma ends."
    )
    sample = tmp_path / "sample.md"
    sample.write_text(text, encoding="utf-8")
    code = run(["score", str(sample), "--peak-live", "2"])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["limits"]["peak_live"] == 2
    assert "peak_live" in {p["rule"] for p in out["problems"]}
    web_res = analyze(text, {}, parser)
    assert web_res["llm_feedback"] == report(web_res, False)
    assert web_res["report"] == report(web_res, True)
    assert "macro" in web_res
    assert "live" in web_res["macro"] and "clauses" in web_res["macro"] and web_res["blocks"]


def _mock_dog_model():
    class Pred:
        def get_clusters(self, as_strings=True):
            return [["dog", "He"]] if as_strings else [[[11, 14], [25, 27]]]

    class Model:
        def predict(self, texts, max_tokens_in_batch=5000):
            return [Pred()]

    return Model()


def test_coref_idle_shutdown_cleans_state(tmp_path, monkeypatch):
    monkeypatch.delenv("STRATA_COREF_URL", raising=False)
    state = tmp_path / "coref.json"
    thread = threading.Thread(
        target=coref.serve,
        kwargs={"port": 0, "state_path": state, "idle_seconds": 0.15, "model": _mock_dog_model()},
        daemon=True,
    )
    thread.start()
    deadline = time.monotonic() + 2.0
    while coref.endpoint(state_path=state) is None and time.monotonic() < deadline:
        time.sleep(0.02)
    res = coref.predict("Hello. The dog is brown. He barks.", state_path=state, auto_start=False)
    assert res is not None and res["clusters_str"] == [["dog", "He"]]
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert not state.exists()
    with pytest.raises(coref.CorefError):
        coref.predict("Hello. The dog is brown. He barks.", state_path=state, auto_start=False)


def test_coref_lazy_autostart_and_stale_recovery(tmp_path, monkeypatch):
    monkeypatch.delenv("STRATA_COREF_URL", raising=False)
    monkeypatch.setattr(coref, "START_POLL", 0.02)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]
    state = tmp_path / "coref.json"
    state.write_text(json.dumps({"url": f"http://127.0.0.1:{closed_port}/coref", "pid": 999999}), encoding="utf-8")
    spawns = []
    threads = []

    def fake_spawn(s_path, idle_seconds, token):
        spawns.append((s_path, idle_seconds))
        t = threading.Thread(
            target=coref.serve,
            kwargs={"port": 0, "state_path": s_path, "idle_seconds": 0.3, "model": _mock_dog_model(), "token": token},
            daemon=True,
        )
        threading.Timer(0.3, t.start).start()
        threads.append(t)
        return type("Proc", (), {"poll": lambda self: None if t.ident is None or t.is_alive() else 0})()

    monkeypatch.setattr(coref, "_spawn_daemon", fake_spawn)
    monkeypatch.setattr(coref, "coref_python", lambda: "python")
    try:
        r1 = coref.predict("Hello. The dog is brown. He barks.", state_path=state)
        r2 = coref.predict("Hello. The dog is brown. He barks.", state_path=state)
        assert r1 is not None and r1["clusters_str"] == [["dog", "He"]]
        assert r2 is not None and r2["clusters_str"] == [["dog", "He"]]
        assert len(spawns) == 1
    finally:
        for t in threads:
            t.join(timeout=3.0)
    state2 = tmp_path / "locked.json"
    coref._lock_path(state2).write_text("123", encoding="utf-8")
    assert coref.ensure_running(state_path=state2, wait=0.1) is None
    assert len(spawns) == 1


def test_coref_has_no_silent_fallback(tmp_path, monkeypatch, capsys):
    reply = tmp_path / "reply.md"
    reply.write_text("The dog barks.", encoding="utf-8")
    monkeypatch.delenv("STRATA_COREF_URL")
    monkeypatch.setattr(coref, "coref_python", lambda: None)
    with pytest.raises(coref.CorefError, match="not installed"):
        run(["check", str(reply)])
    monkeypatch.setattr(coref, "coref_python", lambda: "python")
    monkeypatch.setattr(coref, "START_WAIT", 0.1)
    monkeypatch.setattr(coref, "_spawn_daemon", lambda *_: type("Proc", (), {"poll": lambda self: None})())
    with pytest.raises(coref.CorefError, match="not ready"):
        run(["check", str(reply)])
    monkeypatch.setenv("STRATA_COREF_URL", "off")
    assert run(["check", str(reply), "--no-coref"]) == 0
    assert "PASS" in capsys.readouterr().out


@pytest.mark.parametrize("argv, code", [
    (["check", "missing.md"], 1), (["check", "-", "--bogus"], 1), (["nope"], 1), (["--help"], 0),
    (["check", "-"], 3), (["fix", "-", "--line-ideas", "0.5"], 3), (["check", "-", "--line-ideas", "3"], 0),
])
def test_exit_code_separates_failed_reply_from_error(argv, code, monkeypatch):
    monkeypatch.setattr("sys.argv", ["strata", *argv])
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(b"Run the test, and if it fails, check the log.")))
    monkeypatch.setattr("sys.stdout", io.TextIOWrapper(io.BytesIO()))
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == code


def test_coref_busy_daemon_is_not_duplicated(tmp_path, monkeypatch):
    monkeypatch.delenv("STRATA_COREF_URL")
    monkeypatch.setattr(coref, "START_WAIT", 0.5)
    monkeypatch.setattr(coref, "_post_coref", lambda *_: time.sleep(0.6))
    monkeypatch.setattr(coref, "_spawn_daemon", lambda *_: pytest.fail("started a second daemon"))
    state = tmp_path / "busy.json"
    state.write_text(json.dumps({"url": "http://127.0.0.1:9/coref"}), encoding="utf-8")
    with pytest.raises(coref.CorefError, match="not ready"):
        coref.predict("The dog barks.", state_path=state)


def test_coref_daemon_respects_a_lock_it_does_not_own(tmp_path, monkeypatch):
    state = tmp_path / "coref.json"
    lock = coref._lock_path(state)
    lock.write_text("other", encoding="utf-8")
    monkeypatch.setattr(coref, "START_WAIT", 0.2 - coref.START_LOCK_TTL)
    for token in (None, "mine"):
        with pytest.raises(SystemExit, match="still starting"):
            coref.serve(port=0, state_path=state, idle_seconds=0.1, model=_mock_dog_model(), token=token)
    assert lock.read_text() == "other" and not state.exists()
    lock.unlink()
    close = coref._CorefServer.server_close
    monkeypatch.setattr(coref._CorefServer, "server_close", lambda self: (close(self), lock.write_text("next")))
    coref.serve(port=0, state_path=state, idle_seconds=0.1, model=_mock_dog_model())
    assert lock.read_text() == "next" and not state.exists()


def test_coref_failed_load_frees_the_lock(tmp_path, monkeypatch, capsys):
    state = tmp_path / "coref.json"
    monkeypatch.setattr(coref, "_load_model", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        coref.serve(port=0, state_path=state)
    assert not coref._lock_path(state).exists()
    coref.serve(port=0, state_path=state, idle_seconds=0.1, model=_mock_dog_model())
    assert "http://" in capsys.readouterr().out


def test_coref_waits_for_another_start_without_loading_again(tmp_path, monkeypatch, capsys):
    state = tmp_path / "coref.json"
    lock = coref._lock_path(state)
    lock.write_text("other", encoding="utf-8")
    server = HTTPServer(("127.0.0.1", 0), coref.make_handler(_mock_dog_model()))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(coref, "_load_model", lambda: pytest.fail("loaded a second model"))

    def finish():
        coref._write_state(state, {"url": f"http://127.0.0.1:{server.server_port}/coref", "pid": 1})
        lock.unlink()

    threading.Timer(0.3, finish).start()
    try:
        coref.serve(port=0, state_path=state)
        assert "already running" in capsys.readouterr().out
        assert json.loads(state.read_text())["pid"] == 1 and not lock.exists()
    finally:
        server.shutdown()
        server.server_close()


def test_coref_takes_over_after_a_killed_start(tmp_path, monkeypatch, capsys):
    state = tmp_path / "coref.json"
    coref._lock_path(state).write_text("killed", encoding="utf-8")
    monkeypatch.setattr(coref, "START_LOCK_TTL", 0.5)
    coref.serve(port=0, state_path=state, idle_seconds=0.1, model=_mock_dog_model())
    assert "http://" in capsys.readouterr().out and not coref._lock_path(state).exists()


def test_coref_second_daemon_restores_state(tmp_path, monkeypatch):
    monkeypatch.delenv("STRATA_COREF_URL")
    server = HTTPServer(("127.0.0.1", 0), coref.make_handler(_mock_dog_model()))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        coref.serve(port=server.server_port, state_path=tmp_path / "coref.json")
        assert coref.endpoint(state_path=tmp_path / "coref.json") == f"http://127.0.0.1:{server.server_port}/coref"
    finally:
        server.shutdown()
        server.server_close()


def test_coref_model_download_is_checked_and_reused(tmp_path):
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("config.json", "{}")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    target = tmp_path / "home" / "model"
    with pytest.raises(ValueError):
        coref.model_path(target, archive.as_uri(), "0" * 64)
    assert list(target.parent.iterdir()) == []
    assert coref.model_path(target, archive.as_uri(), digest) == str(target)
    archive.unlink()
    assert coref.model_path(target, archive.as_uri(), digest) == str(target)
    assert [item.name for item in target.parent.iterdir()] == ["model"]
    assert (target / "config.json").read_text() == "{}"


def test_macro_multiline_sentence_coref_mapping(parser):
    from strata.text import units

    text = (
        "Alice built the\n"
        "billing service and\n"
        "tested the gateway.\n"
        "Bob wrote the auth module.\n"
        "It passed."
    )
    parsed_units = units(lines(text))
    trees = parser.parse([u.text for u in parsed_units])
    clauses = macro.extract_clauses(text, parsed_units, trees)
    l_starts, l_lengths = macro.line_starts(text)
    gw_start = text.index("the gateway")
    gw_end = gw_start + len("the gateway")
    gw_clause = macro.char_to_clause(text, gw_start, gw_end, clauses, l_starts, l_lengths)
    assert 3 in clauses[gw_clause]["lines"]
    assert any(h["key"] == "gateway" for h in clauses[gw_clause]["ud_heads"])
    it_start = text.index("It")
    fake_coref = {
        "clusters_char": [[[gw_start, gw_end], [it_start, it_start + 2]]],
        "clusters_str": [["the gateway", "It"]],
    }
    res = score(text, parser=parser, coref_data=fake_coref)
    gw_topics = [tp for tp in res["macro"]["topics"] if tp["label"] == "gateway"]
    assert len(gw_topics) == 1
    assert gw_topics[0]["first_line"] <= 3
    assert gw_topics[0]["last_line"] == 5


def test_indented_code_untouched_while_nested_bullets_reshape(parser):
    indented = "    # Run the test, and if it fails, check the log.\n"
    assert fix(indented, parser=parser) == indented
    nested = "- Top\n  - Sub\n    - Deep, and if it fails, check the log.\n"
    shaped = fix(nested, parser=parser)
    assert shaped != nested
    assert "      - " in shaped


def test_fence_in_nested_list_is_untouched(parser):
    text = "- Top\n  - Sub\n    ```python\n    # Run the test, and if it fails, check the log.\n    ```\n"
    assert fix(text, parser=parser) == text


@pytest.mark.parametrize("lead", ["1. Top\n\n", "10. Top\n\n", "- Top\n\n", "- Top\n  - Sub\n    ```\n    x = 1\n    ```\n\n"])
@pytest.mark.parametrize("mark", ["", "- "])
def test_indented_list_text_is_prose(lead, mark):
    last = lines(f"{lead}    {mark}Run foo.py now.\n")[-1]
    assert last.plain and last.text == "Run foo.py now."


def test_mismatched_fences_keep_inner_lines_untouched(parser):
    mixed = "```\n~~~\nRun the test, and if it fails, check the log.\n~~~\n```\n"
    assert fix(mixed, parser=parser) == mixed
    four_ticks = "````\n```\nRun the test, and if it fails, check the log.\n```\n````\n"
    assert fix(four_ticks, parser=parser) == four_ticks


def test_ordered_list_indents_nested_bullets_by_marker_width(parser):
    import mistune

    src = "1. Run the test, and if it fails, check the log."
    out = fix(src, parser=parser)
    child_lines = [ln for ln in out.splitlines()[1:] if ln.strip()]
    assert child_lines and all(ln.startswith("   - ") for ln in child_lines)
    ast = mistune.create_markdown(renderer="ast")(out)
    assert len(ast) == 1 and ast[0]["type"] == "list" and ast[0]["attrs"]["ordered"] is True
    children = ast[0]["children"][0]["children"]
    assert any(node["type"] == "list" and node["attrs"]["ordered"] is False for node in children)


def test_quoted_sentences_preserve_source_order(parser):
    text = 'He said "Alice starts now".\nAlice left.'
    res = score(text, parser=parser, coref_data=None)
    alice_topics = [tp for tp in res["macro"]["topics"] if tp["label"] == "alice"]
    assert len(alice_topics) == 1
    assert alice_topics[0]["first_line"] == 1
    assert alice_topics[0]["last_line"] == 2
    assert res["macro"]["peak_live"] == 1


def test_inline_code_maps_to_specific_clause(parser):
    from strata.text import units

    two_codes = "`alpha.py` failed. `beta.py` failed."
    res = score(two_codes, parser=parser, coref_data=None)
    assert res["macro"]["topics"] == []

    wrapped = 'He said "fix `alpha.py` soon" and edited `beta.py`.'
    parsed_units = units(lines(wrapped))
    trees = parser.parse([u.text for u in parsed_units])
    clauses = macro.extract_clauses(wrapped, parsed_units, trees)
    clause_by_text = {c["text"]: c for c in clauses}
    assert any("`beta.py`" in txt and "`alpha.py`" not in txt for txt in clause_by_text)
    assert any("`alpha.py`" in txt and "`beta.py`" not in txt for txt in clause_by_text)


def test_coref_http_json_selects_scheme_and_rejects_unsupported(monkeypatch):
    import http.client

    calls = []

    class FakeResp:
        status = 200

        def read(self):
            return b'{"ok": true}'

    def fake_conn(kind):
        class Conn:
            sock = None

            def __init__(self, host, port=None, timeout=None):
                calls.append((kind, host, port))

            def connect(self):
                pass

            def request(self, method, path, body=None, headers=None):
                pass

            def getresponse(self):
                return FakeResp()

            def close(self):
                pass

        return Conn

    monkeypatch.setattr(http.client, "HTTPConnection", fake_conn("http"))
    monkeypatch.setattr(http.client, "HTTPSConnection", fake_conn("https"))
    assert coref._http_json("GET", "https://coref.example.com/coref") == {"ok": True}
    assert coref._http_json("GET", "https://coref.example.com:8443/coref") == {"ok": True}
    assert coref._http_json("GET", "http://127.0.0.1:8766/coref") == {"ok": True}
    assert coref._http_json("GET", "ftp://example.com/coref") is None
    assert calls == [
        ("https", "coref.example.com", None),
        ("https", "coref.example.com", 8443),
        ("http", "127.0.0.1", 8766),
    ]


def test_zero_valued_limits_handle_pass_and_fail(parser):
    import math

    ok = score("Run it.", {"hard_words": 0}, parser=parser)
    assert ok["passed"] and math.isfinite(ok["loss"])
    bad = score("Kubernetes necessitates comprehensive documentation.", {"hard_words": 0}, parser=parser)
    assert not bad["passed"] and math.isfinite(bad["loss"]) and bad["loss"] > 0
    hw = [p for p in bad["problems"] if p["rule"] == "hard_words"][0]
    assert hw["severity"] > 1


def test_fix_write_scores_before_modifying_file(tmp_path, monkeypatch):
    src = tmp_path / "note.md"
    original = "Run the test, and if it fails, check the log.\n"
    src.write_text(original, encoding="utf-8")

    def boom(*args, **kwargs):
        raise coref.CorefError("not ready")

    monkeypatch.setenv("STRATA_COREF_URL", "http://127.0.0.1:1/coref")
    with monkeypatch.context() as m:
        m.setattr(coref, "predict", boom)
        with pytest.raises(coref.CorefError):
            run(["fix", str(src), "--write"])
    assert src.read_text(encoding="utf-8") == original

    many = tmp_path / "many.md"
    many.write_text("One.\nTwo.\nThree.\nFour.\nFive.\n", encoding="utf-8")
    assert run(["fix", str(many), "--write", "--block-lines", "4", "--no-coref"]) == 3
    assert many.read_text(encoding="utf-8").startswith("- One.")




