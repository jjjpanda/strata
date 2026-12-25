import hashlib
import io
import json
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
    coref,
    dialog,
    feedback,
    macro,
    report,
    score,
)
from strata.cli import main, run
from strata.markdown import spans
from strata.text import blocks, clean, lines
from strata.web import analyze, build_server


@pytest.fixture(scope="module")
def parser():
    return Parser()


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    for name in ("PREFS", "ASKED", "QUESTION", "ANSWERS"):
        monkeypatch.setattr(feedback, name, tmp_path / f"{name}.json")
    monkeypatch.setenv("STRATA_COREF_URL", "off")
    monkeypatch.setattr(coref, "DEFAULT_STATE", tmp_path / "coref.json")
    return tmp_path


def clause_texts(parser, text):
    return [c["text"] for c in score(text, parser=parser)["clauses"]]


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


@pytest.mark.parametrize("text, cleaned", [
    ("Restart `https://x.com` and `beta`.", "Restart code and code."),
    ("Open `curl https://x.com` (`--port`, `--prefs`).", "Open code (code, code)."),
    ("See <https://x.com> and https://y.com/a-b now.", "See link and link now."),
])
def test_links_in_backticks_keep_the_words_after_them(text, cleaned):
    assert clean(text) == cleaned


@pytest.mark.parametrize("text, topics", [
    ("Open `https://x.com` in Chrome.\nOpen `https://y.com` in Firefox.", []),
    ("Open `curl https://x.com` now.\nOpen `curl https://y.com` later.", []),
    ("Open `https://x.com` in Chrome.\nOpen `https://x.com` in Firefox.", ["`https://x.com`"]),
    ("Restart `https://x.com` and `beta`.\nCheck `beta` again.", ["`beta`"]),
])
def test_links_in_backticks_keep_their_own_topic(parser, text, topics):
    assert score(text, parser=parser, coref_data={"clusters": []})["macro"]["peak_topics"] == topics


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
    assert out["defaults"] == LIMITS and out["values"].keys() == LIMITS.keys() and "outline" not in out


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


@pytest.mark.parametrize("text", [
    "Skip it for now, and check it later.",
    "The build failed because of the cache, and it stopped because of the disk.",
])
def test_prepositional_phrases_are_not_clauses(parser, text):
    assert score(text, parser=parser)["values"]["line_ideas"] == 2


@pytest.mark.parametrize("text, clauses", [
    ("Run the test before checking the log and after clearing the cache.",
     ["Run the test", "before checking the log", "and after clearing the cache"]),
    ("Stop after checking the log or before running the test.",
     ["Stop", "after checking the log", "or before running the test"]),
    ("It failed; we retried; it passed; we left.",
     ["It failed", "we retried", "it passed", "we left"]),
    ("It failed, we retried, it passed, we left.",
     ["It failed", "we retried", "it passed", "we left"]),
    ("Run the test before checking the log and before the server starts up.",
     ["Run the test", "before checking the log", "and before the server starts up"]),
    ("Use the cache, then check the log and report any errors.",
     ["Use the cache", "then check the log", "and report any errors"]),
    ("Check the logs and re-run the test.",
     ["Check the logs", "and re-run the test"]),
    ("Run the test, and if it fails we can try again.",
     ["Run the test", "and if it fails", "we can try again"]),
    ("Run it before the server starts and before the client connects.",
     ["Run it", "before the server starts", "and before the client connects"]),
    ("The system failed because the server stopped and because the cache was cleared.",
     ["The system failed", "because the server stopped", "and because the cache was cleared"]),
    ("I ran the test, then checked the log, then fixed the bug.",
     ["I ran the test", "then checked the log", "then fixed the bug"]),
])
def test_joined_gerunds_and_spliced_clauses_split(parser, text, clauses):
    assert clause_texts(parser, text) == clauses


@pytest.mark.parametrize("text, ideas", [
    ("Run it if the test passes and if the server starts.", 3),
    ("Run the test because the cache was stale and because the disk was full.", 3),
    ("Run the test and if it fails check the log.", 3),
    ("Stop the server, then delete the cache, then restart it.", 3),
    ("Check the logs and re-run the test.", 2),
    ("Run the test, and if it fails we can try again.", 3),
    ("Run it before the server starts and before the client connects.", 3),
    ("The system failed because the server stopped and because the cache was cleared.", 3),
    ("I ran the test, then checked the log, then fixed the bug.", 3),
    ("Run the test before checking the log, and if it fails check the log.", 4),
    ("Run it before trying to build and before starting to test.", 3),
])
def test_joined_and_sequential_clauses_count_once(parser, text, ideas):
    assert score(text, parser=parser)["values"]["line_ideas"] == ideas


def test_hyphenated_verb_stays_intact(parser):
    assert clause_texts(parser, "Check the logs and re-run the test.") == ["Check the logs", "and re-run the test"]


def test_leading_conjunction_stays_on_its_clause(parser):
    tree = parser.parse(["But the server failed and we had to restart because it stopped."])[0]
    assert tree.split_point() == "and we had to"
    assert "But the server failed" in tree.diagram()


@pytest.mark.parametrize("aside", ["(it was down)", "[it was down]", "{it was down}", "((it was down))", "( it was down )"])
def test_bracketed_aside_is_its_own_clause(parser, aside):
    text = f"Restart the server {aside} and check the logs."
    assert clause_texts(parser, text) == ["Restart the server", "it was down", "and check the logs"]


@pytest.mark.parametrize("text", [
    "**Root cause:** the cache was cleared, so the build failed.",
    "- **Root cause**: the cache was cleared, so the build failed.",
    "- [x] **Root cause** — the cache was cleared, so the build failed.",
    "✅ __Root cause.__ The cache was cleared, so the build failed.",
    "- **1. Setup:** The cache was cleared, so the build failed.",
    "**1. Setup:** The cache was cleared, so the build failed.",
    "- **Input -> Output:** The cache was cleared, so the build failed.",
])
def test_bold_label_is_parsed_apart_from_its_text(parser, text):
    result = score(text, parser=parser)
    assert [(c["role"], c["parent"]) for c in result["clauses"]] == [("label", None), ("main", None), ("parataxis", 1)]
    assert result["clauses"][1]["text"].lower() == "the cache was cleared"
    assert result["values"]["line_ideas"] == 2


def test_bold_label_with_its_own_subject_counts_as_an_idea(parser):
    assert score("**The guard blocks it:** the rule failed.", parser=parser)["values"]["line_ideas"] == 2


def test_zero_idea_label_does_not_win_line_ideas_target(parser):
    detail_a = report(score("- **Run the tests and check the log:** Deploy it. Wait. Retry.", parser=parser), detail=True)
    assert "Put each sentence on its own line." in detail_a
    assert "and check the log" not in detail_a
    detail_b = report(score("- **Status:** Run the tests. Deploy the app. Notify the team.", parser=parser), detail=True)
    assert "Run the tests" in detail_b
    assert "Status  (main)" not in detail_b


def test_label_does_not_split_links_or_inline_code(parser):
    link_res = score("- [**Root cause:** detail](https://example.com) broke the build.", parser=parser)
    assert link_res["values"]["line_ideas"] == 1
    assert all("detail](link" not in c["text"] for c in link_res["clauses"])
    code_text = "- `**Root cause:** detail` and `foo_bar` broke the build."
    assert lines(code_text)[0].sentences == ["code and code broke the build."]
    code_res = score(code_text, parser=parser)
    assert [c["text"] for c in code_res["clauses"]] == ["`**Root cause:** detail` and `foo_bar` broke the build"]


def test_bold_line_is_a_heading_but_bold_words_stay_in_their_sentence(parser):
    titled = score("**Tests pass**\nThe guard blocks it because the rule fails.", parser=parser)
    assert [c["text"] for c in titled["clauses"]] == ["Tests pass", "The guard blocks it", "because the rule fails"]
    inline = score("**Parser** reads the file.\nWe saw\n**the old cache**\nin the log.", parser=parser)
    assert [c["text"] for c in inline["clauses"]] == ["Parser reads the file", "We saw the old cache in the log"]


def test_short_bold_text_is_not_a_drawing():
    assert [line.kind for line in lines("**A:** ok\n***\n*****\n**|** + **|**")] == ["prose", "break", "break", "break"]


def test_score_command_lists_clauses(tmp_path, capsys):
    bad = tmp_path / "bad.md"
    bad.write_text("Run the test, and if it fails, check the log.", encoding="utf-8")
    run(["score", str(bad)])
    assert json.loads(capsys.readouterr().out)["outline"].splitlines() == [
        "1. L1 main 3w: Run the test",
        "2. L1 conj 4w ->1: and … check the log",
        "3. L1 advcl 3w ->2: if it fails",
    ]


def test_clause_list_keeps_code_contractions_and_shared_topics(parser):
    result = score("The `x y` cache didn't clear.\n\nSo we clear the cache.", parser=parser)
    assert [(c["line"], c["text"], c["words"], c["topics"]) for c in result["clauses"]] == [
        (1, "The `x y` cache didn't clear", 5, ["cache"]), (3, "So we clear the cache", 5, ["cache"])]


def test_page_analysis_has_trees_and_blocks(parser):
    result = analyze("Run the test, and if it fails, check the log.", {}, parser)
    assert [t["form"] for t in result["sentences"][0]["tokens"]][:2] == ["Run", "the"]
    assert not result["passed"] and "outline" not in result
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
    assert [(r["reply"], r["good"], r["rules"]) for r in rows] == [("Run it.", False, ["i"])] * 2
    assert feedback.history()["i"][0] == 2


def test_each_rule_backs_off_then_settles(tmp_path, monkeypatch):
    clock = [1_000_000.0]
    monkeypatch.setattr(feedback.time, "time", lambda: clock[0])
    monkeypatch.setattr(feedback.subprocess, "Popen", lambda *a, **k: None)

    def asked(*rules):
        feedback.QUESTION.unlink(missing_ok=True)
        feedback.ASKED.unlink(missing_ok=True)
        values = dict.fromkeys(rules, 2)
        feedback.ask("reply", {"values": values, "limits": values, "defaults": values}, tmp_path / "p.json")
        return set(feedback.load(feedback.QUESTION, {}).get("values", {}))

    for wait in (3600, 4 * 3600, 24 * 3600, 7 * 24 * 3600):
        feedback.keep({"reply": "r", "good": True, "rules": ["gap"]})
        clock[0] += wait - 1
        assert asked("gap", "line_ideas") == {"line_ideas"}
        clock[0] += 1
        assert asked("gap") == {"gap"}
    feedback.keep({"reply": "r", "good": True, "rules": ["gap"]})
    feedback.keep({"reply": "r", "good": True, "rules": ["line_ideas"]})
    clock[0] += 365 * 24 * 3600
    assert asked("gap", "line_ideas") == {"line_ideas"}


@pytest.mark.parametrize("argv, left", [(["reset", "gap"], {"line_ideas"}), (["reset"], set())])
def test_reset_clears_one_or_all_rules(argv, left):
    for _ in range(5):
        feedback.keep({"reply": "r", "good": True, "rules": ["gap", "line_ideas"]})
    assert run(argv) == 0
    assert set(feedback.history()) == left
    assert len(feedback.ANSWERS.read_text(encoding="utf-8").splitlines()) == 6


def test_reset_rejects_an_unknown_rule():
    with pytest.raises(SystemExit):
        run(["reset", "gaps"])


def test_old_and_broken_answer_rows_are_ignored():
    feedback.ANSWERS.write_bytes(
        b'{"reply": "old", "good": true, "time": 1}\nnot json\n\xff\n[1]\n5\n{"rules": 3}\n'
        b'{"rules": ["gap"]}\n{"rules": ["gap"], "time": 2}\n{"rules": ["ga')
    assert feedback.history() == {"gap": (1, 2.0)}


def test_not_ready_has_no_off_hint():
    assert "--no-coref" not in coref.NOT_READY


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
        assert "outline" not in data and data["blocks"] and data["sentences"][0]["tokens"]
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
        "The server starts.\nThe client starts.\nThe worker starts.\n"
        "The server stops, the client stops, and the worker stops."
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
    (["check", "-"], 3), (["check", "-", "--line-ideas", "3"], 0),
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


@pytest.mark.parametrize("lead", ["1. Top\n\n", "10. Top\n\n", "- Top\n\n", "- Top\n  - Sub\n    ```\n    x = 1\n    ```\n\n"])
@pytest.mark.parametrize("mark", ["", "- "])
def test_indented_list_text_is_prose(lead, mark):
    last = lines(f"{lead}    {mark}Run foo.py now.\n")[-1]
    assert last.plain and last.text == "Run foo.py now."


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


@pytest.mark.parametrize("text, clauses", [
    ("Now let's run the tests on the server and check the logs.",
     ["Now let's run the tests on the server", "and check the logs"]),
    ("Let's run the tests on the server and check the logs.",
     ["Let's run the tests on the server", "and check the logs"]),
    ("First, let's fix the parser, and then let's run the tests on the server.",
     ["First let's fix the parser", "and then let's run the tests on the server"]),
])
def test_lets_stays_whole_and_shares_verb_bullet(parser, text, clauses):
    assert score(text, parser=parser)["values"]["line_ideas"] == 2
    assert clause_texts(parser, text) == clauses


@pytest.mark.parametrize("text, clauses", [
    ("Run the test and, if it fails, check the log.",
     ["Run the test", "and … check the log", "if it fails"]),
    ("Open the file and, when it loads, save a copy.",
     ["Open the file", "and … save a copy", "when it loads"]),
    ("Stop the server and, once it exits, delete the cache.",
     ["Stop the server", "and … delete the cache", "once it exits"]),
    ("Stop the server and after it exits, delete the cache.",
     ["Stop the server", "and after it exits", "delete the cache"]),
    ("Save the file and before it closes, make a copy.",
     ["Save the file", "and before it closes", "make a copy"]),
    ("Stop the server and once it exits, delete the cache.",
     ["Stop the server", "and once it exits", "delete the cache"]),
    ("Run the tests and after they pass, merge the branch.",
     ["Run the tests", "and … merge the branch", "after they pass"]),
    ("We stop the server and after it exits, we delete the cache.",
     ["We stop the server", "and … we delete the cache", "after it exits"]),
    ("Run the tests and, if they pass, merge the branch.",
     ["Run the tests", "and if they pass", "merge the branch"]),
    ("Run the tests and when they pass deploy the app.",
     ["Run the tests", "and when they pass", "deploy the app"]),
    ("Open the file and when it loads save a copy.",
     ["Open the file", "and when it loads", "save a copy"]),
    ("Run the build and if it fails check the log.",
     ["Run the build", "and if it fails", "check the log"]),
    ("Run the tests and if they help fix bugs, keep them.",
     ["Run the tests", "and … keep them", "if they help fix bugs"]),
    ("Run the tests and if they help fix bugs keep them.",
     ["Run the tests", "and if they help fix bugs", "keep them"]),
])
def test_intervening_condition_counts_once_and_keeps_clause(parser, text, clauses):
    assert score(text, parser=parser)["values"]["line_ideas"] == 3
    assert clause_texts(parser, text) == clauses


def test_steps_after_a_condition_stay_at_top_level(parser):
    text = "Run the tests and, if they pass, deploy the app and notify the team."
    assert score(text, parser=parser)["values"]["line_ideas"] == 4
    assert clause_texts(parser, text) == ["Run the tests", "and if they pass", "deploy the app", "and notify the team"]


def test_joined_conditions_stay_together(parser):
    text = "Wait if the tests fail and the log is empty."
    assert clause_texts(parser, text) == ["Wait", "if the tests fail", "and the log is empty"]


def test_infinitive_stays_in_the_condition(parser):
    [tree] = parser.parse(["Run the tests and if they start to fail, stop."])
    assert tree.count() == 3
    assert [tree.token(i).form for i in tree.clauses] == ["Run", "start", "stop"]


@pytest.mark.parametrize("text, topic", [
    ("Use `alpha`-based tests and restart `beta`.\nRun `beta` again.", "`beta`"),
    ("Open the `config`-driven build and check `cache`.\nClear `cache` now.", "`cache`"),
    ("Use non-`alpha` tests and restart `beta`.\nRun `beta` again.", "`beta`"),
    ("Use code-based tests and restart `beta`.\nRun `beta` again.", "`beta`"),
    ("Use code tests and restart `beta`.\nRun `beta` again.", "`beta`"),
    ("Use [x](url)-based tests and restart `beta`.\nRun `beta` again.", "`beta`"),
    ("Use non-https://x.y tests and open the link.\nCheck the link again.", "link"),
])
def test_hyphenated_placeholders_keep_topic_labels(parser, text, topic):
    result = score(text, parser=parser, coref_data={"clusters": []})
    assert result["macro"]["peak_live"] == 1
    assert result["macro"]["peak_topics"] == [topic]


def test_hyphenated_link_label_does_not_consume_a_url(parser):
    text = "Check [link](url)-based reports and open https://x.y now.\nCheck the link again."
    assert score(text, parser=parser, coref_data={"clusters": []})["macro"]["peak_live"] == 0


def test_hyphenated_compounds_score_alphabetic_parts(parser):
    result = score("Kubernetes-based containerization.", parser=parser)
    assert result["counted_words"] == 3
    assert "hard_words" in rules(result)
    detailed = report(result, detail=True)
    assert "kubernetes" in detailed and "containerization" in detailed
    assert score("It is a well-known, up-to-date tool.", parser=parser)["hard_words"] == 0


def test_conjunction_after_aside_starts_second_clause(parser):
    assert clause_texts(parser, "We can run the test, I think, and see if it works.") == ["We can run the test", "I think", "and see", "if it works"]


def test_conjunction_inside_subject_stays_with_subject(parser):
    text = "The items and all of their descendants are still present, and may be reinserted at another point in the tree, but will not be displayed."
    assert clause_texts(parser, text)[0] == "The items and all of their descendants are still present"


@pytest.mark.parametrize("text, clauses", [
    ("Keep the tests if possible and if they help catch bugs.",
     ["Keep the tests", "if possible", "and if they help catch bugs"]),
    ("Use the cache if you can and if it makes builds run faster.",
     ["Use the cache", "if you can", "and if it makes builds run faster"]),
    ("Use it when you can and when it lets users skip steps.",
     ["Use it", "when you can", "and when it lets users skip steps"]),
    ("Run the tests if you can and if they pass deploy the app.",
     ["Run the tests", "if you can", "and if they pass", "deploy the app"]),
])
def test_bare_complement_stays_in_a_joined_condition(parser, text, clauses):
    assert clause_texts(parser, text) == clauses


def test_bare_complement_in_a_joined_condition_is_no_idea(parser):
    text = "Keep the tests if possible and if they help catch bugs."
    assert score(text, parser=parser)["values"]["line_ideas"] == 3


@pytest.mark.parametrize("text, clauses", [
    ("It failed, so I tried again, but it still failed.",
     ["It failed", "so I tried again", "but it still failed"]),
    ("But it failed, so I tried again.",
     ["But it failed", "so I tried again"]),
    ("It was late, so I left, but she stayed.",
     ["It was late", "so I left", "but she stayed"]),
    ("The build broke, so we fixed it, and the tests passed.",
     ["The build broke", "so we fixed it", "and the tests passed"]),
    ("It failed and broke, so I tried again.",
     ["It failed", "and broke", "so I tried again"]),
])
def test_conjunction_moves_to_the_clause_it_starts(parser, text, clauses):
    assert clause_texts(parser, text) == clauses


@pytest.mark.parametrize("text, topics", [
    ("Open `https://x.com` in Chrome.\nOpen `https://y.com` in Firefox.", []),
    ("Open `curl https://x.com` now.\nOpen `curl https://y.com` later.", []),
    ("Open `curl https://x.com twice` now.\nOpen `curl https://y.com twice` later.", []),
    ("Open `curl https://x.com twice` now.\nOpen `curl https://x.com twice` later.", ["`curl https://x.com twice`"]),
    ("Open `the page at https://x.com with your own browser` now.\nOpen https://y.com later.", []),
])
def test_links_in_backticks_keep_labels_aligned(parser, text, topics):
    assert score(text, parser=parser, coref_data={})["macro"]["peak_topics"] == topics


def test_links_in_wrapped_html_are_no_topic(parser):
    badge = '<a href="https://x.com" target="_blank">\n<img src="https://x.com/a.svg" alt="Test">\n</a>\n'
    result = score(badge * 2, parser=parser, coref_data={})["macro"]
    assert "link" not in [topic["label"] for topic in result["topics"]]


@pytest.mark.parametrize("mention, topic", [
    ("the `config`-file", "`config`-file"),
    ("the non-`config`", "non-`config`"),
    ("the `config`", "`config`"),
])
def test_hyphenated_code_mentions_count_once_with_coref(parser, mention, topic):
    text = f"We opened {mention}.\nWe closed {mention}."
    first, second = text.index(mention), text.rindex(mention)
    places = [(first, first + len(mention)), (second, second + len(mention))]
    linked = {"clusters_char": [places], "clusters_str": [[mention, mention]]}
    for coref_data in (None, linked):
        result = score(text, parser=parser, coref_data=coref_data)["macro"]
        assert result["peak_live"] == 1
        assert result["peak_topics"] == [topic]


@pytest.mark.parametrize("text, count", [
    ("Let me know.", 1),
    ("Let me know if it fails.", 2),
    ("If it fails, let me know.", 2),
    ("Run the tests and let me know if they fail.", 3),
    ("Make sure the tests pass.", 2),
    ("Make sure that the tests pass.", 2),
    ("Make sure you run the tests before you push.", 3),
    ("Make it work.", 1),
    ("Make it clear.", 1),
    ("Help me fix it.", 1),
    ("Help me to fix it.", 1),
    ("I need you to check it.", 2),
])
def test_let_make_and_help_keep_their_verb(parser, text, count):
    assert parser.parse([text])[0].count() == count


def test_short_clear_sentence_skips_idea_words(parser):
    result = score("Antigravity's tool-done hook forgets to cancel the queued permission beep.", parser=parser)
    assert result["passed"] and "idea_words" not in feedback.borderline(result)


def test_code_spans_flag_and_skip_fences(parser):
    text = (
        "Check `alpha`, `beta`, `gamma`, `delta`, `epsilon`, `zeta`, `eta`, `theta`, and `alpha`.\n"
        "```py\n"
        "x = `not_counted`\n"
        "```\n"
        "Ready?"
    )
    result = score(text, parser=parser)
    assert "code_spans" in rules(result)
    assert result["values"]["code_spans"] == 9
    assert result["questions"] == 1
    assert "not_counted" not in result["code_terms"]
    detailed = report(result, detail=True)
    assert "alpha" in detailed
    assert f"counts clauses={len(result['clauses'])} code_spans=9 questions=1" in detailed


def test_code_spans_in_wikilinks_and_spaced_links(parser):
    spaced = " ".join(f"[`t{i}`](dir/my file.md)" for i in range(9))
    wiki = " ".join(f"[[note|`t{i}`]]" for i in range(9))
    for text in (spaced, wiki):
        result = score(text, parser=parser)
        assert "code_spans" in rules(result)
        assert result["values"]["code_spans"] == 9
        assert result["code_terms"] == [f"t{i}" for i in range(9)]


def test_wikilink_preserves_markdown_chars(parser):
    for name in ("__init__.py", "a*b*c", "a~~b~~c"):
        assert spans(f"[[{name}]]") == [(name, "link"), ("\n", "")]
    for escaped in (r"[[note|\`a\`]]", r"[[note|foo\`bar`]]"):
        assert score(escaped, parser=parser)["code_terms"] == []
