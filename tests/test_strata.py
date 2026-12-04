import json

import pytest

from strata import LIMITS, Parser, dialog, feedback, report, score
from strata.cli import run
from strata.text import blocks, lines


@pytest.fixture(scope="module")
def parser():
    return Parser()


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    for name in ("PREFS", "ASKED", "QUESTION"):
        monkeypatch.setattr(feedback, name, tmp_path / f"{name}.json")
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
    assert [l.kind for l in parsed] == ["break"] * 4 + ["item"]
    assert parsed[-1].text == "item code link"
    code = "```\nresult = run(args, timeout=30)\nfor name in sorted(names): print(name)\nuser.profile.update(name, email, phone, city, zip)\n```"
    assert all(l.kind == "break" for l in lines(code))


def test_wikilinks_and_data_lines():
    assert lines("[[2026-11-20|lent]] it to [[Sam]]")[0].text == "lent it to Sam"
    assert [l.kind for l in lines('{"a": 1}\n[{"b": 2}]\n[x] done')] == ["cell", "cell", "prose"]


def test_table_cells_are_scored(parser):
    parsed = lines("| rule | limit |\n|---|---|\n| gap | 22 |")
    assert [l.sentences for l in parsed] == [["rule", "limit"], [], ["gap", "22"]]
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
    assert run(["check", str(fenced), "--line-ideas", "4"]) == 1
    assert '"line_ideas": {"value": 5' in capsys.readouterr().out


def test_list_items_link_to_the_item_before(parser):
    [tree] = parser.parse(["We need apples, pears, plums, grapes, lemons, limes, melons, berries, peaches, cherries, figs and a few ripe dates."])
    assert tree.gap()[0] < 6


def test_wall_of_text_fails(parser):
    wall = "\n".join(["The hook reads the reply and checks each line."] * 6)
    assert {"block_words", "block_lines"} <= rules(score(wall, {"block_words": 50}, parser))


def test_items_are_their_own_blocks():
    assert [len(b) for b in blocks(lines("- one\n- two\n  more\n\npara"))] == [1, 2, 1]


def test_hard_words_are_named(parser):
    result = score("Configuration initialization necessitates comprehensive documentation.", parser=parser)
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
    assert run(["check", str(bad)]) == 1
    assert capsys.readouterr().out == 'FAIL {"line_ideas": {"value": 3, "limit": 2, "line": 1}}\n'
    assert run(["check", str(bad), "--line-ideas", "3"]) == 0
    capsys.readouterr()
    assert run(["score", str(bad), "--line-ideas", "2.5"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["values"]["line_ideas"] == 3 and "line_ideas" in out["report"]
    assert run(["score", str(good)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["defaults"] == LIMITS and out["values"].keys() == LIMITS.keys()


def test_empty_reply_has_every_value():
    assert score("")["values"] == dict.fromkeys(LIMITS, 0)


def test_prefs_are_user_limits_and_flags_override(tmp_path, capsys):
    reply = tmp_path / "reply.md"
    reply.write_text("Run the test, and if it fails, check the log.", encoding="utf-8")
    feedback.save(feedback.PREFS, {"line_ideas": 3, "unknown": 1})
    assert run(["check", str(reply)]) == 0
    assert run(["check", str(reply), "--line-ideas", "2"]) == 1
    feedback.save(tmp_path / "mine.json", {"line_ideas": 2})
    assert run(["check", str(reply), "--prefs", str(tmp_path / "mine.json")]) == 1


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
    markdown = "# Title\n- **tests** `x`\n```\na = 1\n```"
    assert dialog.spans(markdown) == [
        ("Title\n", "heading"), ("• ", "bullet"), ("tests", "bold"), (" ", ""), ("x", "code"), ("\n", ""),
        ("a = 1\n", "code")]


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
    assert run(["check", str(fenced)]) == 1


def test_typo_flag_is_an_error():
    with pytest.raises(SystemExit):
        run(["check", "-", "--lin-ideas", "1"])


def test_whole_limits_show_as_int(parser):
    assert score("Run the test.", {"line_ideas": 4.0}, parser)["limits"]["line_ideas"] == 4


def test_bad_lowers_a_whole_limit_by_one():
    question = {"values": {"i": 4}, "limits": {"i": 4}, "defaults": {"i": 3}}
    assert feedback.learn({}, question, False) == {"i": 3}
