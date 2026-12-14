import json
import random
import threading
from http.server import HTTPServer
from urllib.request import urlopen

import pytest

from strata import (
    LIMITS,
    Parser,
    constants,
    dialog,
    feedback,
    gemma,
    harvest,
    picks,
    report,
    score,
    weights,
)
from strata.cli import run
from strata.shape import fix
from strata.text import blocks, lines
from strata.web import Edits, analyze, handler
from strata.weights import RULES, chances, features


@pytest.fixture(scope="module")
def parser():
    return Parser()


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    for name in ("PREFS", "ASKED", "QUESTION", "ANSWERS"):
        monkeypatch.setattr(feedback, name, tmp_path / f"{name}.json")
    monkeypatch.setattr(constants, "WEIGHTS", tmp_path / "weights.json")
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
    assert run(["check", str(fenced), "--line-ideas", "4"]) == 1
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
    assert out["defaults"] == LIMITS and out["values"].keys() == LIMITS.keys() and "fixed" not in out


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


def test_page_analysis_has_trees_and_fix(parser):
    result = analyze("Run the test, and if it fails, check the log.", {}, parser)
    assert [t["form"] for t in result["sentences"][0]["tokens"]][:2] == ["Run", "the"]
    assert result["fixed_passed"] and not result["passed"]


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


def test_edit_routes(tmp_path, parser, monkeypatch):
    excerpts, log = tmp_path / "excerpts.jsonl", tmp_path / "edits.jsonl"
    write(excerpts, [
        {"id": "e1", "source": "claude", "text": "Run the test, and if it fails, check the log."},
        {"id": "e2", "source": "codex", "text": "All done."},
    ])
    monkeypatch.setattr(gemma, "draft", lambda text, url=constants.GEMMA_URL: f"short: {text}")
    monkeypatch.setattr(gemma, "lost", lambda original, rewrite, url=constants.GEMMA_URL: "None.")
    server = HTTPServer(("127.0.0.1", 0), handler({}, parser, Edits(excerpts, log, "http://127.0.0.1:9999")))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        html = urlopen(f"{url}/edit").read()
        assert b"Check lost" in html and b'id="preview"' in html and b"<details" in html
        first = json.loads(urlopen(f"{url}/next").read())
        assert (first["id"], first["done"], first["total"]) == ("e1", 0, 2)
        scored = json.loads(urlopen(f"{url}/score", first["text"].encode()).read())
        assert not scored["passed"] and "FAIL" in scored["report"]
        drafted = json.loads(urlopen(f"{url}/draft", json.dumps({"text": first["text"]}).encode()).read())
        assert drafted["draft"] == f"short: {first['text']}"
        lost = json.loads(urlopen(f"{url}/lost", json.dumps({"original": first["text"], "rewrite": "Run it."}).encode()).read())
        assert lost["lost"] == "None."
        saved = json.loads(urlopen(f"{url}/save", json.dumps({
            "id": "e1", "source": "claude", "original": first["text"],
            "draft": drafted["draft"], "edited": "Run it.", "lost": "None.", "skipped": False,
        }).encode()).read())
        assert saved["edited"] == "Run it." and not saved["skipped"]
        second = json.loads(urlopen(f"{url}/next").read())
        assert (second["id"], second["done"], second["total"]) == ("e2", 1, 2)
        urlopen(f"{url}/save", json.dumps({"id": "e2", "original": second["text"], "skipped": True}).encode()).read()
        assert json.loads(urlopen(f"{url}/next").read()) == {"done": 2, "total": 2}
    finally:
        server.shutdown()
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [(r["id"], r["skipped"]) for r in rows] == [("e1", False), ("e2", True)]


def test_gemma_draft_and_lost(monkeypatch):
    calls = []

    class FakeResponse:
        def __init__(self, content):
            self.content = content

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": self.content}}]}).encode()

    def fake_urlopen(request, timeout=0):
        calls.append((request.full_url, json.loads(request.data.decode()), timeout))
        return FakeResponse("  concise reply  " if len(calls) == 1 else "  - missing detail  ")

    monkeypatch.setattr(gemma.urllib.request, "urlopen", fake_urlopen)
    assert gemma.draft("long text", url="http://127.0.0.1:11400/", model="test-model", examples=[("ex1", "out1")]) == "concise reply"
    assert gemma.lost("long text", "concise reply", url="http://127.0.0.1:11400", model="test-model") == "- missing detail"
    assert calls[0][0] == "http://127.0.0.1:11400/v1/chat/completions"
    assert calls[0][1]["model"] == "test-model"
    assert calls[0][1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert [(m["role"], m["content"]) for m in calls[0][1]["messages"][1:]] == [
        ("user", "ex1"), ("assistant", "out1"), ("user", "long text"),
    ]
    assert "Original:\nlong text\n\nRewrite:\nconcise reply" == calls[1][1]["messages"][1]["content"]


def test_gemma_demos_and_distill(tmp_path, parser, monkeypatch):
    excerpts, edits, out = tmp_path / "excerpts.jsonl", tmp_path / "edits.jsonl", tmp_path / "synth.jsonl"
    write(edits, [
        {"id": "d1", "original": "Long one.", "edited": "Short one.", "skipped": False},
        {"id": "d2", "original": "Skip me.", "edited": "Nope.", "skipped": True},
    ])
    long1 = (
        "Run the full test suite on the main box right now, and if it fails on any step, "
        "check the worker log before restarting the service on the node."
    )
    long2 = (
        "Wait until the container build finishes on the staging host before checking the startup logs "
        "and opening a follow-up ticket for the remaining configuration fixes."
    )
    long3 = (
        "Verify the database migration script against a snapshot of production rows before running "
        "the automated rollout across every region in the primary cluster today."
    )
    write(excerpts, [
        {"id": "d1", "source": "claude", "text": "Long one."},
        {"id": "x1", "source": "claude", "text": long1},
        {"id": "x2", "source": "codex", "text": long2},
        {"id": "x3", "source": "antigravity", "text": long3},
    ])
    assert gemma.demos(edits) == [("Long one.", "Short one.")]
    good1 = (
        "Run the test suite on the main box.\n"
        "If it fails -> check the worker log.\n"
        "Then restart the service on the node."
    )
    bad1 = (
        "Run the full test suite on the main box, and if it fails on any step, "
        "check the worker log before restarting the service."
    )
    good2 = (
        "Wait until the container build finishes on staging.\n"
        "Then check the startup logs.\n"
        "Open a ticket for the remaining configuration fixes."
    )

    def fake_draft(text, url=constants.GEMMA_URL, model=constants.GEMMA_MODEL, examples=()):
        assert examples == [("Long one.", "Short one.")]
        if "worker log" in text:
            return bad1
        if "staging host" in text:
            return good2
        return 'FAIL {"line_ideas": {"value": 3, "limit": 2, "line": 1}}'

    def fake_revise(candidate, result, url=constants.GEMMA_URL, model=constants.GEMMA_MODEL):
        if "worker log" in candidate:
            assert "line_ideas 4/2" in gemma.issues(result)
            return good1
        return 'FAIL {"line_ideas": {"value": 3, "limit": 2, "line": 1}}'

    def fake_lost(original, rewrite, url=constants.GEMMA_URL, model=constants.GEMMA_MODEL):
        return "None." if "worker log" in original else "- Missing staging host detail."

    monkeypatch.setattr(gemma, "draft", fake_draft)
    monkeypatch.setattr(gemma, "revise", fake_revise)
    monkeypatch.setattr(gemma, "lost", fake_lost)
    summary = gemma.distill(excerpts, edits, out, parser=parser)
    assert summary == {"processed": 3, "kept": 1, "passed": 3}
    saved = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [(r["id"], r["kept"], r["passed"], r["lost"]) for r in saved] == [
        ("x1", True, True, "None."),
        ("x2", False, True, "- Missing staging host detail."),
        ("x3", False, True, "invalid rewrite"),
    ]
    assert gemma.distill(excerpts, edits, out, parser=parser) == {"processed": 0, "kept": 0, "passed": 0}
    out2 = tmp_path / "synth2.jsonl"
    monkeypatch.setattr(gemma, "revise", lambda c, r, **k: c + " and also more clauses and extra words")
    monkeypatch.setattr(gemma, "lost", lambda o, r, **k: "None.")
    lim_summary = gemma.distill(excerpts, edits, out2, parser=parser, limits={"line_ideas": 4})
    assert lim_summary == {"processed": 3, "kept": 2, "passed": 3}
    saved2 = [json.loads(line) for line in out2.read_text(encoding="utf-8").splitlines()]
    assert saved2[0]["edited"] == bad1


def test_train_pairs_and_sft_examples(tmp_path):
    from strata import train
    edits, synth = tmp_path / "edits.jsonl", tmp_path / "synth.jsonl"
    write(edits, [
        {"id": "a", "original": "Orig A", "edited": "Human A", "skipped": False},
        {"id": "b", "original": "Orig B", "edited": "Skip B", "skipped": True},
    ])
    write(synth, [
        {"id": "a", "original": "Orig A", "edited": "Synth A", "kept": True},
        {"id": "c", "original": "Orig C", "edited": "Synth C", "kept": False},
        {"id": "d", "original": "Orig D", "edited": "Synth D", "kept": True},
    ])
    rows = train.pairs([edits, synth])
    assert rows == [("Orig A", "Human A"), ("Orig D", "Synth D")]

    class FakeTokenizer:
        def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False):
            assert add_generation_prompt and not tokenize and not enable_thinking
            return f"PROMPT:{msgs[0]['content']}"

    built = train.sft_examples(rows, FakeTokenizer())
    assert built[0]["completion"] == "Human A" and "Orig A" in built[0]["prompt"]


def test_train_rows_skip_held_out_sessions_and_passing_replies(tmp_path, parser):
    from strata import train
    sessions = [f"s{n}" for n in range(200)]
    rows = [{"session": s, "text": "Run the test, and if it fails, check the log.", "values": {"line_ideas": 1}} for s in sessions]
    rows.append({"session": "s0", "text": "Run it.", "values": {"line_ideas": 9}})
    path = tmp_path / "replies.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    fit, held = train.failing(path, parser=parser), train.failing(path, held=True, parser=parser)
    assert len(fit) + len(held) == 200 and 0 < len(held) < 60
    assert fit[0]["text"] == "Run the test, and if it fails, check the log."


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
    assert "hard_words" in rules(score("Configuration Initialization Necessitates Comprehensive Documentation.", parser=parser))
    assert "hard_words" in rules(score("NECESSITATES", parser=parser))
    sixteen = "We need a good test run on the main box right now so it necessitates care."
    assert "hard_words" in rules(score(sixteen, parser=parser))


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
