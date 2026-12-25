# strata

Scores how hard an LLM reply is to read, from its Markdown layout and the grammar tree of each sentence.

![grammar tree of an example sentence](docs/example.svg)

- Too many words in the reply, a sentence, a paragraph or a line run
- Too many ideas (clauses) on one line
- Too many words between pauses when read aloud; commas, new lines and bullets are pauses
- Too many topics open at once across sentences
- Rare long words, and linked words placed far apart
- Prose hidden in tables, data lines, code blocks or drawings still counts

## Quick start

```sh
uv sync
uv venv .venv-coref --python 3.11
uv pip install --python .venv-coref fastcoref "transformers<5"
uv run strata coref --idle 1
```

The last step downloads the `fastcoref` model (about 340 MB). Run it once before your first check.

```sh
echo "The build failed because the cache was cleared, so we need to rerun it." | uv run strata check -
```

```
FAIL {"line_ideas": {"value": 3, "limit": 2, "line": 1}}
```

`check --detail` adds diagrams, `limits` and `defaults`:

```
line 1: line_ideas 3/2. Put one idea on each line. Break before 'because the cache was'. Use a new line, a bullet or an arrow.
└ The build failed  (main)
  └ because the cache was cleared  (advcl)
  └ so we need to rerun it  (parataxis)
```

Default limits:

```json
{
  "reply_words": 150, "hard_words": 0.06, "sentence_words": 29,
  "breath_words": 16, "line_ideas": 2, "idea_words": 7.0,
  "gap": 22, "block_words": 61, "block_lines": 4, "peak_live": 4,
  "code_spans": 8
}
```

## Commands

- `score` — full JSON output. `clauses` gives each clause's line, role, words, parent and topics; on failure, `outline` lists them as text.
- `loss` — prints the loss score.

Run `strata --help` for all flags. `check` exits 3 when the reply fails. Every command exits 1 on an error.

Strata reads plain Markdown. Agent hooks send JSON, so pull the reply out first, as [agent-guard](https://github.com/jjjpanda/agent-guard) does.

## Web app

`uv run strata serve` opens `http://127.0.0.1:8765` (`--port`, `--prefs`). Paste Markdown to inspect scores, active topics, and sentence diagrams.

## Feedback popup

Pass `--ask` to `check`, `score`, or `loss`. Borderline replies pop up at most once an hour to tune `~/.agents/prose.json` (or `--prefs`).

Each rule backs off on its own. After each answer it waits 1h, 4h, 24h, then 7d, and the fifth answer settles it. Answers are kept in `~/.agents/prose-answers.jsonl`; a skipped popup is not an answer.

`strata reset` lets every rule be asked again. `strata reset line_ideas` resets one. Learned limits stay.

![reply check popup](docs/popup.png)

## Coreference

`peak_live` uses `fastcoref` to link pronouns to nouns. If it is missing or not ready within 15 seconds, strata reports an error and gives no score.
Pass `--no-coref` to score from grammar trees alone.

- Auto-starts on `127.0.0.1:8766` when scoring text, exits when idle, and writes `~/.agents/strata-coref.json` (`.starting` lock).
- The model comes from this repo's releases and is saved in `~/.agents/`.
- Manual run: `strata coref [--port N] [--idle S]`. If another start is under way, it waits for it.
- Env vars: `STRATA_COREF_URL` (`off` disables), `STRATA_COREF_PYTHON`, `STRATA_COREF_IDLE`.

## License

MIT, except:
- `f-coref` release file: [biu-nlp/f-coref](https://huggingface.co/biu-nlp/f-coref), MIT
- `src/strata/common.txt`: built from [FrequencyWords](https://github.com/hermitdave/FrequencyWords) and the [TFF Stack Overflow word counts](https://www.tensorflow.org/federated/api_docs/python/tff/simulation/datasets/stackoverflow/load_word_counts), CC BY-SA
