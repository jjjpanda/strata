# strata

Scores how hard an LLM reply is to read, from its Markdown layout and the grammar tree of each sentence.

![grammar tree of an example sentence](docs/example.svg)

- Too many words in the reply, a sentence, a paragraph or a line run
- Too many ideas (clauses) on one line
- Too many words between pauses when read aloud; commas, new lines and bullets are pauses
- Rare long words, and linked words placed far apart
- Prose hidden in tables, data lines, code blocks or drawings still counts

## Use

```
uv sync
echo "The build failed because the cache was cleared, so we need to rerun it." | uv run strata check -
FAIL {"line_ideas": {"value": 3, "limit": 2, "line": 1}}
```

`check --detail` adds sentence diagrams, fixes and limits:

```
FAIL {"line_ideas": {"value": 3, "limit": 2, "line": 1}}

line 1: line_ideas 3/2. Put one idea on each line. Break before 'because the cache was'. Use a new line, a bullet or an arrow.
└ The build failed  (main)
  └ because the cache was cleared  (advcl)
  └ so we need to rerun it  (conj)

limits {"reply_words": 150, "hard_words": 0.06, "sentence_words": 29, "breath_words": 16, "line_ideas": 2, "idea_words": 7.0, "gap": 22, "block_words": 61, "block_lines": 4, "peak_live": 4}
defaults {"reply_words": 150, "hard_words": 0.06, "sentence_words": 29, "breath_words": 16, "line_ideas": 2, "idea_words": 7.0, "gap": 22, "block_words": 61, "block_lines": 4, "peak_live": 4}
```

- `score` prints the full JSON, with a `fixed` reshape when it fails.
- `fix` puts each clause on its own nested bullet, so lines pass. `--write` edits the file.
- `serve` opens a local page: paste text, see problems, the reshape and a Reed-Kellogg diagram of each sentence.
- `harvest` scores final replies from local Claude Code, Codex and Antigravity transcripts into `~/.agents/strata-replies.jsonl`. `--limit N` scores N more.
- `weights` fits rule weights from saved picks into `~/.agents/strata-weights.json`. `loss` uses them.
- `rescore` recomputes saved reply and pick values (`--replies`, `--picks`).
- `coref` runs the optional local `fastcoref` daemon (`--port`, `--idle`). When `.venv-coref` or `fastcoref` is present, scoring non-empty text auto-starts it on `127.0.0.1:8766` (writing `~/.agents/strata-coref.json` and `.starting`); configured via `STRATA_COREF_URL`, `STRATA_COREF_PYTHON`, and `STRATA_COREF_IDLE`.
- `--ask` asks you, at most once an hour, if a reply near a limit was good. Your answer tunes the limits in `~/.agents/prose.json`, or in the file given by `--prefs`.

![reply check popup](docs/popup.png)

Run with `--help` for options.

## License

MIT, except:
- `src/strata/models/`: [UDPipe UD 2.5 English EWT model](http://hdl.handle.net/11234/1-3131) by ÚFAL, CC BY-NC-SA 4.0
- `src/strata/common.txt`: built from [FrequencyWords](https://github.com/hermitdave/FrequencyWords) and the [TFF Stack Overflow word counts](https://www.tensorflow.org/federated/api_docs/python/tff/simulation/datasets/stackoverflow/load_word_counts), CC BY-SA
