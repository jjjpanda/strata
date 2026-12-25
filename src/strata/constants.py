from pathlib import Path

LIMITS = {
    "reply_words": 150,
    "hard_words": 0.06,
    "sentence_words": 29,
    "breath_words": 16,
    "line_ideas": 2,
    "idea_words": 7.0,
    "gap": 22,
    "block_words": 61,
    "block_lines": 4,
    "peak_live": 4,
    "code_spans": 8,
}
HARD_SYLLABLES = 3
HARD_MIN_WORDS = 17
IDEA_MIN_WORDS = 15
HARD_EXAMPLES = 5
CODE_LINE_WORDS = 6
CODE_INLINE_WORDS = 5
CODE_LINE_SIGNS = 2
DRAWING_LETTERS = 0.5

HOME = Path.home() / ".agents"
PREFS = HOME / "prose.json"
ASKED = HOME / "prose-asked.json"
QUESTION = HOME / "prose-question.json"
ANSWERS = HOME / "prose-answers.jsonl"
BAND = (0.85, 1.15)
WHOLE_BAND = 1
QUIET = 3600
BACKOFF = (3600, 4 * 3600, 24 * 3600, 7 * 24 * 3600)
SHRINK = 0.95
CLAMP = (0.5, 2)
TIMEOUT_MS = 5 * 60 * 1000
LOSS_BELOW = 0.1
COREF_PORT = 8766
COREF_STATE = HOME / "strata-coref.json"
