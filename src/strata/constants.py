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
}
HARD_SYLLABLES = 3
HARD_EXAMPLES = 5
CODE_LINE_WORDS = 6
CODE_INLINE_WORDS = 5
CODE_LINE_SIGNS = 2
DRAWING_LETTERS = 0.5
SHAPE_MIN_WORDS = 2
SHAPE_TIGHT_WORDS = 5

HOME = Path.home() / ".agents"
PREFS = HOME / "prose.json"
ASKED = HOME / "prose-asked.json"
QUESTION = HOME / "prose-question.json"
ANSWERS = HOME / "prose-answers.jsonl"
BAND = (0.85, 1.15)
WHOLE_BAND = 1
QUIET = 3600
SHRINK = 0.95
CLAMP = (0.5, 2)
TIMEOUT_MS = 5 * 60 * 1000
REPLIES = HOME / "strata-replies.jsonl"
PICKS = HOME / "strata-picks.jsonl"
WEIGHTS = HOME / "strata-weights.json"
EDITS = HOME / "strata-edits.jsonl"
EXCERPTS = HOME / "strata-excerpts.jsonl"
SYNTH = HOME / "strata-synth.jsonl"
GEMMA_URL = "http://127.0.0.1:11400"
GEMMA_MODEL = "gemma4-12b"
GEMMA_TIMEOUT = 120
MIN_WORDS = 20
HOLD_BAND = 0.1
TRIPLE_TRIES = 300
FIT_STEPS = 2000
FIT_RATE = 0.1
FIT_PULL = 0.01
LOSS_BELOW = 0.1
MODELS = HOME / "models"
BASE_MODEL = "Qwen3.5-2B"
REWRITER = "strata-rewriter"
REWRITER_SFT = "strata-rewriter-sft"
HELD_OUT = 10
TRAIN_MAX_WORDS = 400
MAX_NEW_TOKENS = 768
SFT_EPOCHS = 3
LORA = {"r": 16, "lora_alpha": 32, "target_modules": "all-linear", "task_type": "CAUSAL_LM"}
SFT_ARGS = {
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "max_length": 1536,
    "bf16": True,
    "gradient_checkpointing": True,
    "completion_only_loss": True,
    "logging_steps": 5,
    "save_strategy": "no",
    "report_to": "none",
}
