import hashlib
import json
import os
from pathlib import Path

from .constants import (
    BASE_MODEL,
    HELD_OUT,
    LIMITS,
    LORA,
    MAX_NEW_TOKENS,
    SFT_ARGS,
    SFT_EPOCHS,
    TRAIN_MAX_WORDS,
)
from .harvest import records
from .score import score
from .text import words
from .tree import Parser

ASK = (
    "Rewrite this text so a busy reader can scan it fast. "
    "Use short lines, steps, or bullets. "
    "Cut filler while keeping key facts, paths, numbers, caveats, and next actions. "
    "Return only the rewrite.\n\n{text}"
)


def held_out(session: str) -> bool:
    return int(hashlib.sha256(session.encode()).hexdigest(), 16) % 100 < HELD_OUT


def failing(path: Path, held: bool = False, parser: Parser | None = None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    candidates = [r for r in rows if held_out(r["session"]) == held and len(words(r["text"])) <= TRAIN_MAX_WORDS]
    parser = parser or (Parser() if candidates else None)
    out = []
    for r in candidates:
        vals = score(r["text"], {}, parser, {})["values"]
        if any(vals.get(rule, 0) > limit for rule, limit in LIMITS.items()):
            out.append({**r, "values": vals})
    return out


def pairs(sources: list[Path]) -> list[tuple[str, str]]:
    seen, out = set(), []
    for path in sources:
        if not path.exists():
            continue
        for row in records(path):
            src, dst = row.get("original", ""), row.get("edited", "")
            key = row.get("id") or src
            if key in seen or row.get("skipped") or not row.get("kept", True) or not src.strip() or not dst.strip():
                continue
            seen.add(key)
            out.append((src, dst))
    return out


def prompt_text(tokenizer, text: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": ASK.format(text=text)}],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )


def sft_examples(rows: list[tuple[str, str]], tokenizer) -> list[dict]:
    return [{"prompt": prompt_text(tokenizer, src), "completion": dst} for src, dst in rows]


def train(sources: list[Path], models: Path, out: Path, epochs: int = SFT_EPOCHS) -> Path:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    rows = pairs(sources)
    if not rows:
        raise ValueError("no training pairs")
    base = str(models / BASE_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype="bfloat16")
    config = SFTConfig(output_dir=str(out), num_train_epochs=epochs, **SFT_ARGS)
    trainer = SFTTrainer(
        model=model,
        args=config,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(sft_examples(rows, tokenizer)),
        peft_config=LoraConfig(**LORA),
    )
    trainer.train()
    trainer.save_model(str(out))
    return out


def rewrite(text: str, models: Path, adapter: Path | None) -> str:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = str(models / BASE_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype="bfloat16", device_map="cuda")
    model = PeftModel.from_pretrained(model, str(adapter)) if adapter else model
    ids = tokenizer(prompt_text(tokenizer, text), return_tensors="pt").to(model.device)
    out = model.generate(**ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    return tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
