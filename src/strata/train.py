import hashlib
import json
from pathlib import Path

from .constants import (
    BASE_MODEL,
    EMBEDDER,
    HELD_OUT,
    LIMITS,
    LORA,
    MEANING_FLOOR,
    MEANING_PENALTY,
    TRAIN_ARGS,
    TRAIN_MAX_WORDS,
)
from .score import score
from .text import words
from .tree import Parser
from .weights import load as load_weights

ASK = ("Rewrite this reply so a busy person can read it fast. Keep every fact, step, name and number. "
       "Use short lines and plain words. Return only the rewrite.\n\n{text}")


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


def chunks(text: str) -> list[str]:
    return [part.strip() for part in text.split("\n\n") if part.strip()] or [text]


def kept(embed, original: str, rewrite: str) -> float:
    before, after = embed(chunks(original)), embed(chunks(rewrite or " "))
    return float((before @ after.T).max(axis=1).mean())


def reward(rewrite: str, meaning: float, parser: Parser, weights: dict) -> float:
    return -score(rewrite, parser=parser, weights=weights)["loss"] - MEANING_PENALTY * max(0.0, MEANING_FLOOR - meaning)


def rewards(embed, parser: Parser, weights: dict):
    def judge(completions, original, **_) -> list[float]:
        texts = [c[-1]["content"] if isinstance(c, list) else c for c in completions]
        return [reward(t, kept(embed, o, t), parser, weights) for t, o in zip(texts, original)]
    return judge


def examples(rows: list[dict]) -> list[dict]:
    return [{"prompt": [{"role": "user", "content": ASK.format(text=r["text"])}], "original": r["text"]} for r in rows]


def train(replies: Path, models: Path, out: Path, steps: int) -> Path:
    from datasets import Dataset
    from peft import LoraConfig
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    embedder = SentenceTransformer(str(models / EMBEDDER), device="cpu")

    def embed(texts: list[str]):
        return embedder.encode(texts, normalize_embeddings=True)

    config = GRPOConfig(output_dir=str(out), max_steps=steps, **TRAIN_ARGS)
    base = str(models / BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(base, dtype="bfloat16")
    parser = Parser()
    trainer = GRPOTrainer(model=model, args=config, processing_class=AutoTokenizer.from_pretrained(base),
                          reward_funcs=rewards(embed, parser, load_weights()),
                          train_dataset=Dataset.from_list(examples(failing(replies, parser=parser))),
                          peft_config=LoraConfig(**LORA))
    trainer.train()
    trainer.save_model(str(out))
    return out


def rewrite(text: str, models: Path, adapter: Path | None) -> str:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = str(models / BASE_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype="bfloat16", device_map="cuda")
    model = PeftModel.from_pretrained(model, str(adapter)) if adapter else model
    prompt = tokenizer.apply_chat_template(examples([{"text": text}])[0]["prompt"], add_generation_prompt=True,
                                           tokenize=False, **TRAIN_ARGS["chat_template_kwargs"])
    ids = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**ids, max_new_tokens=TRAIN_ARGS["max_completion_length"], do_sample=False)
    return tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
