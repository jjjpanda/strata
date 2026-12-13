import json
import urllib.request

from .constants import GEMMA_MODEL, GEMMA_TIMEOUT, GEMMA_URL

DRAFT_PROMPT = (
    "Rewrite this text so a busy reader can scan it fast. "
    "Break dense paragraphs into short lines, numbered steps, or bullet lists with blank lines between blocks. "
    "Cut filler, meta-chatter, and low-value details like long commit hashes, while keeping core facts, paths, symbols, numbers, caveats, and next actions. "
    "Use plain, direct phrasing. "
    "Return only the rewritten text, with no preamble or commentary."
)

LOST_PROMPT = (
    "Compare the original text and the rewrite. "
    "List only important facts, risks, caveats, or required actions that were dropped or distorted, as short bullets. "
    "Ignore trimmed filler, minor context, or shortened wording that keeps the main point. "
    "If nothing important was lost, reply with exactly: None."
)


def chat(system: str, user: str, url: str = GEMMA_URL, model: str = GEMMA_MODEL, timeout: int = GEMMA_TIMEOUT) -> str:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def draft(text: str, url: str = GEMMA_URL, model: str = GEMMA_MODEL) -> str:
    return chat(DRAFT_PROMPT, text, url=url, model=model)


def lost(original: str, rewrite: str, url: str = GEMMA_URL, model: str = GEMMA_MODEL) -> str:
    return chat(LOST_PROMPT, f"Original:\n{original}\n\nRewrite:\n{rewrite}", url=url, model=model)
