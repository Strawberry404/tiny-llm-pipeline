"""Stage 7: the logic behind /extract (no web framework in here, so it is easy to test).

Flow: text -> llama.cpp server (OpenAI-compatible) -> reply -> parse -> check the 3 keys.
If the reply is missing a key (the Q4_K_M model sometimes drops `city`), ask once more with
a correction message. Greedy decoding is deterministic, so repeating the SAME request would
return the SAME broken answer; the second attempt therefore changes the conversation.
"""
import os
from dataclasses import dataclass, field

import requests

from utils.eval_utils import lenient_parse

# These two strings must match what the model was trained with (src/Stage3/stage3_data.py).
# tests/test_extractor.py checks that they are identical.
SYSTEM = "You are a helpful assistant."
INSTRUCTION = ("Extract the person described in the text. "
               "Return only JSON with the keys name, role, city.\n\nText: {text}")
KEYS = ("name", "role", "city")
MAX_NEW = 100          # same as the Stage 4 evaluation


@dataclass
class Settings:
    llama_url: str = field(default_factory=lambda: os.getenv("LLAMA_URL", "http://localhost:8081"))
    model: str = field(default_factory=lambda: os.getenv("MODEL_NAME", "model-q4_k_m"))
    timeout_s: float = field(default_factory=lambda: float(os.getenv("REQUEST_TIMEOUT", "60")))
    max_attempts: int = field(default_factory=lambda: int(os.getenv("MAX_ATTEMPTS", "2")))


class UpstreamError(Exception):
    """The model server could not be reached or answered with an error (HTTP 502)."""


class UpstreamTimeout(UpstreamError):
    """The model server took too long (HTTP 504)."""


def build_messages(text):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": INSTRUCTION.format(text=text)}]


def correction_message(missing):
    return {"role": "user",
            "content": ("Your JSON is incomplete: missing " + ", ".join(missing) +
                        ". Return the complete JSON with exactly the keys name, role, city.")}


def call_model(messages, settings, session=None):
    """One chat-completion request. Returns the reply text."""
    http = session or requests
    try:
        r = http.post(f"{settings.llama_url}/v1/chat/completions",
                      json={"model": settings.model, "messages": messages,
                            "temperature": 0, "max_tokens": MAX_NEW},
                      timeout=settings.timeout_s)
    except requests.Timeout as e:
        raise UpstreamTimeout(f"model server timed out after {settings.timeout_s}s") from e
    except requests.RequestException as e:
        raise UpstreamError(f"cannot reach model server at {settings.llama_url}: {e}") from e
    if r.status_code != 200:
        raise UpstreamError(f"model server answered {r.status_code}: {r.text[:200]}")
    try:
        return r.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise UpstreamError("model server sent an unexpected response format") from e


def check_reply(reply):
    """Return (fields, missing). `fields` holds only keys with a non-empty string value."""
    obj = lenient_parse(reply)
    if obj is None:
        return {}, list(KEYS)
    fields = {k: obj[k].strip() for k in KEYS
              if isinstance(obj.get(k), str) and obj[k].strip()}
    return fields, [k for k in KEYS if k not in fields]


def extract(text, settings=None, session=None):
    """Run the extraction. Returns a dict: fields, missing, valid, attempts."""
    settings = settings or Settings()
    messages = build_messages(text)
    fields, missing, attempts = {}, list(KEYS), 0
    while attempts < settings.max_attempts:
        attempts += 1
        reply = call_model(messages, settings, session)
        fields, missing = check_reply(reply)
        if not missing:
            break
        messages = messages + [{"role": "assistant", "content": reply},
                               correction_message(missing)]
    return {"fields": fields, "missing": missing, "valid": not missing, "attempts": attempts}


def upstream_up(settings, session=None):
    """True if the model server answers at all (used by /health)."""
    http = session or requests
    try:
        r = http.get(f"{settings.llama_url}/v1/models", timeout=2)
        return r.status_code < 500
    except requests.RequestException:
        return False
