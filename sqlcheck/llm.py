"""One way to call any language model, free or paid, with a disk cache.

Vocabulary used in this file
- "provider": whoever runs the model. It can be an app on this Mac
  (Ollama) or a company's server (Groq, OpenAI, ...).
- "endpoint": the web address a request is sent to.
- "cache": saved replies. Asking the same question of the same model
  twice reads the saved reply instead of calling the model again, so
  nothing is ever paid for (or waited for) twice.

Almost every provider accepts the same request format, known as
"OpenAI-compatible chat completions". That is why one function is enough,
and why changing model is a change to models.toml, not to the code.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = PROJECT_ROOT / "cache"
DEFAULT_MODELS_FILE = PROJECT_ROOT / "models.toml"
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"


@dataclass(frozen=True)
class ModelConfig:
    """Everything needed to reach one model.

    name:        our own short label, e.g. "writer_a"
    base_url:    the provider's endpoint, ending in /v1
    model:       the provider's name for the model
    api_key_env: name of the .env entry holding the key; empty when the
                 provider needs no key (a model running on this Mac)
    paid:        True if calls to this model cost money
    """

    name: str
    base_url: str
    model: str
    api_key_env: str = ""
    paid: bool = False


@dataclass(frozen=True)
class Reply:
    """A model's answer plus the numbers needed to work out cost.

    Tokens are the word pieces models count text in; providers charge
    per token, separately for input (what we sent) and output (the reply).
    """

    text: str
    input_tokens: int
    output_tokens: int
    from_cache: bool
    # Only when asked for with top_logprobs: for each token of the reply,
    # {"token", "logprob", "top_logprobs": [{"token", "logprob"}, ...]}.
    # A logprob is the natural log of the probability the model gave it.
    token_logprobs: list | None = None


class PaidCallBlocked(RuntimeError):
    """Raised when a paid model would be called without permission."""


def load_models(path: Path = DEFAULT_MODELS_FILE) -> dict[str, ModelConfig]:
    """Read models.toml into a dictionary of name -> ModelConfig."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    return {name: ModelConfig(name=name, **fields) for name, fields in raw.items()}


def read_env_file(path: Path = DEFAULT_ENV_FILE) -> dict[str, str]:
    """Read KEY=value lines from the .env file. Values are never printed."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip("'\"")
    return values


def _cache_key(config: ModelConfig, body: dict) -> str:
    """A fingerprint of the request. Same request -> same fingerprint.

    The API key is deliberately not part of it and is never written to disk.
    """
    identity = {"base_url": config.base_url, "body": body}
    text = json.dumps(identity, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _send_http(url: str, headers: dict, body: dict, timeout: float) -> dict:
    """Send one request over the network and return the parsed reply."""
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def complete(
    config: ModelConfig,
    messages: list[dict],
    *,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    top_logprobs: int = 0,
    allow_paid: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    env: dict[str, str] | None = None,
    send=_send_http,
    max_attempts: int = 5,
    timeout: float = 300.0,
    sleep=time.sleep,
) -> Reply:
    """Ask a model to continue a conversation and return its reply.

    messages is a list like [{"role": "user", "content": "..."}].
    temperature 0 asks the model to be as repeatable as it can.
    top_logprobs > 0 also asks for the probabilities of that many likely
    tokens at each step of the reply (not every provider supports this).

    A paid model is refused unless allow_paid=True is passed. That is the
    project's guard against spending money by accident; a cached reply is
    always free and is returned either way.
    """
    body = {
        "model": config.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_logprobs:  # added only when used, so older cached replies still match
        body["logprobs"] = True
        body["top_logprobs"] = top_logprobs
    cache_file = Path(cache_dir) / config.name / f"{_cache_key(config, body)}.json"

    if cache_file.is_file():
        saved = json.loads(cache_file.read_text())
        return _reply_from(saved["response"], from_cache=True)

    if config.paid and not allow_paid:
        raise PaidCallBlocked(
            f"'{config.name}' is a paid model and this call is not cached. "
            "Pass allow_paid=True only after the owner has agreed to the cost."
        )

    headers = {}
    if config.api_key_env:
        env = env if env is not None else {**read_env_file(), **os.environ}
        key = env.get(config.api_key_env, "")
        if not key:
            raise RuntimeError(
                f"No key found. Add {config.api_key_env}=... to the .env file."
            )
        headers["Authorization"] = f"Bearer {key}"

    url = config.base_url.rstrip("/") + "/chat/completions"
    response = _send_with_retries(
        send, url, headers, body, timeout, max_attempts, sleep
    )

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps({"request": body, "response": response}, ensure_ascii=False)
    )
    return _reply_from(response, from_cache=False)


def _send_with_retries(send, url, headers, body, timeout, max_attempts, sleep):
    """Try again, waiting longer each time, when the provider is busy.

    Free providers limit how many requests they accept per minute and
    answer "429 Too Many Requests" when the limit is hit.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return send(url, headers, body, timeout)
        except urllib.error.HTTPError as exc:
            busy = exc.code == 429 or exc.code >= 500
            if not busy or attempt == max_attempts:
                raise
            wait = exc.headers.get("Retry-After") if exc.headers else None
            sleep(float(wait) if wait and wait.isdigit() else 2.0**attempt)
        except urllib.error.URLError:
            if attempt == max_attempts:
                raise
            sleep(2.0**attempt)


def _reply_from(response: dict, from_cache: bool) -> Reply:
    usage = response.get("usage") or {}
    choice = response["choices"][0]
    logprobs = (choice.get("logprobs") or {}).get("content")
    return Reply(
        text=choice["message"]["content"] or "",
        input_tokens=int(usage.get("prompt_tokens", 0)),
        output_tokens=int(usage.get("completion_tokens", 0)),
        from_cache=from_cache,
        token_logprobs=[
            {"token": t["token"], "logprob": t["logprob"],
             "top_logprobs": [{"token": a["token"], "logprob": a["logprob"]} for a in t.get("top_logprobs") or []]}
            for t in logprobs
        ] if logprobs else None,
    )
