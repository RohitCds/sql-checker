"""Tests for the model-calling layer. No test touches the network:
each one passes in a fake "send" function that pretends to be a provider.
"""

import json
import urllib.error

import pytest

from sqlcheck.llm import (
    ModelConfig,
    PaidCallBlocked,
    complete,
    load_models,
    read_env_file,
)

FREE = ModelConfig("free_local", "http://localhost:11434/v1", "some-model")
KEYED = ModelConfig("free_hosted", "https://example.test/v1", "m", "TEST_KEY")
PAID = ModelConfig("paid_one", "https://example.test/v1", "m", "TEST_KEY", paid=True)
MESSAGES = [{"role": "user", "content": "Say hi"}]


class FakeProvider:
    """Stands in for a provider and remembers what it was sent."""

    def __init__(self, failures=()):
        self.calls = []
        self.failures = list(failures)

    def __call__(self, url, headers, body, timeout):
        self.calls.append({"url": url, "headers": headers, "body": body})
        if self.failures:
            raise self.failures.pop(0)
        return {
            "choices": [{"message": {"content": "hi"}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 1},
        }


def http_error(code, retry_after=None):
    headers = {"Retry-After": retry_after} if retry_after else {}
    return urllib.error.HTTPError("u", code, "msg", headers, None)


def test_returns_text_and_token_counts(tmp_path):
    provider = FakeProvider()
    reply = complete(FREE, MESSAGES, cache_dir=tmp_path, send=provider)
    assert (reply.text, reply.input_tokens, reply.output_tokens) == ("hi", 7, 1)
    assert reply.from_cache is False
    assert provider.calls[0]["url"] == "http://localhost:11434/v1/chat/completions"


def test_second_identical_call_comes_from_cache(tmp_path):
    provider = FakeProvider()
    complete(FREE, MESSAGES, cache_dir=tmp_path, send=provider)
    again = complete(FREE, MESSAGES, cache_dir=tmp_path, send=provider)
    assert again.from_cache is True
    assert again.text == "hi"
    assert len(provider.calls) == 1


def test_a_different_question_is_a_new_call(tmp_path):
    provider = FakeProvider()
    complete(FREE, MESSAGES, cache_dir=tmp_path, send=provider)
    other = [{"role": "user", "content": "Say bye"}]
    complete(FREE, other, cache_dir=tmp_path, send=provider)
    assert len(provider.calls) == 2


def test_key_is_sent_but_never_saved_to_disk(tmp_path):
    provider = FakeProvider()
    env = {"TEST_KEY": "secret-value-123"}
    complete(KEYED, MESSAGES, cache_dir=tmp_path, send=provider, env=env)
    assert provider.calls[0]["headers"]["Authorization"] == "Bearer secret-value-123"
    saved = "".join(p.read_text() for p in tmp_path.rglob("*.json"))
    assert "secret-value-123" not in saved


def test_missing_key_gives_a_clear_message(tmp_path):
    with pytest.raises(RuntimeError, match="TEST_KEY"):
        complete(KEYED, MESSAGES, cache_dir=tmp_path, send=FakeProvider(), env={})


def test_paid_model_is_refused_without_permission(tmp_path):
    provider = FakeProvider()
    with pytest.raises(PaidCallBlocked):
        complete(PAID, MESSAGES, cache_dir=tmp_path, send=provider, env={"TEST_KEY": "k"})
    assert provider.calls == []


def test_paid_model_runs_with_permission_then_is_free_from_cache(tmp_path):
    provider = FakeProvider()
    env = {"TEST_KEY": "k"}
    complete(PAID, MESSAGES, cache_dir=tmp_path, send=provider, env=env, allow_paid=True)
    cached = complete(PAID, MESSAGES, cache_dir=tmp_path, send=provider, env=env)
    assert cached.from_cache is True
    assert len(provider.calls) == 1


def test_waits_and_retries_when_the_provider_is_busy(tmp_path):
    provider = FakeProvider(failures=[http_error(429, "3"), http_error(503)])
    waits = []
    reply = complete(
        FREE, MESSAGES, cache_dir=tmp_path, send=provider, sleep=waits.append
    )
    assert reply.text == "hi"
    assert len(provider.calls) == 3
    assert waits == [3.0, 4.0]


def test_gives_up_after_the_last_attempt(tmp_path):
    provider = FakeProvider(failures=[http_error(429)] * 3)
    with pytest.raises(urllib.error.HTTPError):
        complete(
            FREE, MESSAGES, cache_dir=tmp_path, send=provider,
            max_attempts=3, sleep=lambda s: None,
        )


def test_a_rejected_request_is_not_retried(tmp_path):
    provider = FakeProvider(failures=[http_error(400)])
    with pytest.raises(urllib.error.HTTPError):
        complete(FREE, MESSAGES, cache_dir=tmp_path, send=provider, sleep=lambda s: None)
    assert len(provider.calls) == 1


def test_failed_calls_are_not_cached(tmp_path):
    provider = FakeProvider(failures=[http_error(400)])
    with pytest.raises(urllib.error.HTTPError):
        complete(FREE, MESSAGES, cache_dir=tmp_path, send=provider)
    assert list(tmp_path.rglob("*.json")) == []


def test_models_file_is_read(tmp_path):
    path = tmp_path / "models.toml"
    path.write_text(
        '[writer_a]\nbase_url = "http://localhost:11434/v1"\nmodel = "x"\n\n'
        '[big]\nbase_url = "https://example.test/v1"\nmodel = "y"\n'
        'api_key_env = "BIG_KEY"\npaid = true\n'
    )
    models = load_models(path)
    assert models["writer_a"].paid is False
    assert models["big"] == ModelConfig("big", "https://example.test/v1", "y", "BIG_KEY", True)


def test_env_file_is_parsed(tmp_path):
    path = tmp_path / ".env"
    path.write_text('# comment\nA=1\nB = "two"\n\nnot a pair\n')
    assert read_env_file(path) == {"A": "1", "B": "two"}
    assert read_env_file(tmp_path / "missing") == {}
