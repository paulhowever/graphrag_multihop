import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx2 as httpx
import openai
import pytest

from mhrag.config import load_env
from mhrag.llm import (
    MAX_PAUSE,
    Completion,
    LLMClient,
    LLMNotConfigured,
    OpenAITransport,
    TemporaryFailure,
)
from mhrag.tokens import count_tokens

MESSAGES = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Name a colour."}]


class Stub:
    def __init__(self, text="blue"):
        self.calls = []
        self.text = text

    def __call__(self, model, messages, **params):
        self.calls.append((model, messages, params))
        return Completion(text=self.text, prompt_tokens=50, completion_tokens=9)


def client(tmp_path, stub, model="m1"):
    return LLMClient(model=model, cache_dir=tmp_path, transport=stub)


def test_counts_tokens_with_shared_tokenizer_and_keeps_provider_usage(tmp_path):
    llm = client(tmp_path, Stub())
    reply = llm.chat(MESSAGES, stage="query")
    assert reply.text == "blue"
    assert reply.prompt_tokens == count_tokens("Be brief.") + count_tokens("Name a colour.")
    assert reply.completion_tokens == count_tokens("blue")
    assert reply.tokens == reply.prompt_tokens + reply.completion_tokens
    usage = llm.usage["query"]
    assert (usage.api_prompt_tokens, usage.api_completion_tokens) == (50, 9)


def test_repeat_call_is_served_from_disk_and_still_counted(tmp_path):
    first, second = Stub(), Stub("red")
    a = client(tmp_path, first).chat(MESSAGES, stage="query")
    llm = client(tmp_path, second)
    b = llm.chat(MESSAGES, stage="query")
    assert second.calls == []
    assert (b.text, b.tokens, b.cached) == (a.text, a.tokens, True)
    assert llm.usage["query"].calls == 1
    assert llm.usage["query"].cached_calls == 1
    assert llm.usage["query"].prompt_tokens == a.prompt_tokens
    assert llm.usage["query"].api_prompt_tokens == 0


def test_cache_depends_on_model_messages_and_params(tmp_path):
    stub = Stub()
    client(tmp_path, stub).chat(MESSAGES, stage="a")
    client(tmp_path, stub, model="m2").chat(MESSAGES, stage="a")
    client(tmp_path, stub).chat(MESSAGES, stage="a", max_tokens=5)
    client(tmp_path, stub).chat(MESSAGES[:1], stage="a")
    assert len(stub.calls) == 4


def test_stages_are_counted_separately(tmp_path):
    llm = client(tmp_path, Stub())
    llm.chat(MESSAGES, stage="index")
    llm.chat(MESSAGES, stage="query", max_tokens=1)
    llm.chat(MESSAGES, stage="query", max_tokens=2)
    assert llm.usage["index"].calls == 1
    assert llm.usage["query"].calls == 2


def test_broken_cache_entry_is_requested_again(tmp_path):
    client(tmp_path, Stub()).chat(MESSAGES, stage="a")
    for path in tmp_path.rglob("*.json"):
        path.write_text("{")
    stub = Stub("green")
    assert client(tmp_path, stub).chat(MESSAGES, stage="a").text == "green"


def test_missing_settings_fail_only_on_a_real_call(tmp_path, monkeypatch):
    for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    llm = LLMClient.from_env(cache_dir=tmp_path, start=tmp_path)
    with pytest.raises(LLMNotConfigured):
        llm.chat(MESSAGES, stage="a")


def test_key_is_not_written_to_cache_or_repr(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "secret-value")
    monkeypatch.setenv("LLM_MODEL", "m1")
    llm = LLMClient.from_env(cache_dir=tmp_path, start=tmp_path, transport=Stub())
    llm.chat(MESSAGES, stage="a")
    assert "secret-value" not in repr(llm)
    files = list(tmp_path.rglob("*.json"))
    assert files and all("secret-value" not in json.dumps(json.loads(f.read_text())) for f in files)


def test_env_file_is_found_in_parent_and_environment_wins(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        'LLM_MODEL="from-file"\nexport LLM_BASE_URL=https://api.test/v1\n\nLLM_API_KEY=k=1\n'
    )
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    for name in ("LLM_BASE_URL", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_MODEL", "from-env")
    env = load_env(nested)
    assert env["LLM_MODEL"] == "from-env"
    assert env["LLM_BASE_URL"] == "https://api.test/v1"
    assert env["LLM_API_KEY"] == "k=1"


def test_empty_environment_value_falls_back_to_file(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("LLM_MODEL=from-file\n")
    monkeypatch.setenv("LLM_MODEL", "")
    assert load_env(tmp_path)["LLM_MODEL"] == "from-file"


class Flaky:
    def __init__(self, failures):
        self.failures = list(failures)
        self.calls = 0

    def __call__(self, model, messages, **params):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return Completion(text="blue")


def test_temporary_failures_are_retried_with_growing_pauses(tmp_path):
    pauses = []
    stub = Flaky([TemporaryFailure("429")] * 4)
    llm = LLMClient("m1", tmp_path, stub, sleep=pauses.append)
    assert llm.chat(MESSAGES, stage="a").text == "blue"
    assert stub.calls == 5
    assert llm.usage["a"].calls == 1
    assert llm.usage["a"].retries == 4
    assert pauses == sorted(pauses) and pauses[0] > 1


def test_server_pause_is_respected_and_pause_is_capped(tmp_path):
    pauses = []
    stub = Flaky([TemporaryFailure("429", retry_after=17)] + [TemporaryFailure("429")] * 12)
    LLMClient("m1", tmp_path, stub, patience=3600, sleep=pauses.append).chat(MESSAGES, stage="a")
    assert pauses[0] > 16.9
    assert max(pauses) <= MAX_PAUSE * 1.5


def test_patience_is_finite_and_other_errors_are_not_retried(tmp_path):
    stub = Flaky([TemporaryFailure("429")] * 10)
    with pytest.raises(TemporaryFailure):
        LLMClient("m1", tmp_path, stub, patience=20, sleep=lambda _: None).chat(MESSAGES, stage="a")
    assert 1 < stub.calls < 10
    broken = Flaky([ValueError("bad request")])
    with pytest.raises(ValueError):
        LLMClient("m1", tmp_path, broken, sleep=lambda _: None).chat(MESSAGES, stage="a")
    assert broken.calls == 1


def test_no_more_than_two_requests_in_flight(tmp_path):
    lock, active, peak = threading.Lock(), [0], [0]

    def slow(model, messages, **params):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.01)
        with lock:
            active[0] -= 1
        return Completion(text="ok")

    llm = LLMClient("m1", tmp_path, slow)
    with ThreadPoolExecutor(8) as pool:
        replies = list(pool.map(lambda n: llm.chat(MESSAGES, stage="a", max_tokens=n), range(1, 17)))
    assert len(replies) == 16
    assert peak[0] == 2


@pytest.mark.parametrize("status", [408, 429, 500, 503])
def test_http_statuses_become_temporary_failures(tmp_path, status):
    answers = [status, 200]

    def handle(request):
        code = answers.pop(0)
        if code != 200:
            return httpx.Response(code, headers={"retry-after": "3"}, json={"error": {"message": "busy"}})
        message = {"role": "assistant", "content": "blue"}
        choice = {"index": 0, "finish_reason": "stop", "message": message}
        usage = {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
        body = {"id": "1", "object": "chat.completion", "created": 0, "model": "m1"}
        return httpx.Response(200, json={**body, "choices": [choice], "usage": usage})

    http_client = httpx.Client(transport=httpx.MockTransport(handle))
    transport = OpenAITransport("https://api.test/v1", "key", http_client=http_client)
    pauses = []
    llm = LLMClient("m1", tmp_path, transport, sleep=pauses.append)
    assert llm.chat(MESSAGES, stage="a").text == "blue"
    assert len(pauses) == 1 and pauses[0] > 2.9


def test_bad_request_is_raised_at_once(tmp_path):
    def handle(request):
        return httpx.Response(400, json={"error": {"message": "bad"}})

    http_client = httpx.Client(transport=httpx.MockTransport(handle))
    transport = OpenAITransport("https://api.test/v1", "key", http_client=http_client)
    with pytest.raises(openai.BadRequestError):
        LLMClient("m1", tmp_path, transport, sleep=lambda _: None).chat(MESSAGES, stage="a")


def test_request_time_is_kept_in_cache(tmp_path):
    def slow(model, messages, **params):
        time.sleep(0.02)
        return Completion(text="ok")

    first = LLMClient("m1", tmp_path, slow).chat(MESSAGES, stage="a")
    llm = LLMClient("m1", tmp_path, Stub())
    second = llm.chat(MESSAGES, stage="a")
    assert second.cached and second.seconds == first.seconds >= 0.02
    assert llm.usage["a"].seconds == first.seconds


def test_refusal_pauses_every_thread(tmp_path):
    pauses = []
    llm = LLMClient("m1", tmp_path, Flaky([TemporaryFailure("429", retry_after=60)]), sleep=pauses.append)
    llm.chat(MESSAGES, stage="a")
    llm.chat(MESSAGES, stage="a", max_tokens=1)
    assert len(pauses) == 2
    assert all(pause > 50 for pause in pauses)


def test_after_refusal_requests_go_one_by_one(tmp_path):
    lock, active, peak, refused = threading.Lock(), [0], [0], [False]

    def strict(model, messages, **params):
        with lock:
            if not refused[0]:
                refused[0] = True
                raise TemporaryFailure("429")
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.01)
        with lock:
            active[0] -= 1
        return Completion(text="ok")

    llm = LLMClient("m1", tmp_path, strict, sleep=lambda _: None)
    llm.chat(MESSAGES, stage="a")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda n: llm.chat(MESSAGES, stage="a", max_tokens=n), range(1, 9)))
    assert peak[0] == 1
