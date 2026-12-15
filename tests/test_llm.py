import json

import pytest

from mhrag.config import load_env
from mhrag.llm import Completion, LLMClient, LLMNotConfigured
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
