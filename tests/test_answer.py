import pytest

from mhrag.answer import ABSTAIN_ANSWER, STAGE, answer, build_prompt, is_correct
from mhrag.llm import Completion, LLMClient
from mhrag.protocol import Item, Retrieval
from mhrag.tokens import count_tokens


class RateLimited(Exception):
    status_code = 429


class Transport:
    def __init__(self, text="Alpha Corp", failures=0):
        self.calls = []
        self.text = text
        self.failures = failures

    def __call__(self, model, messages, **params):
        self.calls.append((messages, params))
        if self.failures:
            self.failures -= 1
            raise RateLimited()
        return Completion(text=self.text, prompt_tokens=50, completion_tokens=3, finish_reason="stop")


@pytest.fixture
def retrieval():
    return Retrieval([Item("Alpha Corp bought Beta Labs in May.", 0, 1.0), Item("Other text.", 1, 0.5)])


def client(tmp_path, transport):
    return LLMClient("stub", tmp_path, transport)


def test_answer_counts_tokens(tmp_path, retrieval):
    transport = Transport()
    llm = client(tmp_path, transport)
    reply = answer(llm, "Who bought Beta Labs?", retrieval)
    prompt = transport.calls[0][0][0]["content"]
    assert reply.text == "Alpha Corp"
    assert reply.answer_prompt_tokens == count_tokens(prompt)
    assert reply.answer_completion_tokens == count_tokens("Alpha Corp")
    assert "Alpha Corp bought Beta Labs in May." in prompt and "Who bought Beta Labs?" in prompt
    assert llm.usage[STAGE].calls == 1


def test_abstain_costs_nothing(tmp_path):
    transport = Transport()
    reply = answer(client(tmp_path, transport), "q", Retrieval([], abstain=True))
    assert reply.text == ABSTAIN_ANSWER and reply.abstained
    assert reply.answer_prompt_tokens == 0 and reply.answer_completion_tokens == 0
    assert transport.calls == []


def test_rate_limit_is_retried(tmp_path, retrieval):
    transport = Transport(failures=2)
    waits = []
    reply = answer(client(tmp_path, transport), "Who?", retrieval, sleep=waits.append)
    assert reply.text == "Alpha Corp" and len(transport.calls) == 3 and len(waits) == 2


def test_other_errors_are_raised(tmp_path, retrieval):
    def broken(model, messages, **params):
        raise ValueError("boom")

    with pytest.raises(ValueError):
        answer(client(tmp_path, broken), "Who?", retrieval, sleep=lambda _: None)


def test_budget_cuts_context():
    items = [Item("word " * 300, 0, 1.0), Item("tail sentence", 1, 0.5)]
    prompt = build_prompt("Who?", items, budget=50)
    assert "tail sentence" not in prompt
    assert count_tokens(prompt) < 120


def test_answer_matching():
    assert is_correct("Yes, both articles agree.", "Yes")
    assert not is_correct("No", "Yes")
    assert is_correct("It was Sam Altman.", "Sam Altman")
    assert is_correct("Insufficient information.", ABSTAIN_ANSWER)
    assert not is_correct("Sam", "Sam Altman")
