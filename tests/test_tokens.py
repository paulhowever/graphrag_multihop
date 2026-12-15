from mhrag.protocol import Item, Retrieval
from mhrag.tokens import SEPARATOR, build_context, count_tokens, truncate, usage_at

ITEMS = [Item(text=t, doc_id=0, score=0.0) for t in ("first item here", "second item", "third one")]


def test_count_tokens_is_cl100k():
    assert count_tokens("hello world") == 2
    assert count_tokens("") == 0


def test_special_token_text_is_counted_as_plain_text():
    assert count_tokens("<|endoftext|>") > 1


def test_context_is_the_joined_text():
    assert build_context(ITEMS[:2]) == "first item here" + SEPARATOR + "second item"


def test_usage_at_k_counts_only_first_k_items():
    usage = usage_at(Retrieval(items=ITEMS), ks=(2, 10), budgets=())
    assert usage["context_tokens@2"] == count_tokens(build_context(ITEMS[:2]))
    assert usage["context_tokens@10"] == count_tokens(build_context(ITEMS))
    assert usage["query_tokens@2"] == usage["context_tokens@2"]


def test_retrieval_llm_tokens_are_added_to_every_point():
    usage = usage_at(Retrieval(items=ITEMS, retrieval_llm_tokens=100), ks=(2,), budgets=(3,))
    assert usage["retrieval_llm_tokens"] == 100
    assert usage["query_tokens@2"] == 100 + usage["context_tokens@2"]
    assert usage["query_tokens@B3"] == 103


def test_context_never_exceeds_budget():
    total = count_tokens(build_context(ITEMS))
    usage = usage_at(Retrieval(items=ITEMS), ks=(), budgets=(4, 1000))
    assert usage["context_tokens@B4"] == 4
    assert usage["context_tokens@B1000"] == total


def test_abstain_sends_no_context_but_keeps_llm_tokens():
    usage = usage_at(Retrieval(items=ITEMS, retrieval_llm_tokens=7, abstain=True), ks=(4,), budgets=(100,))
    assert usage["context_tokens@4"] == usage["context_tokens@B100"] == 0
    assert usage["query_tokens@4"] == usage["query_tokens@B100"] == 7


def test_truncate_returns_a_prefix_even_inside_a_multibyte_character():
    text = "слово 🦜🦜🦜 конец"
    for budget in range(count_tokens(text) + 1):
        assert text.startswith(truncate(text, budget))
    assert truncate(text, 1000) == text
