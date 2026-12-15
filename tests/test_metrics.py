import pytest

from mhrag.metrics import null_detection, score_retrieval
from mhrag.protocol import Item, Retrieval
from mhrag.tokens import count_tokens

FACTS = ["the cat sat", "the dog ran"]
DOCS = [1, 2]


def score(texts, facts=FACTS, gold=DOCS, docs=None, ks=(4, 10), budgets=(), **kwargs):
    docs = docs or [9] * len(texts)
    items = [Item(text=t, doc_id=d, score=-i) for i, (t, d) in enumerate(zip(texts, docs, strict=True))]
    return score_retrieval(Retrieval(items=items, **kwargs), facts, gold, ks=ks, budgets=budgets)


def test_evidence_recall_counts_covered_facts():
    result = score(["x", "so the cat sat down"])
    assert result["evidence_recall@4"] == 0.5
    assert result["full_recall@4"] == 0.0


def test_evidence_beyond_k_is_ignored():
    result = score(["x"] * 4 + ["the cat sat and the dog ran"])
    assert result["evidence_recall@4"] == 0.0
    assert result["hits@4"] == 0.0
    assert result["evidence_recall@10"] == 1.0
    assert result["full_recall@10"] == 1.0


def test_whitespace_is_normalised():
    assert score(["the  cat\n\nsat"])["evidence_recall@4"] == 0.5


def test_fact_split_across_two_items_is_not_covered():
    result = score(["the cat", "sat"], facts=["the cat sat"], budgets=(100,))
    assert result["evidence_recall@4"] == 0.0
    assert result["hits@4"] == 0.0
    assert result["evidence_recall@B100"] == 0.0


def test_mrr_uses_first_relevant_rank():
    result = score(["x", "y", "the dog ran", "the cat sat"])
    assert result["mrr@4"] == pytest.approx(1 / 3)


def test_mrr_is_zero_when_first_hit_is_beyond_k():
    result = score(["x"] * 5 + ["the dog ran"])
    assert result["mrr@4"] == 0.0
    assert result["mrr@10"] == pytest.approx(1 / 6)


def test_map_averages_precision_over_facts():
    result = score(["the cat sat", "x", "the dog ran"])
    assert result["map@4"] == pytest.approx((1 + 2 / 3) / 2)


def test_map_penalises_missing_fact():
    assert score(["the cat sat"])["map@4"] == 0.5


def test_map_stays_within_one_when_many_items_cover_the_same_fact():
    assert score(["the cat sat"] * 4)["map@4"] == 1.0


def test_doc_recall_uses_unique_gold_documents():
    result = score(["a", "b", "c"], docs=[1, 1, 7])
    assert result["doc_recall@4"] == 0.5


def test_item_without_document_does_not_count_for_doc_recall():
    items = [Item(text="summary", doc_id=None, score=1.0)]
    result = score_retrieval(Retrieval(items=items), FACTS, DOCS, ks=(4,), budgets=())
    assert result["doc_recall@4"] == 0.0


def test_budget_recall_grows_with_budget():
    first = "the cat sat on the mat"
    texts = [first, "filler words here", "the dog ran"]
    small = count_tokens(first)
    result = score(texts, budgets=(small, 1000))
    assert result[f"evidence_recall@B{small}"] == 0.5
    assert result["evidence_recall@B1000"] == 1.0


def test_fact_cut_off_by_the_budget_is_lost():
    text = "one two three four the cat sat"
    cut = count_tokens(text) - 1
    result = score([text], facts=["the cat sat"], budgets=(cut, cut + 1))
    assert result[f"evidence_recall@B{cut}"] == 0.0
    assert result[f"evidence_recall@B{cut + 1}"] == 1.0


def test_fact_in_the_kept_part_of_a_cut_item_still_counts():
    text = "the cat sat " + "filler " * 50
    assert score([text], facts=["the cat sat"], budgets=(10,))["evidence_recall@B10"] == 1.0


def test_abstain_on_answerable_question_zeroes_every_metric():
    result = score(["the cat sat and the dog ran"], docs=[1], budgets=(100,), abstain=True)
    assert result and set(result.values()) == {0.0}


def test_empty_result_scores_zero():
    result = score([], budgets=(100,))
    assert set(result.values()) == {0.0}


def test_null_detection():
    result = null_detection(
        is_null=[True, True, False, False, False], abstained=[True, False, True, False, False]
    )
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["f1"] == 0.5
    assert result["false_abstain_rate"] == pytest.approx(1 / 3)


def test_null_detection_without_abstains():
    result = null_detection(is_null=[True, False], abstained=[False, False])
    assert result["precision"] == result["recall"] == result["f1"] == result["false_abstain_rate"] == 0.0
