import pytest

from mhrag import registry
from mhrag.chunking import build_chunks
from mhrag.protocol import IndexCost, Item, Retrieval
from mhrag.registry import BuildContext, build_retriever
from mhrag.retrievers.fusion import FusionRetriever, fuse_ranks, fuse_scores


class Fixed:
    def __init__(self, names, tokens=0, abstain=False, cost=None, scores=None):
        self.names = names
        self.tokens = tokens
        self.abstain = abstain
        self.index_cost = cost or IndexCost()
        self.scores = scores or [1.0 / n for n in range(1, len(names) + 1)]

    def retrieve(self, query, k):
        items = [
            Item(text=f"text {name}", doc_id=0, score=score, chunk_id=name)
            for name, score in zip(self.names, self.scores, strict=True)
        ]
        return Retrieval(items[:k], self.tokens, self.abstain)


class LastFirst:
    def score(self, query, texts):
        return [float(text[-1] == "c") for text in texts]


@pytest.fixture
def ctx(articles, tmp_path):
    return BuildContext(articles, build_chunks(articles, size=24, overlap=0), tmp_path)


def names(result):
    return [item.chunk_id for item in result.items]


def test_weighted_rrf_matches_formula():
    fused = fuse_ranks([["a", "b"], ["b", "c"]], [1.0, 0.5], k0=60)
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 0.5 / 61)
    assert fused["c"] == pytest.approx(0.5 / 62)


def test_score_fusion_normalizes_each_part():
    fused = fuse_scores([{"a": 30.0, "b": 10.0}, {"b": 0.9, "c": 0.1}], [1.0, 2.0])
    assert fused == {"a": 1.0, "b": 2.0, "c": 0.0}


def test_single_part_keeps_order(ctx):
    fusion = FusionRetriever(ctx, [Fixed(["c", "a", "b"])], [1.0])
    assert names(fusion.retrieve("q", 3)) == ["c", "a", "b"]


def test_zero_weight_part_does_not_change_order(ctx):
    fusion = FusionRetriever(ctx, [Fixed(["a", "b"]), Fixed(["c", "b", "a"])], [1.0, 0.0])
    assert names(fusion.retrieve("q", 3))[:2] == ["a", "b"]


def test_costs_and_query_tokens_are_summed(ctx):
    parts = [Fixed(["a"], 5, cost=IndexCost(1, 2, 3, 4.0)), Fixed(["b"], 7, cost=IndexCost(10, 0, 0, 1.0))]
    fusion = FusionRetriever(ctx, parts, [1.0, 1.0])
    assert fusion.retrieve("q", 2).retrieval_llm_tokens == 12
    assert fusion.index_cost == IndexCost(11, 2, 3, 5.0)


def test_abstains_only_when_every_part_abstains(ctx):
    silent = Fixed([], abstain=True)
    assert FusionRetriever(ctx, [silent, silent], [1, 1]).retrieve("q", 2).abstain
    mixed = FusionRetriever(ctx, [silent, Fixed(["a"])], [1, 1]).retrieve("q", 2)
    assert not mixed.abstain and names(mixed) == ["a"]


def test_small_k_is_a_prefix(ctx):
    parts = [Fixed(list("abcdef")), Fixed(list("fedcba"))]
    fusion = FusionRetriever(ctx, parts, [1.0, 0.7], scorer=LastFirst(), pool=4)
    full = names(fusion.retrieve("q", 6))
    assert len(full) == 6 and names(fusion.retrieve("q", 2)) == full[:2]


def test_rerank_reorders_only_the_pool(ctx):
    part = Fixed(["a", "b", "c", "d"])
    wide = FusionRetriever(ctx, [part], [1], scorer=LastFirst(), pool=3)
    narrow = FusionRetriever(ctx, [part], [1], scorer=LastFirst(), pool=2)
    assert names(wide.retrieve("q", 4))[0] == "c"
    assert names(narrow.retrieve("q", 4)) == list("abcd")


def test_rerank_weight_blends_with_base_order(ctx):
    part = Fixed(["a", "b", "c"])
    soft = FusionRetriever(ctx, [part], [1], scorer=LastFirst(), pool=3, rerank_weight=0.1)
    assert names(soft.retrieve("q", 3))[0] == "a"


def test_factory_passes_parameters_to_parts(ctx, monkeypatch):
    seen = {}

    def factory(ctx, **params):
        seen.update(params)
        return Fixed(["a"])

    monkeypatch.setitem(registry._factories, "graph-later", factory)
    params = {"parts": "graph-later,bm25", "weights": "1,0.25", "graph-later.depth": 2, "bm25.header": True}
    fusion = build_retriever("fusion", ctx, params)
    assert seen == {"depth": 2} and fusion.weights == [1.0, 0.25]


@pytest.mark.parametrize("extra", [{"dense.header": True}, {"weights": "1,2"}])
def test_factory_rejects_inconsistent_parameters(ctx, extra):
    with pytest.raises((TypeError, ValueError)):
        build_retriever("fusion", ctx, {"parts": "bm25", **extra})
