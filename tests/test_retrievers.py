import numpy as np
import pytest

from mhrag.chunking import build_chunks
from mhrag.registry import BuildContext, build_retriever
from mhrag.retrievers.dense import DenseRetriever
from mhrag.retrievers.hybrid import HybridRetriever, rrf
from mhrag.retrievers.rerank import RerankRetriever


@pytest.fixture
def ctx(articles, tmp_path):
    return BuildContext(
        articles=articles, table=build_chunks(articles, size=24, overlap=0), artifacts=tmp_path
    )


class ToyEncoder:
    words = ["bank", "labs", "route"]
    name = "toy"
    calls = 0

    def encode(self, texts, query=False):
        self.calls += 1
        rows = np.array([[float(w in t.lower()) + 1e-3 for w in self.words] for t in texts], dtype=np.float32)
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


class ToyScorer:
    name = "toy"

    def score(self, query, texts):
        return np.array([float("Tuesday" in t) for t in texts])


def test_bm25_ranks_matching_chunk_first(ctx):
    result = build_retriever("bm25", ctx, {}).retrieve("Gamma Bank merger rumours", k=3)
    assert result.items[0].doc_id == 1
    assert result.retrieval_llm_tokens == 0 and not result.abstain


def test_bm25_returns_only_matching_chunks(ctx):
    assert build_retriever("bm25", ctx, {}).retrieve("zzzz qqqq", k=3).items == []


def test_dense_ranks_by_cosine_and_caches_embeddings(ctx):
    encoder = ToyEncoder()
    retriever = DenseRetriever(ctx, encoder)
    assert retriever.retrieve("bank", k=1).items[0].doc_id == 1
    assert retriever.index_cost.embedding_tokens > 0
    calls = encoder.calls
    again = DenseRetriever(ctx, encoder)
    assert encoder.calls == calls
    assert again.index_cost == retriever.index_cost


def test_rrf_sums_reciprocal_ranks():
    fused = rrf([[3, 1], [1, 2]], k0=60)
    assert [i for i, _ in fused] == [1, 3, 2]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_results_for_small_k_are_a_prefix_of_large_k(ctx):
    bm25 = build_retriever("bm25", ctx, {})
    hybrid = HybridRetriever(ctx, [bm25, DenseRetriever(ctx, ToyEncoder())])
    rerank = RerankRetriever(ctx, hybrid, ToyScorer(), pool=2)
    for retriever in (bm25, hybrid, rerank):
        full = retriever.retrieve("bank labs merger", k=5).items
        assert retriever.retrieve("bank labs merger", k=2).items == full[:2]


def test_rerank_moves_best_scored_chunk_up(ctx):
    hybrid = HybridRetriever(ctx, [build_retriever("bm25", ctx, {}), DenseRetriever(ctx, ToyEncoder())])
    rerank = RerankRetriever(ctx, hybrid, ToyScorer(), pool=6)
    items = rerank.retrieve("bank shares", k=5).items
    assert "Tuesday" in items[0].text
    assert [i.score for i in items] == sorted((i.score for i in items), reverse=True)
