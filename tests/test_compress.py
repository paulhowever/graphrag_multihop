import numpy as np
import pytest

from mhrag.answer import pack
from mhrag.chunking import build_chunks
from mhrag.protocol import IndexCost, Item, Retrieval
from mhrag.registry import BuildContext, build_retriever
from mhrag.retrievers.compress import Compressor, Span, chain, diversify, glue
from mhrag.tokens import build_context, count_tokens


@pytest.fixture
def ctx(articles, tmp_path):
    return BuildContext(articles, build_chunks(articles), tmp_path)


def spans(found):
    return [(s.doc_id, s.first, s.last) for s in found]


def test_single_sentences_stay_apart():
    doc_ids = [0, 0, 0, 1, 1]
    found = glue([0, 3, 2], [0.9, 0.8, 0.7], doc_ids, neighbors=0, max_span=1)
    assert spans(found) == [(0, 0, 0), (1, 3, 3), (0, 2, 2)]


def test_adjacent_sentences_glue_up_to_max_span():
    doc_ids = [0, 0, 0, 0]
    found = glue([1, 2, 0, 3], [0.9, 0.8, 0.7, 0.6], doc_ids, neighbors=0, max_span=2)
    assert spans(found) == [(0, 1, 2), (0, 0, 0), (0, 3, 3)]


def test_neighbors_stop_at_article_border():
    doc_ids = [0, 0, 1, 1]
    found = glue([1], [1.0], doc_ids, neighbors=1, max_span=1)
    assert spans(found) == [(0, 0, 1)]


def test_overlapping_windows_merge():
    doc_ids = [0] * 6
    found = glue([1, 3], [1.0, 0.5], doc_ids, neighbors=1, max_span=1)
    assert spans(found) == [(0, 0, 4)]


def test_chain_glues_consecutive_items_of_one_article():
    found = chain([Span(0, 1, 1, 0.9), Span(0, 2, 2, 0.8), Span(1, 0, 0, 0.7), Span(0, 3, 3, 0.6)])
    assert spans(found) == [(0, 1, 2), (1, 0, 0), (0, 3, 3)]


def test_diversify_without_penalty_keeps_order():
    found = [Span(0, 0, 0, 0.9), Span(0, 1, 1, 0.8), Span(1, 0, 0, 0.6)]
    assert diversify(found, {0: "A", 1: "B"}, 0.0) == found


def test_diversify_lets_second_source_in():
    found = [Span(0, 0, 0, 0.9), Span(0, 2, 2, 0.8), Span(0, 4, 4, 0.7), Span(1, 0, 0, 0.6)]
    result = diversify(found, {0: "A", 1: "B"}, 0.25)
    assert spans(result) == [(0, 0, 0), (1, 0, 0), (0, 2, 2), (0, 4, 4)]


def test_diversify_breaks_ties_by_earlier_position():
    found = [Span(0, 0, 0, 0.9), Span(0, 1, 1, 0.75), Span(1, 0, 0, 0.5)]
    assert spans(diversify(found, {0: "A", 1: "B"}, 0.25)) == [(0, 0, 0), (0, 1, 1), (1, 0, 0)]


def test_diversify_groups_by_key_not_by_article():
    found = [Span(0, 0, 0, 0.9), Span(2, 0, 0, 0.8), Span(1, 0, 0, 0.6)]
    same_source = diversify(found, {0: "A", 1: "B", 2: "A"}, 0.25)
    own_source = diversify(found, {0: "A", 1: "B", 2: "C"}, 0.25)
    assert spans(same_source) == [(0, 0, 0), (1, 0, 0), (2, 0, 0)]
    assert spans(own_source) == [(0, 0, 0), (2, 0, 0), (1, 0, 0)]


class OracleScorer:
    index_cost = IndexCost()

    def __init__(self, ctx, needle):
        self.texts = [s.text for s in ctx.table.sentences]
        self.needle = needle

    def score(self, query, indices):
        return np.array([float(self.needle in self.texts[i]) for i in indices])


class ChunkBase:
    index_cost = IndexCost()

    def __init__(self, ctx):
        self.chunks = ctx.table.chunks

    def retrieve(self, query, k):
        return Retrieval([Item(c.text, c.doc_id, 1.0, c.chunk_id) for c in self.chunks[:k]])


def test_compressor_returns_exact_sentences_in_score_order(ctx, articles):
    compressor = Compressor(ctx, ChunkBase(ctx), OracleScorer(ctx, "Shares"), pool=3, weight=1.0, max_span=1)
    items = compressor.retrieve("shares", 10).items
    assert items[0].text == "Shares fell sharply on Tuesday."
    assert items[0].doc_id == 1
    for item in items:
        assert item.text in articles[item.doc_id].body
    assert all(any(s.text in item.text for item in items) for s in ctx.table.sentences)


def test_compressor_passes_abstain(ctx):
    class Abstaining:
        index_cost = IndexCost()

        def retrieve(self, query, k):
            return Retrieval([], 7, abstain=True)

    result = Compressor(ctx, Abstaining(), OracleScorer(ctx, "x")).retrieve("q", 5)
    assert result.abstain and result.retrieval_llm_tokens == 7


def test_compress_factory_prefix_property(ctx):
    retriever = build_retriever("compress", ctx, {"base": "bm25", "pool": 3})
    long = retriever.retrieve("Who bought Beta Labs?", 10).items
    short = retriever.retrieve("Who bought Beta Labs?", 2).items
    assert list(short) == list(long[:2])
    assert long[0].text.startswith("Alpha Corp bought Beta Labs")


def test_compress_diversity_spreads_sources_and_keeps_prefix(ctx, articles):
    plain = build_retriever("compress", ctx, {"base": "bm25", "pool": 6})
    varied = build_retriever("compress", ctx, {"base": "bm25", "pool": 6, "diversity": 2.0})
    query = "Who bought Beta Labs?"
    before, after = plain.retrieve(query, 50).items, varied.retrieve(query, 50).items
    sources = {a.doc_id: a.source for a in articles}

    def covered(items):
        return {s.text for s in ctx.table.sentences if any(s.text in i.text for i in items)}

    assert covered(before) == covered(after)
    count = len({sources[i.doc_id] for i in before})
    assert len({sources[i.doc_id] for i in after[:count]}) == count
    assert list(varied.retrieve(query, 3).items) == list(after[:3])


def test_compress_rejects_negative_diversity(ctx):
    with pytest.raises(ValueError, match="diversity"):
        build_retriever("compress", ctx, {"base": "bm25", "diversity": -0.1})


def test_compress_diversity_by_rejects_unknown_key(ctx):
    with pytest.raises(ValueError, match="diversity_by"):
        build_retriever("compress", ctx, {"base": "bm25", "diversity": 0.1, "diversity_by": "author"})


def test_pack_respects_budget():
    items = [Item("one two three four five " * 4, 0, 1.0), Item("six seven eight nine " * 5, 1, 0.5)]
    for budget in (5, 20, 25, 30, 1000):
        packed = pack(items, budget)
        assert count_tokens(build_context(packed)) <= budget
        assert packed[0].text == items[0].text[: len(packed[0].text)]
    assert pack(items, None) == items
    assert pack(items, 1000) == items
