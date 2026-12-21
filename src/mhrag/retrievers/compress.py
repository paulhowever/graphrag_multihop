import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from mhrag.protocol import IndexCost, Item, Retrieval, Retriever
from mhrag.registry import BuildContext, register
from mhrag.retrievers.null_gate import base_from_params

SCORERS = ("bm25", "dense", "cross")
DIVERSITY_KEYS = ("source", "doc")


class SentenceScorer(Protocol):
    index_cost: IndexCost

    def score(self, query: str, indices: Sequence[int]) -> np.ndarray: ...


def sentence_texts(ctx: BuildContext, header: bool) -> list[str]:
    if not header:
        return [sentence.text for sentence in ctx.table.sentences]
    articles = {article.doc_id: article for article in ctx.articles}
    texts = []
    for sentence in ctx.table.sentences:
        article = articles[sentence.doc_id]
        texts.append(f"{article.title}\n{article.source}, {article.published_at[:10]}\n{sentence.text}")
    return texts


class LexicalScorer:
    def __init__(self, ctx: BuildContext, header: bool = False):
        import bm25s

        from mhrag.retrievers.bm25 import tokenize

        started = time.perf_counter()
        self.tokenize = tokenize
        self.index = bm25s.BM25(k1=0.9, b=0.75)
        self.index.index(tokenize(sentence_texts(ctx, header)), show_progress=False)
        self.index_cost = IndexCost(seconds=time.perf_counter() - started)

    def score(self, query: str, indices: Sequence[int]) -> np.ndarray:
        known = [token for token in self.tokenize([query])[0] if token in self.index.vocab_dict]
        if not known:
            return np.zeros(len(indices))
        return np.asarray(self.index.get_scores(known))[list(indices)]


class DenseScorer:
    def __init__(self, ctx: BuildContext, header: bool = False, model: str | None = None):
        from mhrag.retrievers.dense import MODEL, SentenceEncoder, embed_cached

        self.encoder = SentenceEncoder(model or MODEL)
        texts = sentence_texts(ctx, header)
        self.vectors, self.index_cost = embed_cached(self.encoder, texts, ctx.artifacts / "embeddings")

    def score(self, query: str, indices: Sequence[int]) -> np.ndarray:
        return self.vectors[list(indices)] @ self.encoder.encode([query], query=True)[0]


class CrossScorer:
    def __init__(self, ctx: BuildContext, header: bool = False, model: str | None = None):
        from mhrag.retrievers.rerank import RERANKER, CrossEncoderScorer

        self.model = CrossEncoderScorer(model or RERANKER)
        self.texts = sentence_texts(ctx, header)
        self.index_cost = IndexCost()

    def score(self, query: str, indices: Sequence[int]) -> np.ndarray:
        if not indices:
            return np.zeros(0)
        return np.asarray(self.model.score(query, [self.texts[index] for index in indices]))


def make_scorer(ctx: BuildContext, name: str, header: bool) -> SentenceScorer:
    if name == "bm25":
        return LexicalScorer(ctx, header)
    if name == "dense":
        return DenseScorer(ctx, header)
    if name == "cross":
        return CrossScorer(ctx, header)
    raise ValueError(f"неизвестный способ оценки {name}, доступны: {', '.join(SCORERS)}")


def minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return values
    span = values.max() - values.min()
    return (values - values.min()) / span if span > 0 else np.ones_like(values)


@dataclass
class Span:
    doc_id: int
    first: int
    last: int
    score: float


def glue(
    order: Sequence[int], scores: Sequence[float], doc_ids: Sequence[int], neighbors: int, max_span: int
) -> list[Span]:
    spans: list[Span] = []
    by_doc: dict[int, list[Span]] = defaultdict(list)
    for index, score in zip(order, scores, strict=True):
        doc_id = doc_ids[index]
        first, last = index, index
        while first > index - neighbors and first > 0 and doc_ids[first - 1] == doc_id:
            first -= 1
        while last < index + neighbors and last + 1 < len(doc_ids) and doc_ids[last + 1] == doc_id:
            last += 1
        group = [s for s in by_doc[doc_id] if s.first <= last and first <= s.last]
        low = min([first, *(s.first for s in group)])
        high = max([last, *(s.last for s in group)])
        for span in by_doc[doc_id]:
            near = span.first - 1 <= high and low <= span.last + 1
            if span not in group and near and max(high, span.last) - min(low, span.first) < max_span:
                group.append(span)
                low, high = min(low, span.first), max(high, span.last)
        if not group:
            span = Span(doc_id, first, last, float(score))
            spans.append(span)
            by_doc[doc_id].append(span)
            continue
        target = min(group, key=spans.index)
        target.first, target.last = low, high
        for extra in group:
            if extra is not target:
                spans.remove(extra)
                by_doc[doc_id].remove(extra)
    return chain(spans)


def chain(spans: Sequence[Span]) -> list[Span]:
    chained: list[Span] = []
    for span in spans:
        previous = chained[-1] if chained else None
        if previous and previous.doc_id == span.doc_id and previous.last + 1 == span.first:
            chained[-1] = Span(span.doc_id, previous.first, span.last, previous.score)
        else:
            chained.append(Span(span.doc_id, span.first, span.last, span.score))
    return chained


def diversify(spans: Sequence[Span], keys: dict[int, str], penalty: float) -> list[Span]:
    if penalty <= 0:
        return list(spans)
    left = list(spans)
    taken: dict[str, int] = defaultdict(int)
    chosen = []
    while left:
        gains = [span.score - penalty * taken[keys[span.doc_id]] for span in left]
        best = max(range(len(left)), key=lambda i: (gains[i], -i))
        span = left.pop(best)
        taken[keys[span.doc_id]] += 1
        chosen.append(span)
    return chosen


class Compressor:
    def __init__(
        self,
        ctx: BuildContext,
        base: Retriever,
        scorer: SentenceScorer,
        pool: int = 30,
        weight: float = 0.85,
        neighbors: int = 0,
        max_span: int = 1,
        diversity: float = 0.0,
        diversity_by: str = "source",
    ):
        if diversity < 0:
            raise ValueError(f"diversity={diversity} должен быть не меньше 0")
        if diversity_by not in DIVERSITY_KEYS:
            known = ", ".join(DIVERSITY_KEYS)
            raise ValueError(f"неизвестный diversity_by={diversity_by}, доступны: {known}")
        self.base = base
        self.scorer = scorer
        self.pool = pool
        self.weight = weight
        self.neighbors = neighbors
        self.max_span = max_span
        self.sentences = ctx.table.sentences
        self.doc_ids = [sentence.doc_id for sentence in self.sentences]
        self.bodies = {article.doc_id: article.body for article in ctx.articles}
        self.diversity = diversity
        self.keys = {
            article.doc_id: article.source if diversity_by == "source" else str(article.doc_id)
            for article in ctx.articles
        }
        self.by_chunk: dict[str, list[int]] = defaultdict(list)
        for index, sentence in enumerate(self.sentences):
            for chunk_id in sentence.chunk_ids:
                self.by_chunk[chunk_id].append(index)
        self.index_cost = base.index_cost + scorer.index_cost

    def candidates(self, items: Sequence[Item]) -> tuple[list[int], list[int]]:
        rank: dict[int, int] = {}
        for position, item in enumerate(items):
            for index in self.by_chunk.get(item.chunk_id or "", []):
                rank.setdefault(index, position)
        indices = sorted(rank)
        return indices, [rank[index] for index in indices]

    def rank(self, query: str, items: Sequence[Item]) -> tuple[list[int], list[float]]:
        indices, ranks = self.candidates(items)
        if not indices:
            return [], []
        lexical = minmax(self.scorer.score(query, indices))
        prior = 1 - np.asarray(ranks, dtype=float) / max(1, len(items))
        combined = self.weight * lexical + (1 - self.weight) * prior
        order = np.argsort(-combined, kind="stable")
        return [indices[i] for i in order], [float(combined[i]) for i in order]

    def compress(self, query: str, items: Sequence[Item]) -> list[Item]:
        order, scores = self.rank(query, items)
        spans = glue(order, scores, self.doc_ids, self.neighbors, self.max_span)
        if self.diversity > 0:
            spans = chain(diversify(spans, self.keys, self.diversity))
        compressed = []
        for span in spans:
            first, last = self.sentences[span.first], self.sentences[span.last]
            text = self.bodies[span.doc_id][first.start : last.end]
            compressed.append(Item(text=text, doc_id=span.doc_id, score=span.score))
        opaque = [item for item in items if not item.chunk_id]
        return compressed + opaque

    def retrieve(self, query: str, k: int) -> Retrieval:
        result = self.base.retrieve(query, self.pool)
        if result.abstain:
            return result
        items = self.compress(query, result.items)[:k]
        return Retrieval(items=items, retrieval_llm_tokens=result.retrieval_llm_tokens, abstain=False)


@register("compress")
def build(
    ctx: BuildContext,
    base: str = "bm25",
    base_params: dict | None = None,
    scorer: str = "bm25",
    header: bool = True,
    pool: int = 30,
    weight: float = 0.85,
    neighbors: int = 0,
    max_span: int = 1,
    diversity: float = 0.0,
    diversity_by: str = "source",
    **params,
) -> Compressor:
    retriever = base_from_params(ctx, base, base_params, params)
    return Compressor(
        ctx,
        retriever,
        make_scorer(ctx, scorer, header),
        pool,
        weight,
        neighbors,
        max_span,
        diversity,
        diversity_by,
    )
