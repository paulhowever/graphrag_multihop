from typing import Protocol

import numpy as np

from mhrag.registry import BuildContext, register
from mhrag.retrievers.base import ChunkRetriever, Ranking, descending, index_texts
from mhrag.retrievers.hybrid import build as build_hybrid

RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Scorer(Protocol):
    name: str

    def score(self, query: str, texts: list[str]) -> np.ndarray: ...


class CrossEncoderScorer:
    def __init__(self, name: str = RERANKER):
        from sentence_transformers import CrossEncoder

        self.name = name
        self.model = CrossEncoder(name, max_length=512)

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        pairs = [(query, text) for text in texts]
        return self.model.predict(pairs, batch_size=64, show_progress_bar=False)


class RerankRetriever(ChunkRetriever):
    def __init__(
        self, ctx: BuildContext, base: ChunkRetriever, scorer: Scorer, pool: int = 50, header: bool = False
    ):
        super().__init__(ctx)
        self.base = base
        self.scorer = scorer
        self.pool = pool
        self.texts = index_texts(ctx, header)
        self.index_cost = base.index_cost

    def rank(self, query: str) -> Ranking:
        order = list(self.base.rank(query)[0])
        head, tail = order[: self.pool], order[self.pool :]
        if not head:
            return [], []
        scores = self.scorer.score(query, [self.texts[index] for index in head])
        best = descending(scores)
        floor = float(scores[best[-1]])
        ranked = [head[i] for i in best] + tail
        values = [float(scores[i]) for i in best] + [floor - n for n in range(1, len(tail) + 1)]
        return ranked, values


@register("rerank")
def build(
    ctx: BuildContext, reranker: str = RERANKER, pool: int = 50, header: bool = False, **params
) -> RerankRetriever:
    base = build_hybrid(ctx, header=header, **params)
    return RerankRetriever(ctx, base, CrossEncoderScorer(reranker), pool, header)
