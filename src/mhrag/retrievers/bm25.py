import time

import bm25s

from mhrag.protocol import IndexCost
from mhrag.registry import BuildContext, register
from mhrag.retrievers.base import ChunkRetriever, Ranking, descending, index_texts


def tokenize(texts: list[str]) -> list[list[str]]:
    return bm25s.tokenize(texts, stopwords="en", return_ids=False, show_progress=False)


class BM25Retriever(ChunkRetriever):
    def __init__(self, ctx: BuildContext, k1: float = 1.5, b: float = 0.75, header: bool = False):
        super().__init__(ctx)
        started = time.perf_counter()
        self.index = bm25s.BM25(k1=k1, b=b)
        self.index.index(tokenize(index_texts(ctx, header)), show_progress=False)
        self.index_cost = IndexCost(seconds=time.perf_counter() - started)

    def rank(self, query: str) -> Ranking:
        known = [token for token in tokenize([query])[0] if token in self.index.vocab_dict]
        if not known:
            return [], []
        scores = self.index.get_scores(known)
        order = descending(scores)
        order = order[scores[order] > 0]
        return order, scores[order]


@register("bm25")
def build(ctx: BuildContext, **params) -> BM25Retriever:
    return BM25Retriever(ctx, **params)
