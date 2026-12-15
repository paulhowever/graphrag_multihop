from collections import defaultdict
from collections.abc import Sequence

from mhrag.protocol import IndexCost
from mhrag.registry import BuildContext, register
from mhrag.retrievers.base import ChunkRetriever, Ranking
from mhrag.retrievers.bm25 import BM25Retriever
from mhrag.retrievers.dense import MODEL, DenseRetriever, SentenceEncoder


def rrf(rankings: Sequence[Sequence[int]], k0: int = 60) -> list[tuple[int, float]]:
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            scores[int(index)] += 1 / (k0 + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


class HybridRetriever(ChunkRetriever):
    def __init__(self, ctx: BuildContext, parts: Sequence[ChunkRetriever], k0: int = 60):
        super().__init__(ctx)
        self.parts = parts
        self.k0 = k0
        self.index_cost = sum((part.index_cost for part in parts), IndexCost())

    def rank(self, query: str) -> Ranking:
        fused = rrf([part.rank(query)[0] for part in self.parts], self.k0)
        return [index for index, _ in fused], [score for _, score in fused]


@register("hybrid")
def build(ctx: BuildContext, model: str = MODEL, header: bool = False, k0: int = 60) -> HybridRetriever:
    bm25 = BM25Retriever(ctx, header=header)
    dense = DenseRetriever(ctx, SentenceEncoder(model), header)
    return HybridRetriever(ctx, [bm25, dense], k0)
