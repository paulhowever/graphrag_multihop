from collections.abc import Sequence

import numpy as np

from mhrag.protocol import IndexCost, Item, Retrieval
from mhrag.registry import BuildContext

Ranking = tuple[Sequence[int], Sequence[float]]


def index_texts(ctx: BuildContext, header: bool = False) -> list[str]:
    if not header:
        return [chunk.text for chunk in ctx.table.chunks]
    articles = {article.doc_id: article for article in ctx.articles}
    texts = []
    for chunk in ctx.table.chunks:
        article = articles[chunk.doc_id]
        texts.append(f"{article.title}\n{article.source}, {article.published_at[:10]}\n{chunk.text}")
    return texts


def descending(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-scores, kind="stable")


class ChunkRetriever:
    index_cost = IndexCost()

    def __init__(self, ctx: BuildContext):
        self.chunks = ctx.table.chunks

    def rank(self, query: str) -> Ranking:
        raise NotImplementedError

    def retrieve(self, query: str, k: int) -> Retrieval:
        order, scores = self.rank(query)
        return Retrieval(
            [
                Item(
                    text=self.chunks[index].text,
                    doc_id=self.chunks[index].doc_id,
                    score=float(score),
                    chunk_id=self.chunks[index].chunk_id,
                )
                for index, score in zip(order[:k], scores[:k], strict=True)
            ]
        )
