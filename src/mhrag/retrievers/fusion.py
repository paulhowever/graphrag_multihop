from collections import defaultdict
from collections.abc import Hashable, Sequence
from dataclasses import replace

import numpy as np

from mhrag.protocol import IndexCost, Item, Retrieval, Retriever
from mhrag.registry import BuildContext, build_retriever, register
from mhrag.retrievers.rerank import RERANKER, CrossEncoderScorer, Scorer

METHODS = ("rrf", "score")


def fuse_ranks(rankings: Sequence[Sequence[Hashable]], weights: Sequence[float], k0: int = 60) -> dict:
    fused = defaultdict(float)
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, key in enumerate(ranking, start=1):
            fused[key] += weight / (k0 + rank)
    return dict(fused)


def fuse_scores(scores: Sequence[dict[Hashable, float]], weights: Sequence[float]) -> dict:
    fused = defaultdict(float)
    for part, weight in zip(scores, weights, strict=True):
        if not part:
            continue
        low, high = min(part.values()), max(part.values())
        for key, value in part.items():
            fused[key] += weight * ((value - low) / (high - low) if high > low else 1.0)
    return dict(fused)


def ordered(fused: dict) -> list:
    return sorted(fused, key=lambda key: -fused[key])


def item_key(item: Item) -> Hashable:
    return item.chunk_id or (item.doc_id, item.text)


class FusionRetriever:
    def __init__(
        self,
        ctx: BuildContext,
        parts: Sequence[Retriever],
        weights: Sequence[float],
        method: str = "rrf",
        k0: int = 60,
        depth: int = 100,
        scorer: Scorer | None = None,
        pool: int = 30,
        rerank_weight: float = 1.0,
    ):
        if method not in METHODS:
            raise ValueError(f"неизвестный способ слияния {method}, доступны: {', '.join(METHODS)}")
        if len(parts) != len(weights):
            raise ValueError(f"поисковиков {len(parts)}, а весов {len(weights)}")
        self.parts = list(parts)
        self.weights = [float(weight) for weight in weights]
        self.method = method
        self.k0 = k0
        self.depth = depth
        self.scorer = scorer
        self.pool = pool
        self.rerank_weight = rerank_weight
        self.headers = {a.doc_id: f"{a.title}\n{a.source}, {a.published_at[:10]}\n" for a in ctx.articles}
        self.index_cost = sum((part.index_cost for part in parts), IndexCost())

    def fuse(self, results: Sequence[Retrieval]) -> dict:
        if self.method == "rrf":
            return fuse_ranks([[item_key(i) for i in r.items] for r in results], self.weights, self.k0)
        return fuse_scores([{item_key(i): i.score for i in r.items} for r in results], self.weights)

    def rerank(self, query: str, order: list, items: dict) -> list:
        head, tail = order[: self.pool], order[self.pool :]
        if not head:
            return order
        texts = [self.headers.get(items[key].doc_id, "") + items[key].text for key in head]
        scores = np.asarray(self.scorer.score(query, texts))
        best = [head[index] for index in np.argsort(-scores, kind="stable")]
        weights = [1 - self.rerank_weight, self.rerank_weight]
        blended = fuse_ranks([head, best], weights, self.k0)
        return ordered(blended) + tail

    def retrieve(self, query: str, k: int) -> Retrieval:
        results = [part.retrieve(query, self.depth) for part in self.parts]
        tokens = sum(result.retrieval_llm_tokens for result in results)
        if all(result.abstain for result in results):
            return Retrieval([], tokens, abstain=True)
        items = {}
        for result in results:
            for item in result.items:
                items.setdefault(item_key(item), item)
        order = ordered(self.fuse(results))
        if self.scorer is not None:
            order = self.rerank(query, order, items)
        ranked = [replace(items[key], score=1 / place) for place, key in enumerate(order[:k], start=1)]
        return Retrieval(ranked, tokens, abstain=False)


def names_of(value: str | Sequence[str]) -> list[str]:
    parts = value.split(",") if isinstance(value, str) else value
    return [part.strip() for part in parts if part.strip()]


def weights_of(value: str | float | Sequence[float] | None, count: int) -> list[float]:
    if value is None:
        return [1.0] * count
    if isinstance(value, str):
        return [float(weight) for weight in value.split(",")]
    return [float(value)] if isinstance(value, int | float) else [float(weight) for weight in value]


@register("fusion")
def build(
    ctx: BuildContext,
    parts: str | list[str] = "graph-nlp,bm25",
    weights: str | float | list[float] | None = None,
    method: str = "rrf",
    k0: int = 60,
    depth: int = 100,
    rerank: bool = False,
    reranker: str = RERANKER,
    pool: int = 30,
    rerank_weight: float = 1.0,
    **params,
) -> FusionRetriever:
    names = names_of(parts)
    own = {name: {} for name in names}
    for key, value in params.items():
        name, _, field = key.partition(".")
        if name not in own or not field:
            raise TypeError(f"неизвестный параметр {key}")
        own[name][field] = value
    shares = weights_of(weights, len(names))
    if len(shares) != len(names):
        raise ValueError(f"поисковиков {len(names)}, а весов {len(shares)}")
    retrievers = [build_retriever(name, ctx, own[name]) for name in names]
    scorer = CrossEncoderScorer(reranker) if rerank else None
    return FusionRetriever(ctx, retrievers, shares, method, k0, depth, scorer, pool, rerank_weight)
