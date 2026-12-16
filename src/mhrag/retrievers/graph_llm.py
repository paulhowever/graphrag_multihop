import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import numpy as np

from mhrag.protocol import IndexCost, Item, Retrieval
from mhrag.registry import BuildContext, register
from mhrag.retrievers.base import ChunkRetriever, Ranking, descending, index_texts
from mhrag.retrievers.bm25 import BM25Retriever, tokenize

SUMMARY_MODES = ("off", "items", "route")


@dataclass(frozen=True)
class Weights:
    damping: float = 0.5
    passage: float = 1.0
    entity: float = 1.0
    triple: float = 0.5
    keyword: float = 0.5
    source: float = 0.5
    community: float = 0.5
    mention: float = 1.0
    relation: float = 1.0
    passages: int = 50
    triples: int = 10


def normalized(values: dict[int, float]) -> dict[int, float]:
    total = sum(values.values())
    return {key: value / total for key, value in values.items()} if total > 0 else {}


def source_pattern(name: str) -> re.Pattern:
    short = re.split(r"\s+[|-]\s+", name)[0]
    return re.compile(rf"(?<!\w){re.escape(short)}(?!\w)", re.IGNORECASE)


class TextIndex:
    def __init__(self, texts: list[str]):
        import bm25s

        self.index = bm25s.BM25(k1=0.9, b=0.4)
        self.index.index(tokenize(texts), show_progress=False)

    def top(self, query: str, limit: int) -> dict[int, float]:
        known = [token for token in tokenize([query])[0] if token in self.index.vocab_dict]
        if not known or limit <= 0:
            return {}
        scores = self.index.get_scores(known)
        order = descending(scores)[:limit]
        return {int(index): float(scores[index]) for index in order if scores[index] > 0}


class GraphLLMRetriever(ChunkRetriever):
    def __init__(
        self,
        ctx: BuildContext,
        index,
        weights: Weights = Weights(),
        keywords: bool = True,
        meta: bool = True,
        summaries: str = "off",
        summary_items: int = 2,
    ):
        super().__init__(ctx)
        if summaries not in SUMMARY_MODES:
            raise ValueError(f"summaries={summaries}, доступны: {', '.join(SUMMARY_MODES)}")
        started = time.perf_counter()
        self.index, self.weights = index, weights
        self.summaries, self.summary_items = summaries, summary_items
        self.described = [community for community in index.communities if community.summary]
        self.passages = BM25Retriever(ctx, header=True)
        self._connect(ctx, keywords, meta)
        seconds = time.perf_counter() - started
        self.index_cost = index.cost(summaries != "off") + IndexCost(seconds=seconds)

    def _connect(self, ctx: BuildContext, keywords: bool, meta: bool) -> None:
        from scipy import sparse

        from mhrag.graphs.llm.graph import linker
        from mhrag.graphs.llm.ppr import transition
        from mhrag.graphs.llm.skeleton import term_matrix

        graph = self.index.graph
        total = len(self.chunks)
        self.entity_at = total
        size = total + len(graph.entities)
        edges: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        frequency = Counter(entity for entity, _ in graph.mentions)
        self.rarity = {entity: float(np.log(1 + total / df)) for entity, df in frequency.items()}
        if graph.mentions:
            pairs = np.array(list(graph.mentions))
            counts = np.array(list(graph.mentions.values()), dtype=float)
            rare = np.array([self.rarity[entity] for entity in pairs[:, 0]])
            edges.append(
                (
                    pairs[:, 0] + self.entity_at,
                    pairs[:, 1],
                    self.weights.mention * (1 + np.log(counts)) * rare,
                )
            )
        if graph.relations:
            pairs = np.array([(relation.subject, relation.object) for relation in graph.relations])
            edges.append(
                (
                    pairs[:, 0] + self.entity_at,
                    pairs[:, 1] + self.entity_at,
                    np.full(len(pairs), self.weights.relation),
                )
            )
        self.gazetteer = linker(graph.entities)
        self.triples = None
        if graph.relations:
            names = [entity.name for entity in graph.entities]
            self.triples = TextIndex(
                [f"{names[r.subject]} {r.relation} {names[r.object]}" for r in graph.relations]
            )

        self.terms: dict[str, int] = {}
        self.term_weight: dict[str, float] = {}
        if keywords:
            matrix, terms = term_matrix(index_texts(ctx, header=False))
            cells = matrix.tocoo()
            edges.append((cells.row, cells.col + size, cells.data))
            spread = np.asarray((matrix > 0).sum(axis=0)).ravel()
            self.terms = {term: size + column for column, term in enumerate(terms)}
            self.term_weight = {t: float(np.log(total / spread[c])) for c, t in enumerate(terms)}
            size += len(terms)

        self.source_names = [source_pattern(name) for name in {article.source for article in ctx.articles}]
        self.sources: list[tuple[re.Pattern, int]] = []
        if meta:
            articles = {article.doc_id: size + number for number, article in enumerate(ctx.articles)}
            size += len(articles)
            names = sorted({article.source for article in ctx.articles})
            sources = {name: size + number for number, name in enumerate(names)}
            size += len(sources)
            rows = np.arange(total)
            edges.append((rows, np.array([articles[c.doc_id] for c in self.chunks]), np.ones(total)))
            left = np.array([articles[article.doc_id] for article in ctx.articles])
            right = np.array([sources[article.source] for article in ctx.articles])
            edges.append((left, right, np.ones(len(left))))
            self.sources = [(source_pattern(name), node) for name, node in sources.items()]

        self.community_at = size
        self.summary_index = None
        if self.summaries != "off" and self.described:
            self.summary_index = TextIndex([community.summary for community in self.described])
            links = [(n, member) for n, c in enumerate(self.described) for member in c.members]
            pairs = np.array(links)
            edges.append((pairs[:, 0] + size, pairs[:, 1] + self.entity_at, np.ones(len(pairs))))
            size += len(self.described)

        rows, columns, values = (np.concatenate(part) for part in zip(*edges, strict=True))
        upper = sparse.csr_matrix((values, (rows, columns)), shape=(size, size))
        self.step = transition(upper + upper.T)
        self.size = size

    def _without_sources(self, query: str) -> str:
        for pattern in self.source_names:
            query = pattern.sub(" , ", query)
        return query

    def _mix(self, groups: list[tuple[float, dict[int, float]]]) -> np.ndarray:
        seeds = np.zeros(self.size)
        for weight, values in groups:
            for node, value in normalized(values).items():
                seeds[node] += weight * value
        return seeds

    def text_seeds(self, query: str) -> np.ndarray:
        weights = self.weights
        order, scores = self.passages.rank(query)
        top = zip(order[: weights.passages], scores[: weights.passages], strict=True)
        known = {term for term in tokenize([query])[0] if term in self.terms}
        groups = [
            (weights.passage, {int(chunk): float(score) for chunk, score in top}),
            (weights.keyword, {self.terms[term]: self.term_weight[term] for term in known}),
            (weights.source, {node: 1.0 for pattern, node in self.sources if pattern.search(query)}),
        ]
        if self.summary_index:
            routed = self.summary_index.top(query, 5)
            groups.append((weights.community, {self.community_at + n: s for n, s in routed.items()}))
        return self._mix(groups)

    def graph_seeds(self, query: str) -> np.ndarray:
        weights, relations = self.weights, self.index.graph.relations
        linked: dict[int, float] = defaultdict(float)
        for _, owners in self.gazetteer.find(self._without_sources(query)):
            for owner in owners:
                linked[self.entity_at + owner] = self.rarity.get(owner, 0.0) / len(owners)
        facts: dict[int, float] = defaultdict(float)
        for number, score in (self.triples.top(query, weights.triples) if self.triples else {}).items():
            for entity in (relations[number].subject, relations[number].object):
                facts[self.entity_at + entity] += score
        return self._mix([(weights.entity, linked), (weights.triple, facts)])

    def spread(self, query: str) -> np.ndarray:
        from mhrag.graphs.llm.ppr import pagerank

        seeds = self.text_seeds(query) + self.graph_seeds(query)
        return pagerank(self.step, seeds, self.weights.damping)

    def rank(self, query: str) -> Ranking:
        return self._chunks_of(self.spread(query))

    def _chunks_of(self, scores: np.ndarray) -> Ranking:
        chunks = scores[: len(self.chunks)]
        order = descending(chunks)
        order = order[chunks[order] > 0]
        return order, chunks[order]

    def retrieve(self, query: str, k: int) -> Retrieval:
        if self.summaries != "items" or not self.described:
            return super().retrieve(query, k)
        scores = self.spread(query)
        order, values = self._chunks_of(scores)
        items = [
            Item(self.chunks[i].text, self.chunks[i].doc_id, float(value), self.chunks[i].chunk_id)
            for i, value in zip(order[:k], values[:k], strict=True)
        ]
        groups = scores[self.community_at : self.community_at + len(self.described)]
        best = [int(n) for n in descending(groups)[: self.summary_items] if groups[n] > 0]
        extra = [Item(self.described[n].summary, None, float(groups[n])) for n in best]
        ranked = sorted(items + extra, key=lambda item: -item.score)
        return Retrieval(ranked[:k])


@register("graph-llm")
def build(
    ctx: BuildContext,
    variant: str = "skeleton",
    extractor: str = "bonsai2-27b",
    summaries: str | bool = "off",
    keywords: bool = True,
    meta: bool = True,
    summary_items: int = 2,
    **weights,
) -> GraphLLMRetriever:
    from mhrag.graphs.llm.build import open_index

    mode = {True: "items", False: "off"}.get(summaries, summaries)
    index = open_index(ctx, str(variant), extractor)
    return GraphLLMRetriever(ctx, index, replace(Weights(), **weights), keywords, meta, mode, summary_items)
