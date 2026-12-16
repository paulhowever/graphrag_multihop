import re
import time
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from mhrag.graphs.nlp.graph import KnowledgeGraph, cached_graph
from mhrag.graphs.nlp.lexical import LexicalIndex, scale
from mhrag.graphs.nlp.linking import LinkedQuery, QueryLinker, Slot
from mhrag.graphs.nlp.pagerank import personalized_pagerank, transition_matrix
from mhrag.protocol import IndexCost
from mhrag.registry import BuildContext, register
from mhrag.retrievers.base import ChunkRetriever, Ranking, descending, index_texts

WALK_TYPES = ("chunk", "article", "entity")
WALK_EDGES = ("mentions", "about", "part_of", "co_occurs")
PART_DEPTH = 50
MIN_TERMS = 2


def interleave(lists: Sequence[Sequence[int]], limit: int) -> list[int]:
    chosen = {}
    cursors = [iter(items) for items in lists]
    while cursors and len(chosen) < limit:
        alive = []
        for cursor in cursors:
            fresh = next((item for item in cursor if item not in chosen), None)
            if fresh is not None and len(chosen) < limit:
                chosen[fresh] = None
                alive.append(cursor)
        cursors = alive
    return list(chosen)


class GraphNLPRetriever(ChunkRetriever):
    def __init__(
        self,
        ctx: BuildContext,
        graph: KnowledgeGraph,
        sources: bool = True,
        dates: bool = True,
        coverage: bool = True,
        clauses: bool = True,
        ppr: float = 0.3,
        damping: float = 0.5,
        relation_weight: float = 0.1,
        bridge: float = 0.3,
        bridges: int = 3,
        rarity_power: float = 0.5,
        boost: float = 0.5,
        part_weight: float = 0.5,
        stemming: bool = True,
        template: bool = True,
    ):
        super().__init__(ctx)
        self.graph = graph
        self.sources = sources
        self.dates = dates
        self.coverage = coverage
        self.clauses = clauses
        self.ppr = ppr
        self.damping = damping
        self.bridge = bridge
        self.bridges = bridges
        self.rarity_power = rarity_power
        self.boost = boost
        self.part_weight = part_weight
        self.template = template
        started = time.perf_counter()
        self.lexical = LexicalIndex(index_texts(ctx, header=True), stemming=stemming)
        self.index_cost = graph.cost + IndexCost(seconds=time.perf_counter() - started)
        self.linker = QueryLinker(
            [article.source for article in ctx.articles],
            dict(zip(graph.aliases["alias"], graph.aliases["entity"], strict=True)),
        )
        self.prepare_metadata()
        self.prepare_walk(relation_weight)

    def prepare_metadata(self) -> None:
        edges = self.graph.edges
        articles = defaultdict(set)
        used = edges[edges["type"].isin(["published_by", "published_on"])]
        for article, value in zip(used["source"], used["target"], strict=True):
            articles[value].add(article)
        owners = np.array([f"article:{chunk.doc_id}" for chunk in self.chunks])
        self.members = {value: np.isin(owners, list(found)) for value, found in articles.items()}
        self.days = [value for value in self.members if value.startswith("date:")]

    def prepare_walk(self, relation_weight: float) -> None:
        nodes, edges = self.graph.nodes, self.graph.edges
        walk = nodes.loc[nodes["type"].isin(WALK_TYPES), "node_id"]
        self.position = {node: index for index, node in enumerate(walk)}
        self.chunk_nodes = np.array([self.position[f"chunk:{chunk.chunk_id}"] for chunk in self.chunks])

        used = edges[edges["type"].isin(WALK_EDGES)]
        rows = used["source"].map(self.position).to_numpy()
        columns = used["target"].map(self.position).to_numpy()
        kind = used["type"].to_numpy()
        mentions = kind == "mentions"
        frequency = np.bincount(columns[mentions], minlength=len(walk))
        self.rarity = np.log(1 + len(self.chunks) / np.maximum(frequency, 1))

        weights = np.log1p(used["weight"].to_numpy(dtype=float))
        to_entity = mentions | (kind == "about")
        weights[to_entity] *= self.rarity[columns[to_entity]] / self.rarity.max()
        weights[kind == "co_occurs"] *= relation_weight
        self.transition = transition_matrix(len(walk), rows, columns, weights)

        chunk_index = np.full(len(walk), -1)
        chunk_index[self.chunk_nodes] = np.arange(len(self.chunks))
        self.mention_chunks = chunk_index[rows[mentions]]
        self.mention_entities = columns[mentions]

    def day_mask(self, pattern: str) -> np.ndarray:
        matched = [self.members[day] for day in self.days if re.fullmatch(f"date:{pattern}", day)]
        return np.any(matched, axis=0) if matched else np.zeros(len(self.chunks), dtype=bool)

    def slot_mask(self, slot: Slot) -> np.ndarray:
        mask = np.ones(len(self.chunks), dtype=bool)
        if slot.source and self.sources:
            mask = self.members[f"source:{slot.source}"]
        if slot.date and self.dates:
            dated = mask & self.day_mask(slot.date)
            if dated.any():
                return dated
        return mask

    def walk(self, entities: Sequence[str]) -> np.ndarray:
        seeds = np.zeros(len(self.position))
        linked = [self.position[f"entity:{entity}"] for entity in entities]
        seeds[linked] = self.rarity[linked]
        return scale(personalized_pagerank(self.transition, seeds, self.damping)[self.chunk_nodes])

    def bridge_scores(self, fields: Sequence[np.ndarray]) -> np.ndarray:
        totals = np.zeros(len(self.position))
        for field in fields:
            best = np.zeros(len(self.position))
            np.maximum.at(best, self.mention_entities, field[self.mention_chunks])
            totals += best
        totals *= self.rarity**self.rarity_power
        leaders = descending(totals)[: self.bridges]
        weights = np.zeros(len(self.position))
        weights[leaders] = totals[leaders]
        carried = np.zeros(len(self.chunks))
        np.maximum.at(carried, self.mention_chunks, scale(weights)[self.mention_entities])
        return carried

    def query_scores(self, query: str, linked: LinkedQuery, masks: Sequence[np.ndarray]) -> np.ndarray:
        scores = self.lexical.scores(self.lexical.terms(query, self.template))
        boosted = np.zeros(len(self.chunks), dtype=bool)
        for mask in masks:
            if not mask.all():
                boosted |= mask
        scores = scale(scores * (1 + self.boost * boosted))
        if self.ppr and linked.entities:
            scores = (1 - self.ppr) * scores + self.ppr * self.walk(linked.entities)
        return scores

    def query_parts(
        self, linked: LinkedQuery, masks: Sequence[np.ndarray]
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        texts = []
        if self.coverage:
            texts += [(slot.text, mask) for slot, mask in zip(linked.slots, masks, strict=True)]
        if self.clauses and len(linked.clauses) > 1:
            allowed = np.any(masks, axis=0) if masks else np.ones(len(self.chunks), dtype=bool)
            texts += [(clause, allowed) for clause in linked.clauses]
        parts = []
        for text, mask in texts:
            terms = self.lexical.terms(text, self.template)
            if len(set(terms)) >= MIN_TERMS:
                parts.append((scale(self.lexical.scores(terms) * mask), mask))
        if self.bridge and len(parts) > 1:
            lift = 1 + self.bridge * self.bridge_scores([scores for scores, _ in parts])
            parts = [(scores * lift, mask) for scores, mask in parts]
        return parts

    def rank(self, query: str) -> Ranking:
        linked = self.linker.link(query)
        masks = [self.slot_mask(slot) for slot in linked.slots]
        base = self.query_scores(query, linked, masks)
        lists = []
        for own, mask in self.query_parts(linked, masks):
            scores = (self.part_weight * own + (1 - self.part_weight) * base) * mask
            lists.append([index for index in descending(scores)[:PART_DEPTH].tolist() if scores[index] > 0])
        order = [index for index in descending(base).tolist() if base[index] > 0]
        ranked = list(dict.fromkeys(interleave(lists, PART_DEPTH) + order))
        return ranked, [1 / place for place in range(1, len(ranked) + 1)]


@register("graph-nlp")
def build(ctx: BuildContext, **params) -> GraphNLPRetriever:
    return GraphNLPRetriever(ctx, cached_graph(ctx.articles, ctx.table, ctx.artifacts / "graph"), **params)
