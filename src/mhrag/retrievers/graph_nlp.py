import re
import time
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from mhrag.graphs.nlp.graph import KnowledgeGraph, cached_graph
from mhrag.graphs.nlp.lexical import LexicalIndex, scale
from mhrag.graphs.nlp.linking import QueryLinker, Slot
from mhrag.graphs.nlp.pagerank import personalized_pagerank, transition_matrix
from mhrag.protocol import IndexCost
from mhrag.registry import BuildContext, register
from mhrag.retrievers.base import ChunkRetriever, Ranking, descending, index_texts

WALK_TYPES = ("chunk", "article", "entity")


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
        ppr: float = 0.5,
        coverage: bool = True,
        clauses: bool = True,
        source_boost: float = 0.5,
        date_boost: float = 0.5,
        part_weight: float = 0.5,
        damping: float = 0.5,
        passage_seeds: int = 20,
        entity_seed: float = 0.3,
        mention_weight: float = 1.0,
        article_weight: float = 1.0,
        relation_weight: float = 0.1,
        protect: int = 0,
        bridge: float = 0.3,
        bridges: int = 3,
        bridge_known: bool = True,
        hub: float = 0.0,
        min_terms: int = 2,
        stemming: bool = True,
        template: bool = True,
    ):
        super().__init__(ctx)
        self.graph = graph
        self.options = dict(
            sources=sources,
            dates=dates,
            coverage=coverage,
            clauses=clauses,
        )
        self.ppr = ppr
        self.source_boost = source_boost
        self.date_boost = date_boost
        self.part_weight = part_weight
        self.damping = damping
        self.passage_seeds = passage_seeds
        self.entity_seed = entity_seed
        self.protect = protect
        self.bridge = bridge
        self.bridges = bridges
        self.bridge_known = bridge_known
        self.hub = hub
        self.min_terms = min_terms
        self.template = template
        started = time.perf_counter()
        self.lexical = LexicalIndex(index_texts(ctx, header=True), stemming=stemming)
        self.index_cost = graph.cost + IndexCost(seconds=time.perf_counter() - started)
        self.linker = QueryLinker(
            [article.source for article in ctx.articles],
            dict(zip(graph.aliases["alias"], graph.aliases["entity"], strict=True)),
        )
        self.link_metadata()
        self.prepare_walk(mention_weight, article_weight, relation_weight)

    def link_metadata(self) -> None:
        edges = self.graph.edges
        owners = np.array([f"article:{chunk.doc_id}" for chunk in self.chunks])
        self.members = {}
        for relation in ("published_by", "published_on"):
            found = defaultdict(set)
            part = edges[edges["type"] == relation]
            for article, value in zip(part["source"], part["target"], strict=True):
                found[value].add(article)
            for value, articles in found.items():
                self.members[value] = np.isin(owners, list(articles))
        self.days = [node for node in self.members if node.startswith("date:")]

    def prepare_walk(self, mention_weight: float, article_weight: float, relation_weight: float) -> None:
        nodes, edges = self.graph.nodes, self.graph.edges
        walk = nodes.loc[nodes["type"].isin(WALK_TYPES), "node_id"]
        self.position = {node: index for index, node in enumerate(walk)}
        self.chunk_nodes = np.array([self.position[f"chunk:{chunk.chunk_id}"] for chunk in self.chunks])
        kinds = {
            "mentions": mention_weight,
            "about": mention_weight,
            "part_of": article_weight,
            "co_occurs": relation_weight,
        }
        used = edges[edges["type"].isin(kinds)]
        rows = used["source"].map(self.position).to_numpy()
        columns = used["target"].map(self.position).to_numpy()
        kind = used["type"].to_numpy()
        weights = np.log1p(used["weight"].to_numpy(dtype=float))
        mentions = kind == "mentions"
        self.prepare_bridge(rows[mentions], columns[mentions])
        frequency = np.bincount(columns[mentions], minlength=len(walk))
        self.rarity = np.log(1 + len(self.chunks) / np.maximum(frequency, 1))
        towards_entity = np.isin(kind, ["mentions", "about"])
        weights[towards_entity] *= self.rarity[columns[towards_entity]] / self.rarity.max()
        weights *= np.array([kinds[name] for name in kind])
        self.transition = transition_matrix(len(walk), rows, columns, weights)

    def lexical_scores(self, text: str) -> np.ndarray:
        return self.lexical.scores(self.lexical.terms(text, self.template))

    def prepare_bridge(self, rows: np.ndarray, columns: np.ndarray) -> None:
        inverse = np.full(len(self.position), -1)
        inverse[self.chunk_nodes] = np.arange(len(self.chunks))
        self.pair_chunks, self.pair_entities = inverse[rows], columns

    def bridge_scores(self, fields: list[np.ndarray], known: Sequence[str]) -> np.ndarray:
        totals = np.zeros(len(self.position))
        for field in fields:
            best = np.zeros(len(self.position))
            np.maximum.at(best, self.pair_entities, field[self.pair_chunks])
            totals += best
        totals *= self.rarity**self.hub
        if not self.bridge_known:
            totals[[self.position[f"entity:{entity}"] for entity in known]] = 0
        leaders = descending(totals)[: self.bridges]
        weights = np.zeros(len(self.position))
        weights[leaders] = totals[leaders] / max(totals[leaders[0]], 1e-9)
        carried = np.zeros(len(self.chunks))
        np.maximum.at(carried, self.pair_chunks, weights[self.pair_entities])
        return carried

    def day_mask(self, pattern: str) -> np.ndarray:
        matched = [self.members[day] for day in self.days if re.fullmatch(f"date:{pattern}", day)]
        return np.any(matched, axis=0) if matched else np.zeros(len(self.chunks), dtype=bool)

    def slot_mask(self, slot: Slot) -> np.ndarray:
        everything = np.ones(len(self.chunks), dtype=bool)
        source = everything
        if slot.source and self.options["sources"]:
            source = self.members[f"source:{slot.source}"]
        if slot.date and self.options["dates"]:
            both = source & self.day_mask(slot.date)
            if both.any():
                return both
        return source

    def walk(self, scores: np.ndarray, entities: Sequence[str]) -> np.ndarray:
        seeds = np.zeros(len(self.position))
        best = descending(scores)[: self.passage_seeds]
        seeds[self.chunk_nodes[best]] = scores[best]
        if seeds.sum() > 0:
            seeds *= (1 - self.entity_seed) / seeds.sum()
        linked = [self.position[f"entity:{entity}"] for entity in entities]
        if linked:
            weights = self.rarity[linked]
            seeds[linked] += self.entity_seed * weights / weights.sum()
        return scale(personalized_pagerank(self.transition, seeds, self.damping)[self.chunk_nodes])

    def rank(self, query: str) -> Ranking:
        linked = self.linker.link(query)
        base = self.lexical_scores(query)
        masks = [self.slot_mask(slot) for slot in linked.slots]
        for slot, mask in zip(linked.slots, masks, strict=True):
            if not mask.all():
                boost = self.date_boost if slot.date and self.options["dates"] else self.source_boost
                base = np.maximum(base, np.where(mask, base * (1 + boost), 0))
        base = scale(base)
        if self.ppr:
            base = (1 - self.ppr) * base + self.ppr * self.walk(base, linked.entities)
        if not base.any():
            return [], []
        order = descending(base)
        order = order[base[order] > 0]
        parts = self.parts(linked, masks, base)
        chosen = list(order[: self.protect])
        chosen += [i for i in interleave(parts, 50) if i not in chosen]
        seen = set(chosen)
        ranked = chosen + [i for i in order if i not in seen]
        return ranked, [1 / (place + 1) for place in range(len(ranked))]

    def parts(self, linked, masks: list[np.ndarray], base: np.ndarray) -> list[list[int]]:
        lists = []
        texts = []
        if self.options["coverage"]:
            texts += [(slot.text, mask) for slot, mask in zip(linked.slots, masks, strict=True)]
        if self.options["clauses"] and len(linked.clauses) > 1:
            allowed = np.any(masks, axis=0) if masks else np.ones(len(base), dtype=bool)
            texts += [(clause, allowed) for clause in linked.clauses]
        fields = []
        for text, mask in texts:
            terms = self.lexical.terms(text, self.template)
            if len(set(terms)) >= self.min_terms:
                fields.append((scale(np.where(mask, self.lexical.scores(terms), 0)), mask))
        if self.bridge and len(fields) > 1:
            carried = self.bridge_scores([own for own, _ in fields], linked.entities)
            fields = [(own * (1 + self.bridge * carried), mask) for own, mask in fields]
        for own, mask in fields:
            scores = np.where(mask, self.part_weight * own + (1 - self.part_weight) * base, 0)
            order = descending(scores)[:50]
            lists.append([int(i) for i in order if scores[i] > 0])
        return lists


@register("graph-nlp")
def build(ctx: BuildContext, **params) -> GraphNLPRetriever:
    graph = cached_graph(ctx.articles, ctx.table, ctx.artifacts / "graph")
    return GraphNLPRetriever(ctx, graph, **params)
