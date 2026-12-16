import hashlib
import json
import re
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Container, Sequence
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

import pandas as pd

from mhrag.chunking import ChunkTable
from mhrag.data import Article
from mhrag.graphs.nlp.entities import LABELS, Mention, is_entity, normalize_entity, resolve_entities
from mhrag.protocol import IndexCost

MODEL = "en_core_web_sm"
VERSION = 3
MAX_ALIAS_WORDS = 6
MAX_LOWER_SHARE = 0.1
WORD = re.compile(r"[^\W_](?:[\w.&'’-]*\w)?")
Extractor = Callable[[Sequence[str]], list[list[tuple[int, int, str]]]]


@dataclass(frozen=True)
class KnowledgeGraph:
    nodes: pd.DataFrame
    edges: pd.DataFrame
    aliases: pd.DataFrame
    stats: dict
    cost: IndexCost


class SpacyExtractor:
    name = MODEL

    def __call__(self, texts: Sequence[str]) -> list[list[tuple[int, int, str]]]:
        import spacy

        skipped = ["tok2vec", "tagger", "parser", "attribute_ruler", "lemmatizer"]
        nlp = spacy.load(MODEL, disable=skipped)
        return [
            [(ent.start_char, ent.end_char, ent.label_) for ent in doc.ents if ent.label_ in LABELS]
            for doc in nlp.pipe(texts, batch_size=16)
        ]


def collect_mentions(articles: Sequence[Article], extract: Extractor) -> list[Mention]:
    found = extract([article.body for article in articles])
    return [
        Mention(article.doc_id, start, end, article.body[start:end], label)
        for article, spans in zip(articles, found, strict=True)
        for start, end, label in spans
    ]


def scan_entities(text: str, aliases: Container[str]) -> list[tuple[int, int, str]]:
    words = [match.span() for match in WORD.finditer(text)]
    found = []
    first = 0
    while first < len(words):
        start = words[first][0]
        size = 1
        if text[start].isupper() or any(char.isupper() for char in text[start : words[first][1]]):
            for length in range(min(MAX_ALIAS_WORDS, len(words) - first), 0, -1):
                end = words[first + length - 1][1]
                key = normalize_entity(text[start:end])
                if key in aliases:
                    found.append((start, end, key))
                    size = length
                    break
        first += size
    return found


def proper_names(texts: Sequence[str], aliases: Container[str]) -> set[str]:
    lower, total = Counter(), Counter()
    for text in texts:
        for match in WORD.finditer(text):
            key = normalize_entity(match.group())
            total[key] += 1
            lower[key] += match.group().islower()
    return {alias for alias in aliases if " " in alias or lower[alias] <= MAX_LOWER_SHARE * total[alias]}


def propagate_mentions(articles: Sequence[Article], mentions: list[Mention]) -> list[Mention]:
    labels, taken = defaultdict(Counter), defaultdict(list)
    for mention in mentions:
        labels[normalize_entity(mention.text)][mention.label] += 1
        taken[mention.doc_id].append((mention.start, mention.end))
    texts = [article.body for article in articles]
    names = proper_names(texts, {key for key in labels if is_entity(key)})
    added = []
    for article in articles:
        spans = sorted(taken[article.doc_id])
        starts = [start for start, _ in spans]
        for start, end, key in scan_entities(article.body, names):
            position = bisect_right(starts, start)
            before = position > 0 and spans[position - 1][1] > start
            after = position < len(spans) and spans[position][0] < end
            if not before and not after:
                label = labels[key].most_common(1)[0][0]
                added.append(Mention(article.doc_id, start, end, article.body[start:end], label))
    return mentions + added


def title_entities(title: str, aliases: dict[str, str]) -> set[str]:
    return {aliases[key] for _, _, key in scan_entities(title, aliases)}


def metadata_rows(articles: Sequence[Article]) -> tuple[dict[str, tuple[str, str]], Counter]:
    nodes, edges = {}, Counter()
    for article in articles:
        node = f"article:{article.doc_id}"
        nodes[node] = ("article", article.title)
        links = {
            "published_by": ("source", article.source),
            "published_on": ("date", article.published_at[:10]),
            "written_by": ("author", article.author),
            "in_category": ("category", article.category),
        }
        for relation, (kind, value) in links.items():
            if value:
                nodes[f"{kind}:{value}"] = (kind, value)
                edges[node, f"{kind}:{value}", relation] += 1
    return nodes, edges


def best_alias(aliases: dict[str, Counter]) -> dict[str, str]:
    return {alias: min(keys, key=lambda key: (-keys[key], key)) for alias, keys in aliases.items()}


def entity_edges(table: ChunkTable, mentions: Sequence[Mention], keys: Sequence[str | None]) -> Counter:
    by_doc = defaultdict(list)
    for mention, key in zip(mentions, keys, strict=True):
        if key:
            by_doc[mention.doc_id].append((mention.start, mention.end, key))
    edges = Counter()
    for chunk in table.chunks:
        edges[f"chunk:{chunk.chunk_id}", f"article:{chunk.doc_id}", "part_of"] = 1
        for start, end, key in by_doc[chunk.doc_id]:
            if chunk.start <= start and end <= chunk.end:
                edges[f"chunk:{chunk.chunk_id}", f"entity:{key}", "mentions"] += 1
    starts = defaultdict(list)
    for sentence in table.sentences:
        starts[sentence.doc_id].append(sentence.start)
    for doc_id, found in by_doc.items():
        groups = defaultdict(set)
        for start, _, key in found:
            groups[bisect_right(starts[doc_id], start)].add(key)
        for group in groups.values():
            for left, right in combinations(sorted(group), 2):
                edges[f"entity:{left}", f"entity:{right}", "co_occurs"] += 1
    return edges


def build_graph(articles: Sequence[Article], table: ChunkTable, extract: Extractor) -> KnowledgeGraph:
    started = time.perf_counter()
    recognized = collect_mentions(articles, extract)
    mentions = propagate_mentions(articles, recognized)
    resolution = resolve_entities(mentions, [article.body for article in articles])
    aliases = best_alias(resolution.aliases)

    nodes, edges = metadata_rows(articles)
    for chunk in table.chunks:
        nodes[f"chunk:{chunk.chunk_id}"] = ("chunk", chunk.text[:80])
    edges.update(entity_edges(table, mentions, resolution.keys))
    for article in articles:
        for key in title_entities(article.title, aliases):
            edges[f"article:{article.doc_id}", f"entity:{key}", "about"] = 1

    names, labels, totals = defaultdict(Counter), defaultdict(Counter), Counter()
    for mention, key in zip(mentions, resolution.keys, strict=True):
        if key:
            own = normalize_entity(mention.text) == key
            names[key][" ".join(mention.text.split())] += own
            labels[key][mention.label] += own
            totals[key] += 1
    for key in names:
        nodes[f"entity:{key}"] = ("entity", names[key].most_common(1)[0][0])

    rows = [
        (
            node,
            kind,
            label,
            labels[node[7:]].most_common(1)[0][0] if kind == "entity" else None,
            totals[node[7:]] if kind == "entity" else 0,
        )
        for node, (kind, label) in nodes.items()
    ]
    node_table = pd.DataFrame(rows, columns=["node_id", "type", "label", "entity_type", "mentions"])
    edge_table = pd.DataFrame(
        [(*edge, weight) for edge, weight in edges.items()], columns=["source", "target", "type", "weight"]
    )
    alias_table = pd.DataFrame(
        [(alias, key, resolution.aliases[alias].total()) for alias, key in aliases.items()],
        columns=["alias", "entity", "mentions"],
    )
    seconds = time.perf_counter() - started
    stats = {
        "nodes": node_table["type"].value_counts().to_dict(),
        "edges": edge_table["type"].value_counts().to_dict(),
        "entity_types": node_table["entity_type"].value_counts().to_dict(),
        "recognized_mentions": len(recognized),
        "mentions": sum(key is not None for key in resolution.keys),
        "dedup": resolution.stats,
    }
    return KnowledgeGraph(node_table, edge_table, alias_table, stats, IndexCost(seconds=seconds))


def fingerprint(articles: Sequence[Article], table: ChunkTable, extractor: str) -> str:
    chunks = [(chunk.chunk_id, chunk.start, chunk.end) for chunk in table.chunks]
    payload = [VERSION, extractor, [asdict(article) for article in articles], chunks]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()[:16]


def load_graph(folder: Path) -> KnowledgeGraph:
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    tables = [pd.read_parquet(folder / f"{name}.parquet") for name in ("nodes", "edges", "aliases")]
    return KnowledgeGraph(*tables, meta["stats"], IndexCost(**meta["cost"]))


def to_networkx(graph: KnowledgeGraph):
    import networkx as nx

    result = nx.Graph()
    for node, kind, label, entity_type, mentions in graph.nodes.itertuples(index=False):
        result.add_node(node, type=kind, label=label, entity_type=entity_type or "", mentions=int(mentions))
    for source, target, kind, weight in graph.edges.itertuples(index=False):
        result.add_edge(source, target, type=kind, weight=int(weight))
    return result


def subgraph(graph: KnowledgeGraph, node_ids: Sequence[str], hops: int = 1, types: Sequence[str] = ()):
    import networkx as nx

    full = to_networkx(graph)
    missing = [node for node in node_ids if node not in full]
    if missing:
        raise KeyError(f"нет узлов: {', '.join(missing)}")
    kept = set(node_ids)
    if types:
        allowed = [node for node, kind in full.nodes(data="type") if kind in types or node in kept]
        full = full.subgraph(allowed)
    for node in node_ids:
        kept |= set(nx.ego_graph(full, node, radius=hops))
    return full.subgraph(kept).copy()


def save_graph(graph: KnowledgeGraph, folder: Path, digest: str) -> None:
    import networkx as nx

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").unlink(missing_ok=True)
    for name in ("nodes", "edges", "aliases"):
        getattr(graph, name).to_parquet(folder / f"{name}.parquet", index=False)
    nx.write_graphml(to_networkx(graph), folder / "graph.graphml")
    meta = {"digest": digest, "stats": graph.stats, "cost": asdict(graph.cost)}
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def cached_graph(
    articles: Sequence[Article], table: ChunkTable, folder: Path, extract: Extractor | None = None
) -> KnowledgeGraph:
    extract = extract or SpacyExtractor()
    digest = fingerprint(articles, table, getattr(extract, "name", "custom"))
    meta = folder / "meta.json"
    if not meta.exists() or json.loads(meta.read_text(encoding="utf-8"))["digest"] != digest:
        save_graph(build_graph(articles, table, extract), folder, digest)
    return load_graph(folder)
