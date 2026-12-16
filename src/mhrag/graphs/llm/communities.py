from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from mhrag.graphs.llm.graph import LITERALS, Graph
from mhrag.llm import MAX_IN_FLIGHT, LLMClient, Reply

SEED = 42
SUMMARY_FACTS = 40
SUMMARY_TOKENS = 220
SUMMARY_PROMPT = """You get facts from a group of related news articles, one per line.
Write a summary of at most 100 words: what the group is about, the main people and organizations,
the key events with dates. Use only the given facts. Plain text, no lists, no introduction."""


@dataclass(frozen=True)
class Community:
    members: tuple[int, ...]
    size: int
    title: str
    summary: str = ""


def detect(graph: Graph, resolution: float = 1.0) -> list[tuple[int, ...]]:
    import igraph
    import leidenalg

    weights = Counter()
    for relation in graph.relations:
        weights[tuple(sorted((relation.subject, relation.object)))] += 1
    network = igraph.Graph(n=len(graph.entities), edges=list(weights))
    partition = leidenalg.find_partition(
        network,
        leidenalg.RBConfigurationVertexPartition,
        weights=list(weights.values()),
        resolution_parameter=resolution,
        seed=SEED,
    )
    return sorted((tuple(members) for members in partition), key=lambda members: (-len(members), members))


def facts_of(graph: Graph, members: Sequence[int], limit: int = SUMMARY_FACTS) -> list[str]:
    inside, degree = set(members), Counter()
    own = [r for r in graph.relations if r.subject in inside and r.object in inside]
    for relation in own:
        degree[relation.subject] += 1
        degree[relation.object] += 1
    best = sorted(own, key=lambda r: -(min(degree[r.subject], 50) + min(degree[r.object], 50)))
    taken, per_entity = [], defaultdict(int)
    for relation in best:
        if per_entity[relation.subject] >= 8:
            continue
        per_entity[relation.subject] += 1
        names = graph.entities[relation.subject].name, graph.entities[relation.object].name
        taken.append(f"{names[0]} | {relation.relation} | {names[1]}")
        if len(taken) == limit:
            break
    return list(dict.fromkeys(taken))


def title_of(graph: Graph, members: Sequence[int]) -> str:
    named = [index for index in sorted(members) if graph.entities[index].kind not in LITERALS]
    return ", ".join(graph.entities[index].name for index in (named or sorted(members))[:3])


def summarize(
    llm: LLMClient, graph: Graph, partition: Sequence[tuple[int, ...]], top: int, workers: int = MAX_IN_FLIGHT
) -> tuple[list[Community], list[Reply]]:
    def run(members: tuple[int, ...]) -> Reply:
        messages = [
            {"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user", "content": "\n".join(facts_of(graph, members))},
        ]
        return llm.chat(messages, stage="summaries", max_tokens=SUMMARY_TOKENS)

    with ThreadPoolExecutor(workers) as pool:
        replies = list(pool.map(run, partition[:top]))
    texts = [reply.text.strip() for reply in replies] + [""] * max(0, len(partition) - top)
    communities = [
        Community(members, len(members), title_of(graph, members), text)
        for members, text in zip(partition, texts, strict=False)
    ]
    return communities, replies
