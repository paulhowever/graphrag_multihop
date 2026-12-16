import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from mhrag.chunking import build_chunks
from mhrag.config import ARTIFACTS_DIR
from mhrag.data import load_articles
from mhrag.graphs.llm.communities import Community, detect, summarize
from mhrag.graphs.llm.extract import EXTRACTORS, Extraction, build_units, extract
from mhrag.graphs.llm.graph import Entity, Graph, Relation, build_graph
from mhrag.graphs.llm.skeleton import ordered_units
from mhrag.llm import Reply
from mhrag.protocol import IndexCost
from mhrag.registry import BuildContext

TASK = "graph-llm"
MAIN_EXTRACTOR = "bonsai2-27b"
SHARES = {"none": 0.0, "skeleton": 0.2, "full": 1.0}
SUMMARIES = 100
TOKEN_LIMIT = 5_000_000
PATIENCE = 6 * 3600.0


@dataclass(frozen=True)
class Index:
    graph: Graph
    communities: list[Community]
    ledger: dict

    def cost(self, summaries: bool = False) -> IndexCost:
        stages = ["extraction", "summaries"] if summaries else ["extraction"]
        spent = [self.ledger[stage] for stage in stages]
        return IndexCost(
            llm_prompt_tokens=sum(stage["prompt_tokens"] for stage in spent),
            llm_completion_tokens=sum(stage["completion_tokens"] for stage in spent),
            seconds=self.ledger["local_seconds"] + sum(stage["wall_seconds"] for stage in spent),
        )


def share_of(variant: str) -> float:
    return SHARES[variant] if variant in SHARES else float(variant)


def spending(replies: Sequence[Reply], workers: int) -> dict:
    seconds = sum(reply.seconds for reply in replies)
    return {
        "calls": len(replies),
        "prompt_tokens": sum(reply.prompt_tokens for reply in replies),
        "completion_tokens": sum(reply.completion_tokens for reply in replies),
        "truncated": sum(reply.finish_reason == "length" for reply in replies),
        "request_seconds": round(seconds, 2),
        "wall_seconds": round(seconds / workers, 2),
    }


class Progress:
    def __init__(self, hours: float, tokens: int, every: int = 25):
        self.started = time.monotonic()
        self.hours, self.tokens, self.every = hours, tokens, every
        self.done = self.spent = self.fresh = 0

    def __call__(self, extraction: Extraction) -> bool:
        self.done += 1
        self.fresh += not all(reply.cached for reply in extraction.replies)
        self.spent += sum(reply.tokens for reply in extraction.replies)
        elapsed = time.monotonic() - self.started
        if self.done % self.every == 0:
            print(f"{self.done} окон, новых {self.fresh}, токенов {self.spent}, {elapsed:.0f} с", flush=True)
        return elapsed < self.hours * 3600 and self.spent < self.tokens


def build_index(
    ctx: BuildContext,
    variant: str,
    extractor: str = MAIN_EXTRACTOR,
    hours: float = 4.0,
    tokens: int = TOKEN_LIMIT,
    top: int = SUMMARIES,
) -> Index:
    settings = EXTRACTORS[extractor]
    share = share_of(variant)
    if share > 0:
        if ctx.llm.model != settings.model:
            raise ValueError(f"нужна модель {settings.model}, в окружении {ctx.llm.model}")
        ctx.llm.patience = PATIENCE
    started = time.perf_counter()
    units = ordered_units(build_units(ctx.articles, ctx.table.chunks, settings.window))
    chosen = units[: round(share * len(units))]
    ordering = time.perf_counter() - started
    extractions = extract(ctx.llm, ctx.articles, chosen, settings, Progress(hours, tokens)) if chosen else []
    started = time.perf_counter()
    rows = [(e.unit.doc_id, e.unit.chunks, e.triples) for e in extractions]
    graph = build_graph(rows, ctx.table.chunks)
    partition = detect(graph) if graph.entities else []
    local = ordering + time.perf_counter() - started
    communities, replies = (
        summarize(ctx.llm, graph, partition, top, settings.workers) if partition else ([], [])
    )
    ledger = {
        "variant": variant,
        "extractor": extractor if share > 0 else None,
        "share": share,
        "units": len(extractions),
        "units_total": len(units),
        "chunks_seen": len({chunk for e in extractions for chunk in e.unit.chunks}),
        "chunks_total": len(ctx.table.chunks),
        "units_without_triples": sum(not e.triples for e in extractions),
        "units_retried": sum(len(e.replies) > 1 for e in extractions),
        "extraction": spending([reply for e in extractions for reply in e.replies], settings.workers),
        "summaries": spending(replies, settings.workers),
        "local_seconds": round(local, 2),
        "graph": graph.stats
        | {
            "communities": len(partition),
            "communities_over_10": sum(len(members) >= 10 for members in partition),
            "largest_community": len(partition[0]) if partition else 0,
        },
        "client_usage": {stage: asdict(usage) for stage, usage in ctx.llm.usage.items()} if share > 0 else {},
    }
    return Index(graph, communities, ledger)


def save_index(index: Index, path: Path) -> None:
    import pandas as pd

    path.mkdir(parents=True, exist_ok=True)
    graph = index.graph
    tables = {
        "entities": [asdict(entity) for entity in graph.entities],
        "relations": [asdict(relation) for relation in graph.relations],
        "mentions": [
            {"entity": entity, "chunk": chunk, "count": count}
            for (entity, chunk), count in graph.mentions.items()
        ],
        "communities": [asdict(community) for community in index.communities],
    }
    schemas = {"entities": Entity, "relations": Relation, "communities": Community}
    for name, rows in tables.items():
        columns = (
            [item.name for item in fields(schemas[name])] if name in schemas else ["entity", "chunk", "count"]
        )
        pd.DataFrame(rows, columns=columns).to_parquet(path / f"{name}.parquet", index=False)
    (path / "ledger.json").write_text(json.dumps(index.ledger, ensure_ascii=False, indent=2) + "\n")


def load_index(path: Path) -> Index:
    import pandas as pd

    ledger = json.loads((path / "ledger.json").read_text())
    rows = {
        name: pd.read_parquet(path / f"{name}.parquet").to_dict("records")
        for name in ("entities", "relations", "mentions", "communities")
    }
    graph = Graph(
        [Entity(**{**row, "aliases": list(row["aliases"])}) for row in rows["entities"]],
        [Relation(**{**row, "chunks": tuple(map(int, row["chunks"]))}) for row in rows["relations"]],
        {(row["entity"], row["chunk"]): row["count"] for row in rows["mentions"]},
        ledger["graph"],
    )
    communities = [
        Community(**{**row, "members": tuple(map(int, row["members"]))}) for row in rows["communities"]
    ]
    return Index(graph, communities, ledger)


def index_path(home: Path, variant: str, extractor: str) -> Path:
    return home / "index" / ("none" if share_of(variant) == 0 else f"{extractor}/{variant}")


def open_index(ctx: BuildContext, variant: str, extractor: str = MAIN_EXTRACTOR) -> Index:
    home = ctx.artifacts.parent / TASK
    path = index_path(home, variant, extractor)
    if not (path / "ledger.json").exists():
        owner = ctx if ctx.artifacts == home else replace(ctx, artifacts=home)
        save_index(build_index(owner, variant, extractor), path)
    return load_index(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Построить граф через LLM")
    parser.add_argument("variant", help="none, skeleton, full или доля окон, например 0.4")
    parser.add_argument("--extractor", choices=list(EXTRACTORS), default=MAIN_EXTRACTOR)
    parser.add_argument("--hours", type=float, default=4.0)
    parser.add_argument("--tokens", type=int, default=TOKEN_LIMIT)
    parser.add_argument("--summaries", type=int, default=SUMMARIES)
    args = parser.parse_args()
    articles = load_articles()
    home = ARTIFACTS_DIR / TASK
    ctx = BuildContext(articles, build_chunks(articles), home)
    index = build_index(ctx, args.variant, args.extractor, args.hours, args.tokens, args.summaries)
    save_index(index, index_path(home, args.variant, args.extractor))
    print(json.dumps(index.ledger, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
