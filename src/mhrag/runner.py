import json
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mhrag.config import BUDGETS, DEPTH, KS
from mhrag.data import Question
from mhrag.metrics import null_detection, score_retrieval
from mhrag.protocol import Item, Retriever
from mhrag.tokens import usage_at


@dataclass(frozen=True)
class Evaluation:
    summary: dict
    records: list[dict]


def mean_rows(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    return {name: round(float(np.mean([row[name] for row in rows])), 4) for name in rows[0]} if rows else {}


def aggregate(rows: Sequence[tuple[str, dict[str, float]]]) -> dict:
    groups = defaultdict(list)
    for question_type, row in rows:
        groups[question_type].append(row)
    return {
        "overall": mean_rows([row for _, row in rows]),
        "by_type": {name: mean_rows(groups[name]) for name in sorted(groups)},
    }


def describe_item(item: Item) -> dict:
    described = {"doc_id": item.doc_id, "chunk_id": item.chunk_id, "score": float(item.score)}
    return described if item.chunk_id else described | {"text": item.text}


def evaluate(
    retriever: Retriever,
    questions: Sequence[Question],
    depth: int = DEPTH,
    ks: Sequence[int] = KS,
    budgets: Sequence[int] = BUDGETS,
) -> Evaluation:
    if depth < max(ks):
        raise ValueError(f"depth={depth} меньше наибольшего k={max(ks)}")
    records = []
    for question in questions:
        started = time.perf_counter()
        result = retriever.retrieve(question.query, depth)
        latency = (time.perf_counter() - started) * 1000
        if len(result.items) > depth:
            raise ValueError(f"retrieve вернул {len(result.items)} элементов при k={depth}")
        record = {
            "qid": question.qid,
            "question_type": question.question_type,
            "abstain": bool(result.abstain),
            "latency_ms": round(latency, 3),
            "tokens": usage_at(result, ks, budgets),
            "items": [describe_item(item) for item in result.items],
        }
        if not question.is_null:
            facts = [evidence.fact for evidence in question.evidence]
            docs = [evidence.doc_id for evidence in question.evidence]
            record["metrics"] = score_retrieval(result, facts, docs, ks, budgets)
        records.append(record)
    return Evaluation(summarize(retriever, questions, records), records)


def summarize(retriever: Retriever, questions: Sequence[Question], records: Sequence[dict]) -> dict:
    is_null = [question.is_null for question in questions]
    detection = null_detection(is_null, [record["abstain"] for record in records])
    latency = [record["latency_ms"] for record in records]
    cost = retriever.index_cost
    return {
        "questions": {
            "total": len(questions),
            "answerable": len(questions) - sum(is_null),
            "null": sum(is_null),
        },
        "metrics": aggregate([(r["question_type"], r["metrics"]) for r in records if "metrics" in r]),
        "null_detection": {name: round(value, 4) for name, value in detection.items()},
        "tokens": aggregate([(r["question_type"], r["tokens"]) for r in records]),
        "index_cost": {
            "index_llm_prompt_tokens": cost.llm_prompt_tokens,
            "index_llm_completion_tokens": cost.llm_completion_tokens,
            "index_embedding_tokens": cost.embedding_tokens,
        },
        "timing": {
            "index_seconds": round(cost.seconds, 2),
            "latency_ms_mean": round(float(np.mean(latency)), 1),
            "latency_ms_p50": round(float(np.percentile(latency, 50)), 1),
            "latency_ms_p95": round(float(np.percentile(latency, 95)), 1),
        },
    }


def run_name(retriever: str, split: str, params: dict) -> str:
    parts = [f"{name}={params[name]}" for name in sorted(params)]
    return "-".join([retriever, *parts, split]).replace("/", "_")


def save_run(result: Evaluation, run: str, config: dict, results_dir: Path, artifacts_dir: Path) -> Path:
    summary_path = results_dir / f"{run}.json"
    dump_path = artifacts_dir / "runs" / f"{run}.jsonl"
    for path in (summary_path, dump_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    summary = {"run": run, "config": config, **result.summary}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = (json.dumps(record, ensure_ascii=False) for record in result.records)
    dump_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def markdown_table(paths: Iterable[Path], columns: Sequence[str]) -> str:
    lines = [f"| run | {' | '.join(columns)} |", "|---|" + "---:|" * len(columns)]
    for path in paths:
        summary = json.loads(Path(path).read_text(encoding="utf-8"))
        metrics, tokens = summary["metrics"]["overall"], summary["tokens"]["overall"]
        cells = [f"{metrics[c]:.3f}" if c in metrics else f"{tokens[c]:.0f}" for c in columns]
        lines.append(f"| {summary['run']} | {' | '.join(cells)} |")
    return "\n".join(lines)
