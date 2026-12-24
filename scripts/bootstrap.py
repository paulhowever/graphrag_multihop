import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from mhrag.answer import is_correct
from mhrag.config import ARTIFACTS_DIR, RESULTS_DIR

SAMPLES = 10000
SEED = 42
AT10 = "evidence_recall@10"
B1000 = "evidence_recall@B1000"
PAIRS = [
    ("graph-nlp-test", AT10, "rerank-header=True-test", AT10),
    ("graph-nlp-test", AT10, "bm25-header=True-test", AT10),
    ("fusion-bm25-equal-dev", AT10, "graph-nlp-dev", AT10),
    ("fusion-dense-equal-dev", AT10, "graph-nlp-dev", AT10),
    ("fusion-both-equal-dev", AT10, "graph-nlp-dev", AT10),
    ("fusion-bm25-dev", AT10, "graph-nlp-dev", AT10),
    ("fusion-dense-dev", AT10, "graph-nlp-dev", AT10),
    ("fusion-both-dev", AT10, "graph-nlp-dev", AT10),
    ("fusion-graph-rerank-dev", AT10, "graph-nlp-dev", AT10),
    ("fusion-dense-rerank-dev", AT10, "graph-nlp-dev", AT10),
    ("fusion-graph-blend-dev", AT10, "graph-nlp-dev", AT10),
    ("fusion-dense-blend-dev", AT10, "graph-nlp-dev", AT10),
    ("fusion-bm25-equal-test", AT10, "graph-nlp-test", AT10),
    ("fusion-dense-test", AT10, "graph-nlp-test", AT10),
    ("fusion-graph-blend-test", AT10, "graph-nlp-test", AT10),
    ("fusion-final-test", B1000, "rerank-header=True-test", B1000),
    ("fusion-final-test", B1000, "rerank-header=True-test", AT10),
    ("fusion-final-test", B1000, "graph-nlp-test", B1000),
    ("fusion-final-test", B1000, "null-gate-compress-bm25-header=True-test", B1000),
    ("fusion-final-test", B1000, "null-gate-compress-rerank-weight=0.85-test", B1000),
    ("fusion-final-test", B1000, "null-gate-compress-rerank-weight=0.5-test", B1000),
    *[
        (f"graph-nlp-without-{part}-dev", AT10, "graph-nlp-dev", AT10)
        for part in ("clauses", "sources", "words", "coverage", "dates")
    ],
    ("graph-nlp-step6-bridge-dev", AT10, "graph-nlp-dev", AT10),
    ("graph-nlp-without-bridge-dev", AT10, "graph-nlp-dev", AT10),
    ("graph-nlp-ppr-only-dev", AT10, "bm25-header=True-dev", AT10),
    ("fusion-graph-compress-test", B1000, "graph-nlp-compress-test", B1000),
    ("graph-llm-test", AT10, "graph-llm-none-test", AT10),
    ("graph-llm-test", AT10, "graph-nlp-test", AT10),
    ("graph-llm-nopassage-dev", AT10, "graph-llm-none-nopassage-dev", AT10),
]

NEW_ANSWERS = "e2e-graph-B1000-reason-dev-150"
ANSWER_PAIRS = [
    (NEW_ANSWERS, "accuracy", "e2e-bm25-header-k10-plain-dev-150", "accuracy"),
    (NEW_ANSWERS, "accuracy", "e2e-graph-B1000-plain-dev-150", "accuracy"),
]


def find_dump(run: str) -> Path:
    found = sorted(ARTIFACTS_DIR.glob(f"*/runs/{run}.jsonl"), key=lambda path: path.stat().st_mtime)
    if not found:
        raise FileNotFoundError(f"нет выдачи прогона {run} в {ARTIFACTS_DIR}")
    return found[-1]


def read_metric(path: Path, metric: str) -> dict[int, float]:
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return {row["qid"]: row["metrics"][metric] for row in rows if "metrics" in row}


def read_answers(run: str) -> dict[int, float]:
    path = next(ARTIFACTS_DIR.glob(f"*/{run}.jsonl"), None)
    if path is None:
        raise FileNotFoundError(f"нет ответов прогона {run} в {ARTIFACTS_DIR}")
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return {row["qid"]: float(is_correct(row["answer"], row["gold"])) for row in rows}


def paired_answers(run: str, baseline: str) -> np.ndarray:
    ours, theirs = read_answers(run), read_answers(baseline)
    if ours.keys() != theirs.keys():
        raise ValueError(f"разные вопросы в {run} и {baseline}")
    return np.array([ours[qid] - theirs[qid] for qid in sorted(ours)])


def paired(left: Path, left_metric: str, right: Path, right_metric: str) -> np.ndarray:
    ours, theirs = read_metric(left, left_metric), read_metric(right, right_metric)
    if ours.keys() != theirs.keys():
        raise ValueError(f"разные вопросы в {left.name} и {right.name}")
    return np.array([ours[qid] - theirs[qid] for qid in sorted(ours)])


def interval(differences: Sequence[float], samples: int = SAMPLES, seed: int = SEED) -> tuple[float, float]:
    values = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(samples)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def main() -> None:
    rows = []
    for run, metric, baseline, baseline_metric in PAIRS + ANSWER_PAIRS:
        try:
            if metric == "accuracy":
                differences = paired_answers(run, baseline)
            else:
                differences = paired(find_dump(run), metric, find_dump(baseline), baseline_metric)
        except FileNotFoundError as error:
            print(error)
            continue
        low, high = interval(differences)
        rows.append(
            {
                "run": run,
                "metric": metric,
                "baseline": baseline,
                "baseline_metric": baseline_metric,
                "questions": len(differences),
                "difference": round(float(differences.mean()), 4),
                "low": round(low, 4),
                "high": round(high, 4),
            }
        )
        print(f"{run} {metric} - {baseline} {baseline_metric}")
        print(f"    {differences.mean():+.3f}, 95% от {low:+.3f} до {high:+.3f}")
    target = RESULTS_DIR / "fusion-bootstrap.json"
    target.write_text(json.dumps({"samples": SAMPLES, "seed": SEED, "pairs": rows}, indent=2) + "\n", "utf-8")
    print(target)


if __name__ == "__main__":
    main()
