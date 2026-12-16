import argparse
import json
from pathlib import Path

import numpy as np
from bootstrap import find_dump

from mhrag.config import RESULTS_DIR
from mhrag.metrics import null_detection
from mhrag.runner import aggregate


def merge(summaries: list[dict], records: list[dict], run: str) -> dict:
    configs = [{**summary["config"], "split": "all"} for summary in summaries]
    if configs[0] != configs[1]:
        raise ValueError("у прогонов dev и test разные параметры")
    if len({record["qid"] for record in records}) != len(records):
        raise ValueError("вопросы dev и test пересекаются")
    records = sorted(records, key=lambda record: record["qid"])
    is_null = ["metrics" not in record for record in records]
    detection = null_detection(is_null, [record["abstain"] for record in records])
    latency = [record["latency_ms"] for record in records]
    return {
        "run": run,
        "config": configs[0],
        "questions": {"total": len(records), "answerable": len(records) - sum(is_null), "null": sum(is_null)},
        "metrics": aggregate([(r["question_type"], r["metrics"]) for r in records if "metrics" in r]),
        "null_detection": {name: round(value, 4) for name, value in detection.items()},
        "tokens": aggregate([(r["question_type"], r["tokens"]) for r in records]),
        "index_cost": summaries[0]["index_cost"],
        "timing": {
            "index_seconds": summaries[0]["timing"]["index_seconds"],
            "latency_ms_mean": round(float(np.mean(latency)), 1),
            "latency_ms_p50": round(float(np.percentile(latency, 50)), 1),
            "latency_ms_p95": round(float(np.percentile(latency, 95)), 1),
        },
    }


def read_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(description="сводка по всем вопросам из готовых прогонов dev и test")
    parser.add_argument("run", help="имя прогона без сплита, например rerank-header=True")
    parser.add_argument("--out", required=True, help="имя новой сводки")
    args = parser.parse_args()
    runs = [f"{args.run}-{split}" for split in ("dev", "test")]
    summaries = [json.loads((RESULTS_DIR / f"{run}.json").read_text(encoding="utf-8")) for run in runs]
    records = [record for run in runs for record in read_records(find_dump(run))]
    target = RESULTS_DIR / f"{args.out}.json"
    merged = merge(summaries, records, args.out)
    target.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
