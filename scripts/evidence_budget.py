import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bootstrap import SAMPLES, SEED, find_dump, interval, paired_answers  # noqa: E402

from mhrag.config import RESULTS_DIR  # noqa: E402

CONTROL = "fusion-final-{split}"
CHANGE = "budget-source-0.02-{split}"
METRICS = ("evidence_recall@B500", "evidence_recall@B1000", "evidence_recall@B2000")
ANSWER_PAIRS = [
    ("e2e-graph-spread-B1000-reason-dev-150", "e2e-graph-B1000-reason-dev-150"),
    ("e2e-graph-spread-B1000-reason-test-300", "e2e-graph-B1000-reason-test-300"),
]


def read_rows(run: str) -> dict[int, dict]:
    rows = map(json.loads, find_dump(run).read_text(encoding="utf-8").splitlines())
    return {row["qid"]: row for row in rows if "metrics" in row}


def describe(differences: np.ndarray) -> dict:
    low, high = interval(differences)
    return {
        "questions": len(differences),
        "difference": round(float(differences.mean()), 4),
        "low": round(low, 4),
        "high": round(high, 4),
        "better": int((differences > 0).sum()),
        "worse": int((differences < 0).sum()),
        "same": int((differences == 0).sum()),
    }


def compare(split: str) -> dict:
    ours, theirs = read_rows(CHANGE.format(split=split)), read_rows(CONTROL.format(split=split))
    if ours.keys() != theirs.keys():
        raise ValueError(f"разные вопросы на {split}")
    qids = sorted(ours)
    result = {"run": CHANGE.format(split=split), "baseline": CONTROL.format(split=split), "metrics": {}}
    for metric in METRICS:
        differences = np.array([ours[q]["metrics"][metric] - theirs[q]["metrics"][metric] for q in qids])
        by_type = defaultdict(list)
        for qid, difference in zip(qids, differences, strict=True):
            by_type[ours[qid]["question_type"]].append(difference)
        result["metrics"][metric] = {
            "overall": describe(differences),
            "by_type": {name: describe(np.array(values)) for name, values in sorted(by_type.items())},
        }
    return result


def answers() -> list[dict]:
    rows = []
    for run, baseline in ANSWER_PAIRS:
        try:
            differences = paired_answers(run, baseline)
        except (FileNotFoundError, ValueError) as error:
            print(error)
            continue
        rows.append({"run": run, "baseline": baseline, **describe(differences)})
    return rows


def span(row: dict) -> str:
    return f"{row['difference']:+.4f} [{row['low']:+.4f}, {row['high']:+.4f}]"


def main() -> None:
    recall = [compare("dev"), compare("test")]
    report = {"samples": SAMPLES, "seed": SEED, "recall": recall, "answers": answers()}
    for block in report["recall"]:
        for metric, values in block["metrics"].items():
            row = values["overall"]
            print(f"{block['run']} {metric}: {span(row)}")
    for row in report["answers"]:
        print(f"{row['run']} accuracy: {span(row)}")
    target = RESULTS_DIR / "evidence-budget-bootstrap.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(target)


if __name__ == "__main__":
    main()
