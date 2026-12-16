import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from merge_splits import merge  # noqa: E402

TIMING = {"index_seconds": 1.0}


def summary(split, **params):
    return {"config": {"params": params, "split": split}, "index_cost": {}, "timing": TIMING}


def record(qid, value=None):
    row = {
        "qid": qid,
        "question_type": "t",
        "abstain": value is None,
        "latency_ms": 1.0,
        "tokens": {"x": 2.0},
    }
    return row if value is None else row | {"metrics": {"m": value}}


def test_average_is_taken_over_questions_of_both_splits():
    records = [record(1, 1.0), record(2, 0.0), record(0, 0.5), record(3)]
    merged = merge([summary("dev"), summary("test")], records, "all")
    assert merged["metrics"]["overall"] == {"m": 0.5}
    assert merged["questions"] == {"total": 4, "answerable": 3, "null": 1}
    assert merged["null_detection"]["recall"] == 1.0 and merged["config"]["split"] == "all"


def test_rejects_different_parameters_and_repeated_questions():
    with pytest.raises(ValueError):
        merge([summary("dev", k=1), summary("test", k=2)], [record(0, 1.0)], "all")
    with pytest.raises(ValueError):
        merge([summary("dev"), summary("test")], [record(0, 1.0), record(0, 1.0)], "all")
