import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from bootstrap import interval, paired  # noqa: E402


def dump(path, values):
    rows = [{"qid": qid, "metrics": {"m": value}} for qid, value in values.items()]
    path.write_text("\n".join(map(json.dumps, [*rows, {"qid": 99}])), encoding="utf-8")


def test_pairs_by_question_and_skips_null(tmp_path):
    dump(tmp_path / "a.jsonl", {1: 1.0, 2: 0.5})
    dump(tmp_path / "b.jsonl", {2: 0.5, 1: 0.0})
    assert paired(tmp_path / "a.jsonl", "m", tmp_path / "b.jsonl", "m").tolist() == [1.0, 0.0]


def test_rejects_different_question_sets(tmp_path):
    dump(tmp_path / "a.jsonl", {1: 1.0})
    dump(tmp_path / "b.jsonl", {2: 1.0})
    with pytest.raises(ValueError):
        paired(tmp_path / "a.jsonl", "m", tmp_path / "b.jsonl", "m")


def test_interval_is_reproducible_and_contains_mean():
    differences = [0.0, 1.0] * 50
    low, high = interval(differences)
    assert (low, high) == interval(differences)
    assert low < 0.5 < high
    assert interval([0.2] * 10) == pytest.approx((0.2, 0.2))
