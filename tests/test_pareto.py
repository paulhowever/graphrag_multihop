import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from pareto import Point, family, front, load_runs, quality_points  # noqa: E402


def points(*pairs):
    return [Point(str(n), "@10", x, y) for n, (x, y) in enumerate(pairs)]


def test_front_drops_dominated_points():
    found = front(points((100, 0.2), (200, 0.5), (300, 0.4), (400, 0.7), (500, 0.7)))
    assert [(p.x, p.y) for p in found] == [(100, 0.2), (200, 0.5), (400, 0.7)]


def test_front_keeps_best_of_equal_cost():
    assert [p.y for p in front(points((100, 0.2), (100, 0.6), (100, 0.3)))] == [0.6]


def test_front_ignores_input_order():
    data = points((400, 0.7), (100, 0.2), (200, 0.5))
    assert front(data) == front(list(reversed(data)))


def test_front_of_nothing_is_empty():
    assert front([]) == []


def summary(retriever, params, split="test"):
    metrics = {"evidence_recall@4": 0.4, "evidence_recall@10": 0.6, "evidence_recall@B250": 0.2}
    tokens = {"query_tokens@4": 900.0, "query_tokens@10": 2300.0, "query_tokens@B250": 250.0}
    return {
        "run": "x",
        "config": {"retriever": retriever, "params": params, "split": split},
        "metrics": {"overall": metrics},
        "tokens": {"overall": tokens},
    }


@pytest.mark.parametrize(
    "retriever,params,expected",
    [
        ("bm25", {}, "baseline"),
        ("graph-nlp", {}, "graph"),
        ("fusion", {"parts": "graph-nlp,dense"}, "graph"),
        ("null-gate", {"base": "compress", "base.base": "graph-nlp"}, "compressed"),
        ("compress", {"base": "bm25"}, "baseline"),
        ("fusion", {"parts": "graph-nlp,graph-llm"}, "llm"),
        ("graph-llm", {}, "llm"),
        ("graph-llm", {"variant": "none"}, "graph"),
    ],
)
def test_family_follows_config(retriever, params, expected):
    assert family(summary(retriever, params)) == expected


def test_new_summary_is_picked_up_without_code_changes(tmp_path):
    (tmp_path / "graph-llm-test.json").write_text(json.dumps(summary("graph-llm", {})), "utf-8")
    (tmp_path / "graph-llm-dev.json").write_text(json.dumps(summary("graph-llm", {}, "dev")), "utf-8")
    (tmp_path / "fusion-bootstrap.json").write_text(json.dumps({"pairs": []}), "utf-8")
    runs = load_runs(tmp_path, "test")
    assert list(runs) == ["graph-llm-test"]
    assert [(p.x, p.y) for p in quality_points(runs)] == [(250.0, 0.2), (900.0, 0.4), (2300.0, 0.6)]
