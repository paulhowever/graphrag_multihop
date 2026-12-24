import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_report import Values  # noqa: E402

from mhrag.cli import TABLE_COLUMNS  # noqa: E402

README = (ROOT / "README.md").read_text("utf-8")
FIRST_SCREEN, QUICK_START = README.split("## Запуск\n")
QUICK_START = QUICK_START.split("## Как воспроизвести отчёт")[0]
VALUES = Values()
B1000 = "evidence_recall@B1000"
GRAPH = "fusion-final-test"
BM25 = "null-gate-compress-bm25-header=True-test"
RERANK = "null-gate-compress-rerank-weight=0.85-test"
SPREAD = "budget-source-0.02-test"
PLAIN_RERANK = "rerank-header=True-test"
EQUAL_ROWS = {"BM25": BM25, "гибрид с кросс-энкодером": RERANK, "граф": GRAPH}
TABLE_ROWS = {
    "BM25 с заголовком, 10 чанков": ("bm25-header=True-test", "@10"),
    "гибрид с кросс-энкодером (`rerank`), 10 чанков": (PLAIN_RERANK, "@10"),
    "граф (`graph-nlp`), 10 чанков": ("graph-nlp-test", "@10"),
    "граф со связями от LLM (`graph-llm`), 10 чанков": ("graph-llm-test", "@10"),
    "`rerank`, до 1000 токенов": (PLAIN_RERANK, "@B1000"),
    "граф (`graph-nlp`), до 1000 токенов": ("graph-nlp-test", "@B1000"),
}


def cells(label: str) -> list[str]:
    rows = [line for line in FIRST_SCREEN.replace("**", "").splitlines() if line.startswith(f"| {label} |")]
    assert len(rows) == 1, label
    return [cell.strip() for cell in rows[0].strip("|").split("|")][1:]


def points(value: float, digits: int = 1, sign: str = "") -> str:
    return f"{100 * value:{sign}.{digits}f}".replace("-", "−").replace(".", ",")


def gap(baseline: str, digits: int = 1) -> tuple[str, str, str]:
    row = VALUES.pair(GRAPH, B1000, baseline, B1000)
    return tuple(points(row[name], digits, "+") for name in ("difference", "low", "high"))


def spread_gap() -> tuple[str, str, str]:
    report = json.loads((ROOT / "results" / "evidence-budget-bootstrap.json").read_text("utf-8"))
    block = next(row for row in report["recall"] if row["run"] == SPREAD and row["baseline"] == GRAPH)
    row = block["metrics"][B1000]["overall"]
    return tuple(points(row[name], 1, "+") for name in ("difference", "low", "high"))


@pytest.mark.parametrize("label", EQUAL_ROWS)
def test_equal_comparison_row(label):
    run = EQUAL_ROWS[label]
    summary = VALUES.load(run)
    weight = summary["config"]["params"].get("base.weight", 0.85)
    recall, tokens, shown_weight, difference = cells(label)
    assert recall == f"{VALUES.find(run, B1000):.3f}"
    assert tokens == f"{VALUES.find(run, 'query_tokens@B1000'):.0f}"
    assert shown_weight == str(weight)
    expected = "—" if run == GRAPH else "{} [{}; {}]".format(*gap(run))
    assert difference == expected


def test_equal_runs_differ_only_in_base_and_its_weight():
    chosen = {
        row["base"].removesuffix("-dev"): row["chosen_weight"]
        for row in VALUES.load("compress-weight-dev")["bases"]
    }
    names = {"bm25": "bm25-header=True", "rerank": "rerank-header=True", "graph-nlp": "graph-nlp"}
    seen = []
    for run in EQUAL_ROWS.values():
        summary = VALUES.load(run)
        config = summary["config"]
        params = dict(config["params"])
        base = params.pop("base.base")
        assert params.pop("base.weight", 0.85) == chosen[names[base]]
        assert params.pop("base.base.header", base == "graph-nlp")
        shared = {key: config[key] for key in ("retriever", "split", "depth", "budgets", "chunk_size")}
        seen.append((params, shared, summary["questions"], summary["null_detection"]))
    assert seen[0] == seen[1] == seen[2]


@pytest.mark.parametrize("label", TABLE_ROWS)
def test_table_row(label):
    run, level = TABLE_ROWS[label]
    summary = VALUES.load(run)
    cost = summary["index_cost"]
    recall, tokens, index, latency = cells(label)
    assert recall == f"{VALUES.find(run, 'evidence_recall' + level):.3f}"
    assert tokens == f"{VALUES.find(run, 'query_tokens' + level):.0f}"
    assert index == str(cost["index_llm_prompt_tokens"] + cost["index_llm_completion_tokens"])
    p50 = summary["timing"]["latency_ms_p50"]
    assert latency == (f"{p50:.0f}" if p50 >= 1 else f"{p50:.1f}")


def test_every_decimal_on_first_screen_has_a_source():
    allowed = set()
    for run in (GRAPH, BM25, RERANK, SPREAD, PLAIN_RERANK):
        value = VALUES.find(run, B1000)
        allowed |= {f"{value:.3f}", points(value)}
    for run, level in TABLE_ROWS.values():
        allowed |= {f"{VALUES.find(run, 'evidence_recall' + level):.3f}"}
        allowed |= {f"{VALUES.load(run)['timing']['latency_ms_p50']:.1f}"}
    for row in (gap(BM25), gap(RERANK), gap(PLAIN_RERANK), spread_gap()):
        allowed |= {number.lstrip("+−") for number in row}
    for row in VALUES.load("compress-weight-dev")["bases"]:
        allowed.add(str(row["chosen_weight"]))
    for run in ("e2e-graph-B1000-plain-dev-150", "e2e-graph-B1000-reason-dev-150"):
        allowed.add(points(VALUES.load(run)["overall"]["accuracy"]))
    shown = set(re.findall(r"\d+[.,]\d+", re.sub(r"\]\([^)]*\)", "]", FIRST_SCREEN)))
    assert shown <= allowed, sorted(shown - allowed)


def test_quick_start_promises_what_the_command_prints():
    run = "fusion-final-dev"
    config = VALUES.load(run)["config"]
    command = QUICK_START.split("uv run mhrag eval")[1].split("--run")[0]
    asked = dict(re.findall(r"--param (\S+?)=(\S+)", command))
    assert asked == {name: str(value) for name, value in config["params"].items()}
    assert f"--retriever {config['retriever']} " in command
    assert f"--split {config['split']} " in command
    assert f"--depth {config['depth']} " in command
    assert f"`{B1000}` = {VALUES.find(run, B1000):.3f}" in QUICK_START
    assert f"`query_tokens@B1000` = {VALUES.find(run, 'query_tokens@B1000'):.0f}" in QUICK_START
    assert TABLE_COLUMNS.split(",")[:2] == [B1000, "query_tokens@B1000"]
