import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_report import TEMPLATE, Values, render  # noqa: E402

QUOTED = ROOT / "report" / "quoted_numbers.json"


def test_value_is_taken_from_summary(tmp_path):
    summary = {
        "metrics": {
            "overall": {"evidence_recall@10": 0.72345},
            "by_type": {"temporal_query": {"hits@4": 0.5}},
        },
        "tokens": {"overall": {"query_tokens@10": 2309.08}},
    }
    (tmp_path / "a-test.json").write_text(json.dumps(summary), "utf-8")
    values = Values(tmp_path)
    assert render("{{a-test|evidence_recall@10}}", values) == "0.723"
    assert render("{{a-test|query_tokens@10|0}}", values) == "2309"
    assert render("{{a-test|temporal:hits@4|2}}", values) == "0.50"


def test_sum_of_values_and_digits_of_interval(tmp_path):
    (tmp_path / "a-test.json").write_text(json.dumps({"cost": {"left": 2, "right": 3}}), "utf-8")
    row = {"run": "a", "metric": "m", "baseline": "b", "baseline_metric": "m"}
    row |= {"difference": 0.0015, "low": -0.0028, "high": 0.0056}
    (tmp_path / "fusion-bootstrap.json").write_text(json.dumps({"pairs": [row]}), "utf-8")
    values = Values(tmp_path)
    assert render("{{a-test|cost/left+cost/right|0}}", values) == "5"
    assert render("{{pair|a|m|b|m|4}}", values) == "+0.0015 (от −0.0028 до +0.0056)"


def test_unknown_value_stops_the_build(tmp_path):
    (tmp_path / "a-test.json").write_text(json.dumps({"metrics": {"overall": {}}}), "utf-8")
    with pytest.raises(KeyError):
        render("{{a-test|evidence_recall@10}}", Values(tmp_path))


def test_report_is_up_to_date_with_results():
    expected = render(TEMPLATE.read_text("utf-8"), Values())
    assert (ROOT / "report" / "report.html").read_text("utf-8") == expected


def test_typed_decimals_are_listed_with_their_source():
    body = TEMPLATE.read_text("utf-8").split("</style>")[1]
    text = re.sub(r"<[^>]+>", " ", re.sub(r"\{\{[^}]+\}\}", " ", body))
    typed = set(re.findall(r"\d+\.\d+", text))
    listed = json.loads(QUOTED.read_text("utf-8"))
    assert typed <= listed.keys(), sorted(typed - listed.keys())
