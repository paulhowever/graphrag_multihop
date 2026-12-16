import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from live_demo import summarize_sample, within  # noqa: E402


def test_result_is_returned_in_time():
    assert within(5, lambda: "ok") == "ok"


def test_hanging_call_is_abandoned():
    started = time.perf_counter()
    with pytest.raises(TimeoutError):
        within(0.1, lambda: time.sleep(3))
    assert time.perf_counter() - started < 1


def test_error_of_the_call_is_passed_on():
    def broken():
        raise ConnectionError("нет связи")

    with pytest.raises(ConnectionError):
        within(5, broken)


def test_sample_summary_counts_types_and_tokens():
    row = {"abstain": False, "retrieval_llm_tokens": 0, "context_tokens": 5}
    rows = [
        {**row, "question_type": "a", "answer": "Yes", "gold": "Yes"},
        {**row, "question_type": "b", "answer": "Insufficient information", "gold": "no"},
    ]
    for number, item in enumerate(rows):
        item |= {"answer_prompt_tokens": 10 * (number + 1), "answer_completion_tokens": 1}
    summary = summarize_sample(rows)
    assert summary["overall"]["accuracy"] == 0.5 and summary["overall"]["total_tokens"] == 16.0
    assert summary["by_type"]["a"]["accuracy"] == 1.0 and summary["by_type"]["b"]["insufficient"] == 1
