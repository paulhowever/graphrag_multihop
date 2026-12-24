import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from compress_weight import TARGET, Replay, choose  # noqa: E402

RESULTS = TARGET.parent
RUNS = {
    ("bm25-header=True-dev", "0.85"): "null-gate-compress-bm25-header=True-dev",
    ("rerank-header=True-dev", "0.5"): "null-gate-compress-rerank-weight=0.5-dev",
    ("rerank-header=True-dev", "0.85"): "null-gate-compress-rerank-weight=0.85-dev",
    ("graph-nlp-dev", "0.5"): "fusion-final-dev",
}


def test_replay_returns_stored_ranking(tmp_path):
    items = [{"doc_id": 1, "chunk_id": f"1-{n}", "score": 1.0 - n} for n in range(3)]
    dump = tmp_path / "run.jsonl"
    dump.write_text(json.dumps({"qid": 7, "items": items}), encoding="utf-8")
    result = Replay(dump, {7: "who?"}).retrieve("who?", 2)
    assert [item.chunk_id for item in result.items] == ["1-0", "1-1"]
    assert not result.abstain


def test_earlier_weight_stays_only_when_close_to_best():
    recall = {"0.3": 0.500, "0.5": 0.600, "0.7": 0.604}
    assert choose(recall, 0.5) == 0.5
    assert choose(recall, 0.3) == 0.7
    assert choose(recall, None) == 0.7


def test_sweep_agrees_with_full_runs():
    recall = {row["base"]: row["recall"] for row in json.loads(TARGET.read_text("utf-8"))["bases"]}
    for (base, weight), run in RUNS.items():
        summary = json.loads((RESULTS / f"{run}.json").read_text("utf-8"))
        assert summary["metrics"]["overall"]["evidence_recall@B1000"] == recall[base][weight], run
