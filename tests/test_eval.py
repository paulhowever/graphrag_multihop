import json

import pytest

from mhrag.chunking import build_chunks
from mhrag.protocol import IndexCost, Item, Retrieval
from mhrag.registry import BuildContext, build_retriever, register, retriever_names
from mhrag.runner import evaluate, markdown_table, run_name, save_run


class Oracle:
    index_cost = IndexCost(llm_prompt_tokens=11, llm_completion_tokens=3, embedding_tokens=5, seconds=1.5)

    def __init__(self, articles, abstain_on=(), llm_tokens=0):
        self.articles, self.abstain_on, self.llm_tokens = articles, abstain_on, llm_tokens

    def retrieve(self, query, k):
        items = [Item(text=a.body, doc_id=a.doc_id, score=-a.doc_id) for a in self.articles][:k]
        abstain = any(word in query for word in self.abstain_on)
        return Retrieval(items=items, retrieval_llm_tokens=self.llm_tokens, abstain=abstain)


def test_summary_separates_null_questions_from_retrieval_metrics(articles, questions):
    result = evaluate(Oracle(articles, abstain_on=("Omega",), llm_tokens=10), questions, depth=10)
    summary = result.summary
    assert summary["questions"] == {"total": 2, "answerable": 1, "null": 1}
    assert summary["metrics"]["overall"]["evidence_recall@10"] == 1.0
    assert set(summary["metrics"]["by_type"]) == {"inference_query"}
    assert summary["null_detection"]["f1"] == 1.0


def test_mean_tokens_cover_all_questions_including_null(articles, questions):
    result = evaluate(Oracle(articles, abstain_on=("Omega",), llm_tokens=10), questions, depth=10)
    tokens = result.summary["tokens"]
    answerable = tokens["by_type"]["inference_query"]["query_tokens@10"]
    assert tokens["by_type"]["null_query"]["query_tokens@10"] == 10
    assert tokens["overall"]["query_tokens@10"] == pytest.approx((answerable + 10) / 2)


def test_false_abstain_lowers_recall(articles, questions):
    result = evaluate(Oracle(articles, abstain_on=("Beta",)), questions, depth=10)
    assert result.summary["metrics"]["overall"]["evidence_recall@10"] == 0.0
    assert result.summary["null_detection"]["false_abstain_rate"] == 1.0


def test_index_cost_is_reported(articles, questions):
    cost = evaluate(Oracle(articles), questions, depth=10).summary["index_cost"]
    assert cost["index_llm_prompt_tokens"] == 11
    assert cost["index_llm_completion_tokens"] == 3
    assert cost["index_embedding_tokens"] == 5


def test_per_query_records_are_json_serialisable(articles, questions):
    records = evaluate(Oracle(articles), questions, depth=10).records
    assert [r["qid"] for r in records] == [0, 1]
    assert records[0]["items"][0]["doc_id"] == 0
    assert "metrics" not in records[1]
    json.dumps(records)


def test_too_many_items_is_an_error(articles, questions):
    class Greedy(Oracle):
        def retrieve(self, query, k):
            return super().retrieve(query, 100)

    with pytest.raises(ValueError, match="retrieve"):
        evaluate(Greedy(articles), questions, depth=2, ks=(1, 2))


def test_depth_below_largest_k_is_an_error(articles, questions):
    with pytest.raises(ValueError, match="depth"):
        evaluate(Oracle(articles), questions, depth=4)


def test_registered_retriever_is_built_with_params(articles, tmp_path):
    @register("toy-oracle")
    def build(ctx, llm_tokens=0):
        return Oracle(ctx.articles, llm_tokens=llm_tokens)

    ctx = BuildContext(articles=articles, table=build_chunks(articles), artifacts=tmp_path)
    assert build_retriever("toy-oracle", ctx, {"llm_tokens": 4}).llm_tokens == 4
    with pytest.raises(KeyError, match="toy-oracle"):
        build_retriever("missing", ctx, {})
    with pytest.raises(ValueError, match="toy-oracle"):
        register("toy-oracle")(build)


def test_baselines_are_discovered():
    assert {"bm25", "dense", "hybrid", "rerank"} <= set(retriever_names())


def test_run_name_contains_params():
    assert run_name("bm25", "dev", {}) == "bm25-dev"
    assert run_name("bm25", "dev", {"k1": 0.9, "b": 1}) == "bm25-b=1-k1=0.9-dev"


def test_save_run_writes_summary_and_per_query_dump(articles, questions, tmp_path):
    result = evaluate(Oracle(articles), questions, depth=10)
    save_run(result, "oracle-dev", {"retriever": "oracle"}, tmp_path / "results", tmp_path / "artifacts")
    summary = json.loads((tmp_path / "results" / "oracle-dev.json").read_text())
    assert summary["run"] == "oracle-dev"
    assert summary["config"]["retriever"] == "oracle"
    assert "metrics" in summary and "timing" in summary
    lines = (tmp_path / "artifacts" / "runs" / "oracle-dev.jsonl").read_text().splitlines()
    assert len(lines) == len(questions)


def test_markdown_table_has_requested_columns(articles, questions, tmp_path):
    result = evaluate(Oracle(articles), questions, depth=10)
    save_run(result, "oracle-dev", {}, tmp_path, tmp_path)
    table = markdown_table([tmp_path / "oracle-dev.json"], ["evidence_recall@10", "query_tokens@4"])
    assert table.splitlines()[0] == "| run | evidence_recall@10 | query_tokens@4 |"
    assert table.splitlines()[2].startswith("| oracle-dev | 1.000 | ")
