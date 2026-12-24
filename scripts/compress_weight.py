import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bootstrap import find_dump  # noqa: E402

from mhrag.chunking import build_chunks  # noqa: E402
from mhrag.config import ARTIFACTS_DIR, BUDGETS, CHUNK_OVERLAP, CHUNK_SIZE, KS, RESULTS_DIR  # noqa: E402
from mhrag.data import load_articles, load_questions  # noqa: E402
from mhrag.protocol import IndexCost, Item, Retrieval  # noqa: E402
from mhrag.registry import BuildContext  # noqa: E402
from mhrag.retrievers.compress import Compressor, LexicalScorer  # noqa: E402
from mhrag.retrievers.null_gate import NullGate  # noqa: E402
from mhrag.runner import evaluate  # noqa: E402
from mhrag.split import select  # noqa: E402

DEPTH = 300
WEIGHTS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0)
EARLIER = {"bm25-header=True-dev": 0.85, "rerank-header=True-dev": None, "graph-nlp-dev": 0.5}
CLOSE = 0.005
METRIC = "evidence_recall@B1000"
TARGET = RESULTS_DIR / "compress-weight-dev.json"


class Replay:
    """Отдаёт сохранённую выдачу поисковика, чтобы перебор весов не считал её заново."""

    index_cost = IndexCost()

    def __init__(self, dump: Path, queries: dict[int, str]):
        self.items = {}
        for line in dump.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            items = [Item("", item["doc_id"], item["score"], item["chunk_id"]) for item in row["items"]]
            self.items[queries[row["qid"]]] = items

    def retrieve(self, query: str, k: int) -> Retrieval:
        return Retrieval(self.items[query][:k])


def choose(recall: dict[str, float], earlier: float | None) -> float:
    best = max(recall, key=lambda weight: (recall[weight], -float(weight)))
    if earlier is not None and recall[best] - recall[str(earlier)] <= CLOSE:
        return earlier
    return float(best)


def main() -> None:
    articles = load_articles()
    table = build_chunks(articles, CHUNK_SIZE, CHUNK_OVERLAP)
    ctx = BuildContext(articles, table, ARTIFACTS_DIR / "fusion-report")
    questions = select(load_questions(), "dev")
    queries = {question.qid: question.query for question in questions}
    scorer = LexicalScorer(ctx, header=True)
    rows = []
    for base, earlier in EARLIER.items():
        replay = Replay(find_dump(base), queries)
        recall = {}
        for weight in WEIGHTS:
            chain = NullGate(ctx, Compressor(ctx, replay, scorer, weight=weight))
            summary = evaluate(chain, questions, DEPTH, KS, BUDGETS).summary
            recall[str(weight)] = summary["metrics"]["overall"][METRIC]
            print(f"{base} {weight}: {recall[str(weight)]:.4f}", flush=True)
        chosen = choose(recall, earlier)
        rows.append({"base": base, "recall": recall, "earlier_weight": earlier, "chosen_weight": chosen})
    report = {"split": "dev", "metric": METRIC, "chain": "null-gate → compress → base", "bases": rows}
    TARGET.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(TARGET)


if __name__ == "__main__":
    main()
