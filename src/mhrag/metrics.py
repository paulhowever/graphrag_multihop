from collections.abc import Sequence

from mhrag.protocol import Retrieval
from mhrag.tokens import visible_texts


def normalize(text: str) -> str:
    return " ".join(text.split())


def covered_facts(texts: Sequence[str], facts: Sequence[str]) -> list[set[int]]:
    needles = [normalize(fact) for fact in facts]
    haystacks = [normalize(text) for text in texts]
    return [{i for i, needle in enumerate(needles) if needle in text} for text in haystacks]


def score_retrieval(
    result: Retrieval,
    facts: Sequence[str],
    gold_docs: Sequence[int],
    ks: Sequence[int],
    budgets: Sequence[int],
) -> dict[str, float]:
    items = [] if result.abstain else result.items
    covered = covered_facts([item.text for item in items], facts)
    gold = set(gold_docs)
    scores = {}
    for k in ks:
        top = covered[:k]
        ranks = [rank for rank, found in enumerate(top, start=1) if found]
        recall = len(set().union(*top)) / len(facts)
        precision_sum = sum(count / rank for count, rank in enumerate(ranks, start=1))
        scores[f"evidence_recall@{k}"] = recall
        scores[f"full_recall@{k}"] = float(recall == 1.0)
        scores[f"hits@{k}"] = float(bool(ranks))
        scores[f"mrr@{k}"] = 1 / ranks[0] if ranks else 0.0
        scores[f"map@{k}"] = precision_sum / max(min(len(facts), k), len(ranks))
        scores[f"doc_recall@{k}"] = len(gold & {item.doc_id for item in items[:k]}) / len(gold)
    for budget in budgets:
        found = set().union(*covered_facts(visible_texts(items, budget), facts))
        scores[f"evidence_recall@B{budget}"] = len(found) / len(facts)
    return scores


def ratio(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def null_detection(is_null: Sequence[bool], abstained: Sequence[bool]) -> dict[str, float]:
    caught = sum(n and a for n, a in zip(is_null, abstained, strict=True))
    false_abstains = sum(abstained) - caught
    precision = ratio(caught, sum(abstained))
    recall = ratio(caught, sum(is_null))
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if caught else 0.0,
        "false_abstain_rate": ratio(false_abstains, len(is_null) - sum(is_null)),
    }
