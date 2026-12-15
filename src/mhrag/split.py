import json
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from mhrag.config import SPLIT_FILE
from mhrag.data import Question

SEED = 42
DEV_SHARE = 0.2
SPLITS = ("dev", "test", "all")


def make_split(questions: Sequence[Question], seed: int = SEED) -> dict:
    groups = defaultdict(list)
    for question in questions:
        groups[question.question_type].append(question.qid)
    rng = random.Random(seed)
    dev = []
    for name in sorted(groups):
        dev += rng.sample(sorted(groups[name]), round(len(groups[name]) * DEV_SHARE))
    chosen = set(dev)
    test = [q.qid for q in questions if q.qid not in chosen]
    return {"seed": seed, "dev": sorted(dev), "test": sorted(test)}


def load_split(path: Path = SPLIT_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_split(split: dict, path: Path = SPLIT_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split) + "\n", encoding="utf-8")


def select(questions: Sequence[Question], name: str) -> list[Question]:
    if name == "all":
        return list(questions)
    by_id = {q.qid: q for q in questions}
    return [by_id[qid] for qid in load_split()[name]]
