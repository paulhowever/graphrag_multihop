from collections import Counter

from mhrag.data import Question
from mhrag.split import load_split, make_split, select


def make_questions():
    sizes = {"comparison_query": 50, "null_query": 11, "temporal_query": 30}
    types = [t for t, n in sizes.items() for _ in range(n)]
    return [Question(i, f"q{i}", "a", t, ()) for i, t in enumerate(types)]


def test_split_is_stratified_disjoint_and_complete():
    questions = make_questions()
    split = make_split(questions)
    dev, test = set(split["dev"]), set(split["test"])
    assert not dev & test
    assert dev | test == {q.qid for q in questions}
    counts = Counter(questions[i].question_type for i in dev)
    assert counts == {"comparison_query": 10, "null_query": 2, "temporal_query": 6}


def test_split_is_deterministic_and_depends_on_seed():
    questions = make_questions()
    assert make_split(questions) == make_split(questions)
    assert make_split(questions)["dev"] != make_split(questions, seed=1)["dev"]


def test_committed_split_has_expected_size():
    split = load_split()
    assert len(split["dev"]) == 511
    assert len(split["test"]) == 2045
    assert sorted(split["dev"] + split["test"]) == list(range(2556))


def test_select_all_returns_every_question():
    questions = [Question(i, "q", "a", "null_query", ()) for i in range(2556)]
    assert len(select(questions, "all")) == 2556
    assert [q.qid for q in select(questions, "dev")] == load_split()["dev"]
