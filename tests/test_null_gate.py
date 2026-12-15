import pytest

from mhrag.chunking import build_chunks
from mhrag.protocol import IndexCost, Item, Retrieval
from mhrag.registry import BuildContext, build_retriever
from mhrag.retrievers.null_gate import (
    NullGate,
    foreign_publications,
    linked_sources,
    missing_entities,
    named_publications,
    source_aliases,
)

ALIASES = source_aliases(
    ["The Verge", "BBC News - Technology", "Cnbc | World Business News Leader", "The Age"]
)


class StubBase:
    index_cost = IndexCost()

    def __init__(self, score: float = 5.0):
        self.calls = 0
        self.score = score

    def retrieve(self, query: str, k: int) -> Retrieval:
        self.calls += 1
        return Retrieval([Item(text="Alpha Corp bought Beta Labs.", doc_id=0, score=self.score)])


@pytest.fixture
def ctx(articles, tmp_path):
    return BuildContext(articles, build_chunks(articles), tmp_path)


def test_aliases_cut_section_names():
    assert ALIASES["BBC News"] == "BBC News - Technology"
    assert ALIASES["Cnbc"] == "Cnbc | World Business News Leader"


def test_linked_sources_are_case_sensitive():
    assert linked_sources("Did The Verge and BBC News report it?", ALIASES) == [
        "BBC News - Technology",
        "The Verge",
    ]
    assert linked_sources("What was the age of the player?", ALIASES) == []


def test_foreign_publications():
    query = "Considering an article from The Verge and a report by Bloomberg, did a CNBC piece come first?"
    assert sorted(named_publications(query)) == ["Bloomberg", "CNBC", "The Verge"]
    assert foreign_publications(query, ALIASES) == ["Bloomberg"]


def test_quoted_titles_and_dates_are_not_publications():
    query = "Does the 'NBA Rookie of the Year Odds' article and the report from November 18 agree?"
    assert foreign_publications(query, ALIASES) == []


def test_missing_entities():
    corpus = "Alpha Corp bought Beta Labs."
    query = "Considering The Verge, did Alpha Corp hire Rami Osman?"
    assert missing_entities(query, ALIASES, corpus) == ["Rami Osman"]


def test_gate_exits_early_without_calling_base(ctx):
    base = StubBase()
    gate = NullGate(ctx, base)
    result = gate.retrieve("What did Bloomberg say about Omega?", 10)
    assert result.abstain and not result.items and result.retrieval_llm_tokens == 0
    assert base.calls == 0


def test_gate_passes_answerable_question(ctx):
    base = StubBase()
    gate = NullGate(ctx, base)
    decision, result = gate.decide("Did Source 0 say that Alpha Corp bought Beta Labs?", 10)
    assert decision.sources == ["Source 0"] and not decision.abstain
    assert not result.abstain and len(result.items) == 1 and base.calls == 1


def test_gate_low_score(ctx):
    gate = NullGate(ctx, StubBase(score=1.0), signals=["source"], min_score=2.0)
    decision, result = gate.decide("Did Source 0 say that Alpha Corp bought Beta Labs?", 10)
    assert decision.reasons == ["score"] and result.abstain


def test_gate_rejects_unknown_signal(ctx):
    with pytest.raises(ValueError):
        NullGate(ctx, StubBase(), signals=["magic"])


def test_dotted_base_params_compose(ctx):
    params = {"base": "compress", "base.base": "bm25", "base.base.header": True, "base.pool": 3}
    gate = build_retriever("null-gate", ctx, params)
    assert gate.base.pool == 3
    result = gate.retrieve("Did Source 0 report that Alpha Corp bought Beta Labs?", 5)
    assert not result.abstain
    assert result.items[0].text.startswith("Alpha Corp bought Beta Labs in May.")


def test_unknown_param_is_rejected(ctx):
    with pytest.raises(TypeError):
        build_retriever("null-gate", ctx, {"header": True})
