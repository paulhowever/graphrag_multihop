import json

import numpy as np
import pytest
from scipy import sparse

from mhrag.chunking import build_chunks
from mhrag.data import Article
from mhrag.graphs.llm import build as building
from mhrag.graphs.llm.extract import EXTRACTORS, Triple, build_units, extract, parse_triples
from mhrag.graphs.llm.graph import build_graph, linker, normal_form
from mhrag.graphs.llm.ppr import pagerank, transition
from mhrag.graphs.llm.skeleton import ordered_units
from mhrag.llm import Completion, LLMClient
from mhrag.registry import BuildContext, build_retriever

BODIES = [
    "Sam Altman was fired by OpenAI. Altman returned to OpenAI days later. Microsoft backed Altman.",
    "Microsoft invested in OpenAI. The Securities and Exchange Commission reviewed a deal. SEC waited.",
    "Travis Kelce plays for Kansas City Chiefs. Taylor Swift attended a Chiefs game with Kelce.",
]
ANSWERS = {
    "Altman returned": "Sam Altman:PER | fired by | OpenAI:ORG\nAltman:PER | returned to | OpenAI:ORG",
    "Microsoft invested": (
        "Microsoft:ORG | invested in | OpenAI:ORG\n"
        "Securities and Exchange Commission:ORG | reviewed | deal:OTHER\nSEC:ORG | had | staff:OTHER"
    ),
    "Travis Kelce": "Travis Kelce:PER | plays for | Kansas City Chiefs:ORG\nгарбидж без черты",
}

SERIAL = EXTRACTORS["qwen2.5-3b"]


def articles():
    return [
        Article(n, f"Title {n}", None, f"Source{n}", "2023-11-20T00:00:00", "tech", f"u{n}", body)
        for n, body in enumerate(BODIES)
    ]


class Model:
    def __init__(self):
        self.calls = 0

    def __call__(self, model, messages, **params):
        self.calls += 1
        text = messages[1]["content"]
        answer = next((value for key, value in ANSWERS.items() if key in text), "A short summary.")
        return Completion(text=answer, prompt_tokens=10, completion_tokens=5, finish_reason="stop")


@pytest.fixture
def context(tmp_path):
    rows = articles()
    ctx = BuildContext(rows, build_chunks(rows, 24, 8), tmp_path / "graph-llm")
    model = Model()
    ctx.__dict__["llm"] = LLMClient("bonsai2-27b", ctx.artifacts / "llm_cache", model)
    return ctx, model


def test_parses_types_and_spaces():
    assert parse_triples("  Sam  Altman:PER | fired by |  OpenAI:ORG  ") == [
        Triple("Sam Altman", "PER", "fired by", "OpenAI", "ORG")
    ]


@pytest.mark.parametrize(
    "line",
    [
        "",
        "Here are the facts:",
        "a:PER | b",
        "a:PER | b | c:ORG | d",
        " | fired by | OpenAI:ORG",
        "OpenAI:ORG | | Altman:PER",
        "OpenAI:ORG | is | openai:ORG",
        "subject:TYPE | relation | object:TYPE",
        "... | is | !!!",
        f"{'x' * 200} | is | OpenAI",
        '{"subject": "a"}',
    ],
)
def test_malformed_lines_are_skipped(line):
    good = "Sam Altman:PER | leads | OpenAI:ORG"
    assert parse_triples(f"{line}\n{good}") == parse_triples(good)
    assert len(parse_triples(good)) == 1


def test_parser_forgives_bullets_unknown_types_and_times():
    text = "1. A B:PER | met | C D (ORG)\n- Game:EVENT | starts at | 10:30\n**X**:PER | joined | Y:ALIEN"
    triples = parse_triples(text)
    assert triples[0] == Triple("A B", "PER", "met", "C D", "ORG")
    assert (triples[1].object, triples[1].object_type) == ("10:30", "OTHER")
    assert triples[2].object_type == "OTHER"
    bare = parse_triples("Taylor Swift PER | knows | Trade Event")
    assert bare == [Triple("Taylor Swift", "PER", "knows", "Trade Event", "OTHER")]


def test_repeats_are_removed_and_last_line_of_truncated_answer_is_dropped():
    text = "A B:PER | met | C D:PER\nA B:PER | met | C D:PER\nA B:PER | met | E"
    assert len(parse_triples(text)) == 2
    assert len(parse_triples(text, truncated=True)) == 1


def test_units_cover_article_without_overlap():
    rows = articles()
    table = build_chunks(rows, 24, 8)
    units = build_units(rows, table.chunks, window=1)
    assert sorted(index for unit in units for index in unit.chunks) == list(range(len(table.chunks)))
    first = "".join(unit.text for unit in units if unit.doc_id == 0)
    assert first.replace(" ", "") == BODIES[0].replace(" ", "")


def test_names_are_normalized():
    assert normal_form("The Apple, Inc.") == normal_form("Apple’s") == "apple"
    assert normal_form("U.S.") == normal_form("US") == "us"


def graph_of(rows, texts):
    chunks = build_chunks(
        [Article(n, "", None, "S", "2023-01-01", "", "", text) for n, text in enumerate(texts)]
    ).chunks
    return build_graph(rows, chunks)


def test_deduplication_merges_surnames_and_acronyms_inside_article():
    rows = [
        (0, (0,), parse_triples(ANSWERS["Altman returned"])),
        (1, (1,), parse_triples(ANSWERS["Microsoft invested"])),
    ]
    graph = graph_of(rows, BODIES[:2])
    names = {entity.name for entity in graph.entities}
    assert "Altman" not in names and "SEC" not in names
    assert {"Sam Altman", "Securities and Exchange Commission"} <= names
    assert graph.stats["surface_names"] == 8
    assert graph.stats["entities"] == 6


def test_ambiguous_surname_is_not_merged():
    text = "Will Smith:PER | married | Jada Smith:PER\nSmith:PER | left | Hollywood:LOC"
    graph = graph_of(
        [(0, (0,), parse_triples(text))], ["Will Smith married Jada Smith. Smith left Hollywood."]
    )
    assert "Smith" in {entity.name for entity in graph.entities}


def test_entities_are_found_in_articles_the_model_did_not_see():
    graph = graph_of([(0, (0,), parse_triples(ANSWERS["Altman returned"]))], BODIES[:2])
    number = next(n for n, entity in enumerate(graph.entities) if entity.name == "OpenAI")
    assert {chunk for entity, chunk in graph.mentions if entity == number} == {0, 1}


def test_linker_prefers_long_names_and_checks_case():
    graph = graph_of([(0, (0,), parse_triples("Apple Music:PRODUCT | rivals | Apple:ORG"))], ["Apple Music"])
    find = linker(graph.entities).find
    assert [form for form, _ in find("Does Apple Music pay?")] == ["apple music"]
    assert find("an apple a day") == []


def test_pagerank_prefers_chunks_joined_to_both_seeds():
    edges = [(0, 3), (0, 4), (1, 4), (1, 5), (2, 6)]
    rows, columns = zip(*edges, strict=True)
    upper = sparse.csr_matrix((np.ones(len(edges)), (rows, columns)), shape=(7, 7))
    seeds = np.array([1.0, 1.0, 0, 0, 0, 0, 0])
    scores = pagerank(transition(upper + upper.T), seeds, damping=0.5)
    assert scores.sum() == pytest.approx(1)
    assert np.argmax(scores[3:]) + 3 == 4
    assert scores[3] == pytest.approx(scores[5])
    assert scores[6] == 0


def test_pagerank_keeps_mass_with_dangling_nodes_and_without_seeds():
    step = transition(sparse.csr_matrix(([1.0], ([0], [1])), shape=(3, 3)))
    assert pagerank(step, np.array([1.0, 0, 1.0])).sum() == pytest.approx(1)
    assert pagerank(step, np.zeros(3)).sum() == 0


def test_extraction_stops_on_request(context):
    ctx, model = context
    units = build_units(ctx.articles, ctx.table.chunks)
    done = extract(ctx.llm, ctx.articles, units, SERIAL, report=lambda _: False)
    assert len(done) == model.calls == 1


def test_skeleton_is_a_prefix_of_full(context):
    ctx, _ = context
    units = ordered_units(build_units(ctx.articles, ctx.table.chunks))
    part = building.build_index(ctx, "0.4").ledger
    assert part["units"] == round(0.4 * len(units)) < building.build_index(ctx, "full").ledger["units"]


def test_retriever_cost_matches_ledger_and_survives_reload(context):
    ctx, model = context
    first = build_retriever("graph-llm", ctx, {"variant": "full"})
    calls = model.calls
    second = build_retriever("graph-llm", ctx, {"variant": "full"})
    assert model.calls == calls
    ledger = json.loads((ctx.artifacts / "index" / "bonsai2-27b" / "full" / "ledger.json").read_text())
    usage = ledger["client_usage"]["index"]
    for retriever in (first, second):
        assert retriever.index_cost.llm_prompt_tokens == usage["prompt_tokens"] > 0
        assert retriever.index_cost.llm_completion_tokens == usage["completion_tokens"] > 0
    with_summaries = build_retriever("graph-llm", ctx, {"variant": "full", "summaries": "items"})
    extra = ledger["client_usage"]["summaries"]["prompt_tokens"]
    assert with_summaries.index_cost.llm_prompt_tokens == usage["prompt_tokens"] + extra


def test_retrieval_is_ranked_and_prefix_stable(context):
    ctx, _ = context
    retriever = build_retriever("graph-llm", ctx, {"variant": "full"})
    items = retriever.retrieve("What team does Kelce play for?", 4).items
    assert items[0].doc_id == 2
    assert [item.score for item in items] == sorted((item.score for item in items), reverse=True)
    assert retriever.retrieve("What team does Kelce play for?", 2).items == items[:2]


def test_summaries_are_items_without_article(context):
    ctx, _ = context
    retriever = build_retriever("graph-llm", ctx, {"variant": "full", "summaries": "items"})
    items = retriever.retrieve("Who fired Sam Altman?", 10).items
    assert any(item.doc_id is None and item.text == "A short summary." for item in items)
    routed = build_retriever("graph-llm", ctx, {"variant": "full", "summaries": "route"})
    assert all(item.doc_id is not None for item in routed.retrieve("Who fired Sam Altman?", 10).items)


def test_variant_without_model_costs_nothing(context):
    ctx, model = context
    retriever = build_retriever("graph-llm", ctx, {"variant": "none"})
    assert model.calls == 0
    assert retriever.index_cost.llm_prompt_tokens == retriever.index_cost.llm_completion_tokens == 0
    assert retriever.retrieve("What team does Kelce play for?", 1).items[0].doc_id == 2


@pytest.mark.parametrize(("bad", "reason"), [("no facts here", "stop"), ("A B:PER | met | C", "length")])
def test_bad_answer_is_asked_again_by_halves_and_counted(context, bad, reason):
    ctx, _ = context
    answers = [Completion(bad, finish_reason=reason), Completion("A:PER | met | B:PER", finish_reason="stop")]

    def transport(model, messages, **params):
        return answers.pop(0) if len(answers) > 1 else answers[0]

    llm = LLMClient("m", ctx.artifacts / "other", transport)
    unit = build_units(ctx.articles, ctx.table.chunks)[0]
    (extraction,) = extract(llm, ctx.articles, [unit], SERIAL)
    assert len(extraction.replies) == llm.usage["index"].calls == 3
    assert extraction.triples == (Triple("A", "PER", "met", "B", "PER"),)
    assert sum(reply.tokens for reply in extraction.replies) == (
        llm.usage["index"].prompt_tokens + llm.usage["index"].completion_tokens
    )


def test_index_of_one_model_is_not_built_with_another(context):
    ctx, model = context
    with pytest.raises(ValueError, match="qwen2.5:3b"):
        build_retriever("graph-llm", ctx, {"variant": "full", "extractor": "qwen2.5-3b"})
    assert model.calls == 0
