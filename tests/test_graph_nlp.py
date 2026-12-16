import re

import numpy as np
import pytest

from mhrag.chunking import build_chunks
from mhrag.data import Article
from mhrag.graphs.nlp.entities import Mention, find_acronyms, normalize_entity, resolve_entities
from mhrag.graphs.nlp.graph import build_graph, cached_graph, subgraph
from mhrag.graphs.nlp.lexical import stem
from mhrag.graphs.nlp.linking import QueryLinker, find_dates, find_sources, source_aliases, split_clauses
from mhrag.graphs.nlp.pagerank import personalized_pagerank, transition_matrix
from mhrag.registry import BuildContext
from mhrag.retrievers.graph_nlp import GraphNLPRetriever, interleave

BODIES = [
    "Sam Altman leads OpenAI. Altman spoke about ChatGPT on Monday.",
    "The Federal Trade Commission (FTC) sued Amazon. The FTC expects a long trial.",
    "Amazon opened an office in Paris. OpenAI signed a lease nearby.",
]
NAMES = {
    "Sam Altman": "PERSON",
    "Altman": "PERSON",
    "OpenAI": "ORG",
    "The Federal Trade Commission": "ORG",
    "FTC": "ORG",
    "Amazon": "ORG",
    "Paris": "GPE",
}


class ToyExtractor:
    name = "toy"
    calls = 0

    def __call__(self, texts):
        self.calls += 1
        return [self.spans(text) for text in texts]

    def spans(self, text):
        found = []
        for name, label in NAMES.items():
            for match in re.finditer(re.escape(name), text):
                if not any(match.start() < end and begin < match.end() for begin, end, _ in found):
                    found.append((*match.span(), label))
                    break
        return sorted(found)


@pytest.fixture
def ctx(tmp_path):
    articles = [
        Article(
            doc_id=i,
            title=title,
            author="Jane Doe" if i else None,
            source=source,
            published_at=f"2023-10-0{i + 1}T00:00:00+00:00",
            category="technology",
            url=f"https://example.com/{i}",
            body=body,
        )
        for i, (title, source, body) in enumerate(
            zip(
                ["OpenAI news", "Amazon in court", "Paris offices"],
                ["TechCrunch", "The Verge", "Cnbc | World Business News Leader"],
                BODIES,
                strict=True,
            )
        )
    ]
    return BuildContext(articles, build_chunks(articles, size=14, overlap=0), tmp_path)


@pytest.fixture
def graph(ctx):
    return build_graph(ctx.articles, ctx.table, ToyExtractor())


def mentions(doc_id, *pairs):
    return [Mention(doc_id, i, i + 1, text, label) for i, (text, label) in enumerate(pairs)]


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("The Federal Reserve’s", "federal reserve"),
        ("Apple Inc.", "apple"),
        ("  “Wired” ", "wired"),
        ("U.S.", "u.s"),
        ("the", "the"),
        ("***", ""),
    ],
)
def test_normalize_entity(text, key):
    assert normalize_entity(text) == key


def test_acronym_is_found_by_initials():
    assert find_acronyms(["Lawyers at the Bank of New England (BNE) agreed."]) == {
        "bne": "bank of new england"
    }
    assert find_acronyms(["Quarterly Report (ABC) is out."]) == {}


def test_resolution_merges_spellings_acronyms_and_surnames():
    found = mentions(
        0,
        ("Sam Altman", "PERSON"),
        ("Altman", "PERSON"),
        ("Spider-Man", "PERSON"),
        ("Spider-Man", "PERSON"),
        ("Spider Man", "PERSON"),
        ("Federal Trade Commission", "ORG"),
        ("FTC", "ORG"),
    )
    result = resolve_entities(found, ["Federal Trade Commission (FTC)"])
    assert result.keys == ["sam altman"] * 2 + ["spider-man"] * 3 + ["federal trade commission"] * 2
    assert result.stats["surface_forms"] == 6
    assert result.stats["merged_names"] == 3


def test_initials_need_agreement_of_several_articles():
    pair = [("Sam Bankman-Fried", "PERSON"), ("SBF", "PERSON")]
    assert resolve_entities(mentions(0, *pair), []).keys[1] == "sbf"
    assert resolve_entities(mentions(0, *pair) + mentions(1, *pair), []).keys == ["sam bankman-fried"] * 4


def test_calendar_words_and_contractions_are_not_entities():
    found = mentions(0, ("October", "ORG"), ("I’m", "WORK_OF_ART"), ("Black Friday", "EVENT"))
    assert resolve_entities(found, []).keys == [None, None, "black friday"]


def test_surname_stays_when_article_has_two_people_or_none():
    found = mentions(0, ("Will Smith", "PERSON"), ("Jada Smith", "PERSON"), ("Smith", "PERSON"))
    found += mentions(1, ("Smith", "PERSON"))
    assert resolve_entities(found, []).keys[2:] == ["smith", "smith"]


def test_graph_has_typed_nodes_and_edges(graph):
    edges = {(row.source, row.target, row.type): row.weight for row in graph.edges.itertuples()}
    assert edges["article:0", "source:TechCrunch", "published_by"] == 1
    assert edges["article:1", "date:2023-10-02", "published_on"] == 1
    assert edges["article:1", "author:Jane Doe", "written_by"] == 1
    assert edges["article:0", "entity:openai", "about"] == 1
    assert edges["entity:openai", "entity:sam altman", "co_occurs"] == 1
    assert ("chunk:0:0", "entity:sam altman", "mentions") in edges
    assert "entity:altman" not in set(graph.nodes["node_id"])
    assert set(graph.edges["source"]) | set(graph.edges["target"]) <= set(graph.nodes["node_id"])


def test_missed_mentions_are_added_by_dictionary(graph):
    nodes = graph.nodes.set_index("node_id")
    assert nodes.loc["entity:federal trade commission", "mentions"] == 3
    assert graph.stats["mentions"] > graph.stats["recognized_mentions"]


def test_cache_keeps_tables_and_cost(ctx):
    extractor = ToyExtractor()
    folder = ctx.artifacts / "graph"
    first = cached_graph(ctx.articles, ctx.table, folder, extractor)
    second = cached_graph(ctx.articles, ctx.table, folder, extractor)
    assert extractor.calls == 1
    assert second.cost == first.cost and first.cost.seconds > 0
    assert first.cost.llm_prompt_tokens == first.cost.llm_completion_tokens == 0
    assert (folder / "graph.graphml").stat().st_size > 0
    cached_graph(ctx.articles[:2], build_chunks(ctx.articles[:2]), folder, extractor)
    assert extractor.calls == 2


def test_subgraph_is_limited_by_hops_and_types(graph):
    near = subgraph(graph, ["entity:openai"], hops=1, types=["chunk"])
    assert set(nx_type for _, nx_type in near.nodes(data="type")) == {"entity", "chunk"}
    assert all("openai" in node or node.startswith("chunk:") for node in near)
    with pytest.raises(KeyError):
        subgraph(graph, ["entity:nothing"])


def test_dates_in_different_formats():
    text = "on October 6, 2023, on 2023-11-18T10:00:00, on 3rd of May, on Dec. 5 and in September 2023"
    patterns = [date.pattern for date in find_dates(text)]
    assert patterns == ["2023-10-06", "2023-11-18", "....-05-03", "....-12-05", "2023-09-.."]
    assert find_dates("he may 5 times march on") == []


def test_sources_prefer_long_names_and_know_short_heads():
    names = ["The Independent - Travel", "The Independent - Sports", "Cnbc | World News", "Wired"]
    aliases = source_aliases(names)
    found = [name for *_, name in find_sources("CNBC and 'The Independent - Travel' on wired homes", aliases)]
    assert found == ["Cnbc | World News", "The Independent - Travel"]


def test_query_is_split_into_slots(ctx, graph):
    linker = QueryLinker(
        [article.source for article in ctx.articles],
        dict(zip(graph.aliases["alias"], graph.aliases["entity"], strict=True)),
    )
    linked = linker.link(
        "After the TechCrunch report on October 1, 2023 about Altman, did The Verge cover Amazon on October 2"
    )
    assert [(slot.source, slot.date) for slot in linked.slots] == [
        ("TechCrunch", "2023-10-01"),
        ("The Verge", "....-10-02"),
    ]
    assert "Altman" in linked.slots[0].text and "Amazon" in linked.slots[1].text
    assert linked.entities == ("sam altman", "amazon")


def test_clauses_join_short_pieces():
    clauses = split_clauses("Who led the first company, left it, and then started a second company in Paris")
    assert clauses == ["Who led the first company left it", "and then started a second company in Paris"]


def test_stem():
    assert [stem(word) for word in ("companies", "claims", "claiming", "used", "boss")] == [
        "company",
        "claim",
        "claim",
        "used",
        "boss",
    ]


def test_pagerank_prefers_nodes_near_the_seed():
    transition = transition_matrix(5, np.array([0, 1, 2]), np.array([1, 2, 3]), np.ones(3))
    seeds = np.array([1.0, 0, 0, 0, 0])
    scores = personalized_pagerank(transition, seeds)
    assert scores.sum() == pytest.approx(1)
    assert scores[0] > scores[1] > scores[2] > scores[3] > 0 and scores[4] == 0
    assert personalized_pagerank(transition, np.zeros(5)).sum() == 0


def test_pagerank_keeps_mass_of_isolated_seed():
    transition = transition_matrix(3, np.array([0]), np.array([1]), np.ones(1))
    assert personalized_pagerank(transition, np.array([0, 0, 2.0])).tolist() == [0, 0, 1]


def test_interleave_takes_turns_without_repeats():
    assert interleave([[1, 2, 3], [1, 4], []], 10) == [1, 4, 2, 3]
    assert interleave([[1, 2, 3], [4]], 2) == [1, 4]


def test_retriever_covers_every_source_in_the_query(ctx, graph):
    retriever = GraphNLPRetriever(ctx, graph)
    query = "Did TechCrunch write about Altman while The Verge wrote about a trial against Amazon?"
    items = retriever.retrieve(query, 10).items
    assert {item.doc_id for item in items[:2]} == {0, 1}
    assert retriever.retrieve(query, 2).items == items[:2]
    assert [item.score for item in items] == sorted((item.score for item in items), reverse=True)
    assert retriever.index_cost.llm_prompt_tokens == 0 and retriever.index_cost.embedding_tokens == 0


def test_date_selects_the_article(ctx, graph):
    query = "What was reported about OpenAI on October 3, 2023?"
    assert GraphNLPRetriever(ctx, graph).retrieve(query, 1).items[0].doc_id == 2


def test_unknown_words_give_empty_result(ctx, graph):
    assert GraphNLPRetriever(ctx, graph).retrieve("zzzz qqqq", 5).items == []
