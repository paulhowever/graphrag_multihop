from dataclasses import replace

import pytest

from mhrag.chunking import build_chunks, evidence_containment, split_sentences
from mhrag.tokens import count_tokens


def sentences(text):
    return [text[a:b] for a, b in split_sentences(text)]


def test_splits_on_sentence_end_and_newline():
    assert sentences("One is here. Two is there!\n\nThree “quoted.” Four?") == [
        "One is here.",
        "Two is there!",
        "Three “quoted.”",
        "Four?",
    ]


def test_does_not_split_abbreviations_initials_and_numbers():
    text = "Mr. Smith met J. K. Rowling in the U.S. Senate on Nov. 27 for $3.5 million."
    assert sentences(text) == [text]


@pytest.fixture
def long_articles(articles):
    body = " ".join(f"Sentence number {i} talks about topic {i % 7} in detail." for i in range(120))
    return [replace(articles[0], body=body), articles[1]]


def test_chunks_respect_size_and_are_exact_slices(long_articles):
    table = build_chunks(long_articles, size=64, overlap=16)
    assert len(table.chunks) > 5
    for chunk in table.chunks:
        assert count_tokens(chunk.text) <= 64
        assert chunk.text == long_articles[chunk.doc_id].body[chunk.start : chunk.end]


def test_neighbour_chunks_overlap_within_limit(long_articles):
    table = build_chunks(long_articles, size=64, overlap=16)
    first, second = table.chunks[:2]
    assert second.start < first.end
    assert count_tokens(long_articles[0].body[second.start : first.end]) <= 16


def test_zero_overlap_puts_each_sentence_in_one_chunk(long_articles):
    table = build_chunks(long_articles, size=64, overlap=0)
    assert all(len(s.chunk_ids) == 1 for s in table.sentences)


def test_sentence_table_points_to_containing_chunks(long_articles):
    table = build_chunks(long_articles, size=64, overlap=16)
    by_id = {c.chunk_id: c for c in table.chunks}
    assert any(len(s.chunk_ids) == 2 for s in table.sentences)
    for sentence in table.sentences:
        assert sentence.text == long_articles[sentence.doc_id].body[sentence.start : sentence.end]
        assert sentence.chunk_ids
        for chunk_id in sentence.chunk_ids:
            assert sentence.text in by_id[chunk_id].text


def test_ids_are_unique_and_stable(long_articles):
    one = build_chunks(long_articles, size=64, overlap=16)
    two = build_chunks(long_articles, size=64, overlap=16)
    ids = [c.chunk_id for c in one.chunks]
    assert len(set(ids)) == len(ids)
    assert len({s.sentence_id for s in one.sentences}) == len(one.sentences)
    assert one == two


def test_oversized_sentence_is_split_without_losing_text(articles):
    body = "word " * 300 + "end"
    table = build_chunks([replace(articles[0], body=body)], size=64, overlap=16)
    assert all(count_tokens(c.text) <= 64 for c in table.chunks)
    assert "".join(s.text for s in table.sentences).replace(" ", "") == body.replace(" ", "")


def test_evidence_containment(articles, questions):
    table = build_chunks(articles, size=64, overlap=16)
    assert evidence_containment(table.chunks, questions) == 1.0
    assert evidence_containment(table.chunks[1:], questions) == 0.5
