import io
import json

import pytest

from mhrag.chunking import build_chunks, evidence_containment
from mhrag.config import DATA_DIR
from mhrag.data import download_url, fetch, load_articles, load_questions
from mhrag.split import load_split, make_split

has_data = (DATA_DIR / "corpus.json").exists() and (DATA_DIR / "MultiHopRAG.json").exists()
needs_data = pytest.mark.skipif(not has_data, reason="dataset is not downloaded")


def test_loads_ids_by_position_and_links_evidence(tmp_path):
    meta = {"author": None, "source": "S", "published_at": "2023-10-01", "category": "c"}
    corpus = [{"title": t, "url": f"u{t}", "body": f"body {t}", **meta} for t in "ab"]
    queries = [
        {
            "query": "q",
            "answer": "a",
            "question_type": "inference_query",
            "evidence_list": [{"fact": "body b", "url": "ub"}],
        }
    ]
    (tmp_path / "corpus.json").write_text(json.dumps(corpus))
    (tmp_path / "MultiHopRAG.json").write_text(json.dumps(queries))
    articles = load_articles(tmp_path)
    questions = load_questions(tmp_path)
    assert [a.doc_id for a in articles] == [0, 1]
    assert questions[0].qid == 0
    assert questions[0].evidence[0].doc_id == 1
    assert not questions[0].is_null


@needs_data
def test_dataset_matches_known_facts():
    articles, questions = load_articles(), load_questions()
    assert len(articles) == 609
    assert len(questions) == 2556
    assert sum(q.is_null for q in questions) == 301
    facts = [e for q in questions for e in q.evidence]
    assert len(facts) == 6084
    assert all(e.fact in articles[e.doc_id].body for e in facts)


@needs_data
def test_committed_split_is_reproducible():
    assert make_split(load_questions()) == load_split()


@needs_data
def test_chunking_keeps_at_least_99_percent_of_evidence():
    assert evidence_containment(build_chunks(load_articles()).chunks, load_questions()) >= 0.99


def test_fetch_downloads_only_missing_files(tmp_path):
    (tmp_path / "corpus.json").write_text("[1]")
    asked = []

    def download(url):
        asked.append(url)
        return b"[2]"

    assert fetch(tmp_path, download) == ["MultiHopRAG.json"]
    assert len(asked) == 1 and asked[0].endswith("/MultiHopRAG.json")
    assert (tmp_path / "corpus.json").read_text() == "[1]"
    assert (tmp_path / "MultiHopRAG.json").read_text() == "[2]"


def test_fetch_rejects_a_response_that_is_not_json(tmp_path):
    with pytest.raises(ValueError):
        fetch(tmp_path, lambda url: b"<html>")
    assert not list(tmp_path.iterdir())


def test_download_uses_bundled_certificates(monkeypatch):
    seen = {}

    def urlopen(url, timeout, context):
        seen.update(url=url, certificates=context.cert_store_stats()["x509_ca"])
        return io.BytesIO(b"[]")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    assert download_url("https://example.test/corpus.json") == b"[]"
    assert seen["certificates"] > 0
