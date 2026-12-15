import pytest

from mhrag.data import Article, Evidence, Question


@pytest.fixture
def articles():
    bodies = [
        "Alpha Corp bought Beta Labs in May. The deal was worth ten million dollars.",
        "Gamma Bank denied the merger rumours. Shares fell sharply on Tuesday.",
        "Delta Airlines opened a new route. Passengers welcomed the cheaper tickets.",
    ]
    return [
        Article(
            doc_id=i,
            title=f"Title {i}",
            author=None,
            source=f"Source {i}",
            published_at="2023-10-01T00:00:00+00:00",
            category="business",
            url=f"https://example.com/{i}",
            body=body,
        )
        for i, body in enumerate(bodies)
    ]


@pytest.fixture
def questions():
    return [
        Question(
            qid=0,
            query="Who bought Beta Labs and which bank denied the merger?",
            answer="Alpha Corp",
            question_type="inference_query",
            evidence=(
                Evidence(fact="Alpha Corp bought Beta Labs in May.", doc_id=0),
                Evidence(fact="Gamma Bank denied the merger rumours.", doc_id=1),
            ),
        ),
        Question(
            qid=1,
            query="What did Omega say?",
            answer="Insufficient information.",
            question_type="null_query",
            evidence=(),
        ),
    ]
