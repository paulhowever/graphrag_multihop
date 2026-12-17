import json
import ssl
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import certifi

from mhrag.config import DATA_DIR

SOURCE_URL = "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main"
CORPUS_FILE = "corpus.json"
QUESTIONS_FILE = "MultiHopRAG.json"
NULL_TYPE = "null_query"


@dataclass(frozen=True)
class Article:
    doc_id: int
    title: str
    author: str | None
    source: str
    published_at: str
    category: str
    url: str
    body: str


@dataclass(frozen=True)
class Evidence:
    fact: str
    doc_id: int


@dataclass(frozen=True)
class Question:
    qid: int
    query: str
    answer: str
    question_type: str
    evidence: tuple[Evidence, ...]

    @property
    def is_null(self) -> bool:
        return self.question_type == NULL_TYPE


def read_json(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} не найден, выполните: uv run mhrag fetch")
    return json.loads(path.read_text(encoding="utf-8"))


def load_articles(data_dir: Path = DATA_DIR) -> list[Article]:
    fields = [name for name in Article.__dataclass_fields__ if name != "doc_id"]
    rows = read_json(data_dir / CORPUS_FILE)
    return [Article(doc_id=i, **{name: row[name] for name in fields}) for i, row in enumerate(rows)]


def load_questions(data_dir: Path = DATA_DIR) -> list[Question]:
    doc_ids = {row["url"]: i for i, row in enumerate(read_json(data_dir / CORPUS_FILE))}
    return [
        Question(
            qid=i,
            query=row["query"],
            answer=row["answer"],
            question_type=row["question_type"],
            evidence=tuple(Evidence(e["fact"], doc_ids[e["url"]]) for e in row["evidence_list"]),
        )
        for i, row in enumerate(read_json(data_dir / QUESTIONS_FILE))
    ]


def download_url(url: str) -> bytes:
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, timeout=120, context=context) as response:
        return response.read()


def fetch(data_dir: Path = DATA_DIR, download: Callable[[str], bytes] = download_url) -> list[str]:
    fetched = []
    for name in (CORPUS_FILE, QUESTIONS_FILE):
        if (data_dir / name).exists():
            continue
        content = download(f"{SOURCE_URL}/{name}")
        json.loads(content)
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / name).write_bytes(content)
        fetched.append(name)
    return fetched
