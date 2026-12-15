import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate

from mhrag.config import CHUNK_OVERLAP, CHUNK_SIZE
from mhrag.data import Article, Question
from mhrag.metrics import normalize
from mhrag.tokens import count_tokens

BOUNDARY = re.compile(r"\n+|[.!?…][\"”’')\]]*(\s+)(?=[\"“‘'(\[]*[A-Z0-9$£€])")
INITIALS = re.compile(r"(?:^|[\s(\"“‘'])(?:[A-Za-z]\.)+$")
ABBREVIATION = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sen|Rep|Gov|Gen|Lt|Col|Sgt|Capt|St|Jr|Sr|Inc|Corp|Co|Ltd|vs|No|Fig|Vol|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.$"
)
WORD = re.compile(r"\S{1,80}\s*")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: int
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Sentence:
    sentence_id: str
    doc_id: int
    chunk_ids: tuple[str, ...]
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class ChunkTable:
    chunks: list[Chunk]
    sentences: list[Sentence]


def split_sentences(text: str) -> list[tuple[int, int]]:
    cuts = [0]
    for match in BOUNDARY.finditer(text):
        if match.group(1) is not None:
            head = text[max(0, match.start() - 20) : match.start() + 1]
            if INITIALS.search(head) or ABBREVIATION.search(head):
                continue
        cuts.append(match.end())
    cuts.append(len(text))
    spans = []
    for start, end in zip(cuts, cuts[1:], strict=False):
        piece = text[start:end]
        if piece.strip():
            spans.append((start + len(piece) - len(piece.lstrip()), start + len(piece.rstrip())))
    return spans


def split_long_span(text: str, start: int, end: int, size: int) -> list[tuple[int, int]]:
    if count_tokens(text[start:end]) <= size:
        return [(start, end)]
    spans = []
    left = start
    right = start
    for word in WORD.finditer(text, start, end):
        if right > left and count_tokens(text[left : word.end()].rstrip()) > size:
            spans.append((left, right))
            left = word.start()
        right = word.start() + len(word.group().rstrip())
    spans.append((left, right))
    return spans


def window_bounds(text: str, spans: list[tuple[int, int]], size: int, overlap: int) -> list[tuple[int, int]]:
    ends = [start for start, _ in spans[1:]] + [len(text)]
    weights = [count_tokens(text[a:b]) for (a, _), b in zip(spans, ends, strict=True)]
    totals = [0, *accumulate(weights)]

    def tokens(first: int, stop: int) -> int:
        return count_tokens(text[spans[first][0] : spans[stop - 1][1]])

    windows = []
    first = 0
    while True:
        stop = first + 1
        while stop < len(spans) and totals[stop + 1] - totals[first] <= size:
            stop += 1
        while stop > first + 1 and tokens(first, stop) > size:
            stop -= 1
        windows.append((first, stop))
        if stop == len(spans):
            return windows
        following = stop
        while following - 1 > first and tokens(following - 1, stop) <= overlap:
            following -= 1
        while following < stop and tokens(following, stop + 1) > size:
            following += 1
        first = following


def build_chunks(
    articles: Sequence[Article], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> ChunkTable:
    chunks, sentences = [], []
    for article in articles:
        body = article.body
        spans = [part for a, b in split_sentences(body) for part in split_long_span(body, a, b, size)]
        if not spans:
            continue
        owners = defaultdict(list)
        for number, (first, stop) in enumerate(window_bounds(body, spans, size, overlap)):
            chunk_id = f"{article.doc_id}:{number}"
            start, end = spans[first][0], spans[stop - 1][1]
            chunks.append(Chunk(chunk_id, article.doc_id, start, end, body[start:end]))
            for index in range(first, stop):
                owners[index].append(chunk_id)
        for index, (start, end) in enumerate(spans):
            sentence_id = f"{article.doc_id}:s{index}"
            owner = tuple(owners[index])
            sentences.append(Sentence(sentence_id, article.doc_id, owner, start, end, body[start:end]))
    return ChunkTable(chunks, sentences)


def evidence_containment(pieces: Sequence[Chunk | Sentence], questions: Sequence[Question]) -> float:
    texts = defaultdict(list)
    for piece in pieces:
        texts[piece.doc_id].append(normalize(piece.text))
    facts = [(normalize(e.fact), e.doc_id) for q in questions for e in q.evidence]
    found = {fact: any(fact[0] in text for text in texts[fact[1]]) for fact in set(facts)}
    return sum(found[fact] for fact in facts) / len(facts)
