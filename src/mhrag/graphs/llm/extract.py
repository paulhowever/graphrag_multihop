import re
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from mhrag.chunking import Chunk, split_sentences
from mhrag.data import Article
from mhrag.llm import MAX_IN_FLIGHT, LLMClient, Reply

WINDOW = 4
TYPES = ("PER", "ORG", "LOC", "PRODUCT", "EVENT", "WORK", "MONEY", "DATE", "OTHER")
PROMPT = """Extract a knowledge graph from the news text. Output one fact per line:
subject:TYPE | relation | object:TYPE
TYPE is one of PER, ORG, LOC, PRODUCT, EVENT, WORK, MONEY, DATE, OTHER.
Rules:
- Use only facts stated in the text. Cover the whole text from start to end.
- Subject and object are short names copied from the text. Replace pronouns with the name.
- The relation is 1 to 4 words.
- Keep amounts, dates and scores that belong to a named entity.
- At most 24 lines. No numbering, no comments, no repeats.

Example input:
Apple said Tim Cook met Intel executives in Paris on Monday. He promised $5 billion for chips.
Example output:
Tim Cook:PER | leads | Apple:ORG
Tim Cook:PER | met executives of | Intel:ORG
Tim Cook:PER | visited | Paris:LOC
Apple:ORG | promised for chips | $5 billion:MONEY"""
BULLET = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+")
KINDS = "|".join(TYPES)
TYPED = re.compile(rf"^(.*?)(?:\s*[:(]\s*((?i:{KINDS}))\)?|\s+({KINDS}))$")
MAX_NAME = 80


@dataclass(frozen=True)
class Extractor:
    name: str
    model: str
    window: int = WINDOW
    max_output: int = 900
    workers: int = MAX_IN_FLIGHT


EXTRACTORS = {
    "bonsai2-27b": Extractor("bonsai2-27b", "bonsai2-27b"),
    "qwen2.5-3b": Extractor("qwen2.5-3b", "qwen2.5:3b", window=2, max_output=500, workers=1),
}


@dataclass(frozen=True)
class Unit:
    unit_id: str
    doc_id: int
    chunks: tuple[int, ...]
    text: str


@dataclass(frozen=True)
class Triple:
    subject: str
    subject_type: str
    relation: str
    object: str
    object_type: str


@dataclass(frozen=True)
class Extraction:
    unit: Unit
    replies: tuple[Reply, ...]
    triples: tuple[Triple, ...]


def build_units(articles: Sequence[Article], chunks: Sequence[Chunk], window: int = WINDOW) -> list[Unit]:
    by_doc: dict[int, list[int]] = {}
    for index, chunk in enumerate(chunks):
        by_doc.setdefault(chunk.doc_id, []).append(index)
    bodies = {article.doc_id: article.body for article in articles}
    units = []
    for doc_id, members in by_doc.items():
        start = 0
        for number, first in enumerate(range(0, len(members), window)):
            group = tuple(members[first : first + window])
            start = max(start, chunks[group[0]].start)
            end = chunks[group[-1]].end
            units.append(Unit(f"{doc_id}:u{number}", doc_id, group, bodies[doc_id][start:end].strip()))
            start = end
    return units


def build_messages(article: Article, unit: Unit) -> list[dict]:
    header = f"{article.title}\n{article.source}, {article.published_at[:10]}"
    return [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": f"{header}\n\n{unit.text}"},
    ]


def parse_node(text: str) -> tuple[str, str] | None:
    text = text.strip().strip("*`").strip()
    match = TYPED.match(text)
    name, kind = (match.group(1), (match.group(2) or match.group(3)).upper()) if match else (text, "OTHER")
    name = " ".join(name.strip(" \"'“”‘’.,;:").split())
    if not name or len(name) > MAX_NAME or not re.search(r"\w", name):
        return None
    return name, kind


def parse_triples(text: str, truncated: bool = False) -> list[Triple]:
    lines = text.splitlines()
    if truncated and lines:
        lines = lines[:-1]
    found = {}
    for line in lines:
        parts = BULLET.sub("", line).strip().strip("|").split("|")
        if len(parts) != 3:
            continue
        subject, target = parse_node(parts[0]), parse_node(parts[2])
        relation = " ".join(parts[1].split()).strip(" \"'.,;:*`")
        if not subject or not target or not relation or len(relation) > MAX_NAME:
            continue
        if subject[0].lower().startswith("subject:") or subject[0].lower() == target[0].lower():
            continue
        found.setdefault(Triple(*subject, relation, *target), None)
    return list(found)


def halves(unit: Unit) -> list[Unit]:
    spans = split_sentences(unit.text)
    if len(spans) < 2:
        return []
    middle = min((start for start, _ in spans[1:]), key=lambda start: abs(start - len(unit.text) / 2))
    parts = unit.text[:middle].strip(), unit.text[middle:].strip()
    return [replace(unit, text=part) for part in parts]


def extract_unit(llm: LLMClient, article: Article, unit: Unit, extractor: Extractor) -> Extraction:
    def ask(part: Unit) -> tuple[Reply, list[Triple]]:
        messages = build_messages(article, part)
        reply = llm.chat(messages, stage="index", max_tokens=extractor.max_output)
        return reply, parse_triples(reply.text, reply.finish_reason == "length")

    answers = [ask(unit)]
    if answers[0][0].finish_reason == "length" or not answers[0][1]:
        answers += [ask(part) for part in halves(unit)]
    triples = dict.fromkeys(triple for _, found in answers for triple in found)
    return Extraction(unit, tuple(reply for reply, _ in answers), tuple(triples))


def extract(
    llm: LLMClient,
    articles: Sequence[Article],
    units: Iterable[Unit],
    extractor: Extractor,
    report: Callable[[Extraction], bool] = lambda _: True,
) -> list[Extraction]:
    by_id = {article.doc_id: article for article in articles}
    proceed = True

    def run(unit: Unit) -> Extraction | None:
        nonlocal proceed
        if not proceed:
            return None
        extraction = extract_unit(llm, by_id[unit.doc_id], unit, extractor)
        proceed = report(extraction) and proceed
        return extraction

    with ThreadPoolExecutor(extractor.workers) as pool:
        return [extraction for extraction in pool.map(run, units) if extraction]
