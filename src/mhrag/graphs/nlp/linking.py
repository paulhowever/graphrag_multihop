import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from mhrag.graphs.nlp.graph import scan_entities

MONTHS = ("january february march april may june july august september october november december").split()
NAMES = "|".join(f"{month[:3]}(?:{month[3:]})?\\.?" if month != "may" else "may" for month in MONTHS)
DATE = re.compile(
    rf"\b(?P<iso>\d{{4}}-\d\d-\d\d)"
    rf"|\b(?P<month>{NAMES})\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(?P<year>\d{{4}}))?"
    rf"|\b(?P<day2>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<month2>{NAMES})\b(?:,?\s+(?P<year2>\d{{4}}))?"
    rf"|\b(?P<month3>{NAMES}),?\s+(?:of\s+)?(?P<year3>\d{{4}})\b",
    re.IGNORECASE,
)
HEAD = re.compile(r"\s*[|:]\s*")
CLAUSE = re.compile(r"[,;]\s+|\s+(?:and|but|while|whereas|who|which)\s+", re.IGNORECASE)


@dataclass(frozen=True)
class DateMention:
    start: int
    end: int
    pattern: str


@dataclass(frozen=True)
class Slot:
    source: str | None
    date: str | None
    text: str


@dataclass(frozen=True)
class LinkedQuery:
    slots: tuple[Slot, ...]
    entities: tuple[str, ...]
    clauses: tuple[str, ...]


def find_dates(query: str) -> list[DateMention]:
    found = []
    for match in DATE.finditer(query):
        part = match.groupdict()
        if part["iso"]:
            pattern = part["iso"]
        else:
            name = part["month"] or part["month2"] or part["month3"]
            if not name[0].isupper():
                continue
            month = 1 + next(i for i, full in enumerate(MONTHS) if full.startswith(name[:3].lower()))
            year = part["year"] or part["year2"] or part["year3"] or "...."
            day = part["day"] or part["day2"]
            pattern = f"{year}-{month:02d}-{int(day):02d}" if day else f"{year}-{month:02d}-.."
        found.append(DateMention(match.start(), match.end(), pattern))
    return found


def source_aliases(sources: Iterable[str]) -> dict[str, str]:
    names = sorted(set(sources))
    aliases = {name.casefold(): name for name in names}
    heads = {}
    for name in names:
        heads.setdefault(HEAD.split(name)[0].casefold(), []).append(name)
    return {head: owners[0] for head, owners in heads.items() if len(owners) == 1} | aliases


def find_sources(query: str, aliases: dict[str, str]) -> list[tuple[int, int, str]]:
    found = []
    for alias in sorted(aliases, key=lambda name: (-len(name), name)):
        for match in re.finditer(rf"(?<!\w){re.escape(alias)}(?!\w)", query, re.IGNORECASE):
            free = all(match.end() <= start or end <= match.start() for start, end, _ in found)
            if free and query[match.start()].isupper():
                found.append((match.start(), match.end(), aliases[alias]))
    return sorted(found)


def distance(source: tuple[int, int, str], date: DateMention) -> int:
    return max(date.start - source[1], source[0] - date.end)


def build_slots(
    query: str, sources: Sequence[tuple[int, int, str]], dates: Sequence[DateMention]
) -> list[Slot]:
    owned = {source: [] for source in sources}
    for date in dates:
        if sources:
            owned[min(sources, key=lambda source: distance(source, date))].append(date)
    anchors = []
    for source in sources:
        anchors.append((source[0], source, None))
        if owned[source]:
            first, *rest = owned[source]
            anchors[-1] = (min(source[0], first.start), source, first)
            anchors += [(date.start, source, date) for date in rest]
    anchors.sort(key=lambda anchor: anchor[0])
    if not anchors:
        return [Slot(None, date.pattern, query) for date in dates]
    ends = [start for start, _, _ in anchors[1:]] + [len(query)]
    slots = []
    for number, ((start, source, date), end) in enumerate(zip(anchors, ends, strict=True)):
        text = query[start if number else 0 : end].strip()
        slots.append(Slot(source[2], date.pattern if date else None, text))
    return slots


def mask(query: str, spans: Iterable[tuple[int, int]]) -> str:
    chars = list(query)
    for start, end in spans:
        chars[start:end] = " " * (end - start)
    return "".join(chars)


def split_clauses(query: str, min_words: int = 4) -> list[str]:
    pieces = [piece.strip() for piece in CLAUSE.split(query)]
    clauses = []
    for piece in pieces:
        if clauses and len(piece.split()) < min_words:
            clauses[-1] = f"{clauses[-1]} {piece}"
        else:
            clauses.append(piece)
    return clauses


class QueryLinker:
    def __init__(self, sources: Iterable[str], entities: dict[str, str]):
        self.sources = source_aliases(sources)
        self.entities = entities

    def link(self, query: str) -> LinkedQuery:
        sources = find_sources(query, self.sources)
        dates = find_dates(query)
        spans = [(start, end) for start, end, _ in sources] + [(date.start, date.end) for date in dates]
        content = mask(query, spans)
        entities = dict.fromkeys(self.entities[key] for _, _, key in scan_entities(content, self.entities))
        return LinkedQuery(
            tuple(build_slots(content, sources, dates)), tuple(entities), tuple(split_clauses(content))
        )
