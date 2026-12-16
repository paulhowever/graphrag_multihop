import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

LABELS = frozenset(
    {"PERSON", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "WORK_OF_ART", "FAC", "NORP", "LAW", "LANGUAGE"}
)
QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "®": "", "™": ""})
LEADING = re.compile(r"^(?:the|a|an)\s+")
POSSESSIVE = re.compile(r"'s?$")
SUFFIX = re.compile(r",?\s+(?:inc|corp|corporation|ltd|llc|plc|co)\.?$")
EDGES = " \t\n\"'`.,;:!?()[]{}*-_/|&#"
ACRONYM = re.compile(
    r"\b((?:[A-Z][\w'&.-]*\s+(?:(?:of|the|and|for)\s+)*){1,6}[A-Z][\w'&.-]*)\s+\(([A-Z]{2,7})\)"
)
SMALL_WORDS = frozenset({"of", "the", "and", "for", "in", "on"})
MAX_WORDS = 8


@dataclass(frozen=True)
class Mention:
    doc_id: int
    start: int
    end: int
    text: str
    label: str


@dataclass(frozen=True)
class Resolution:
    keys: list[str | None]
    aliases: dict[str, Counter]
    stats: dict[str, int]


def normalize_entity(text: str) -> str:
    key = " ".join(unicodedata.normalize("NFKC", text).translate(QUOTES).casefold().split())
    previous = None
    while key != previous:
        previous = key
        key = LEADING.sub("", key.strip(EDGES))
        key = SUFFIX.sub("", POSSESSIVE.sub("", key))
    return key


def is_entity(key: str) -> bool:
    return len(key) > 1 and len(key.split()) <= MAX_WORDS and any(char.isalpha() for char in key)


def squash(key: str) -> str:
    return "".join(char for char in key if char.isalnum())


def find_acronyms(texts: Iterable[str]) -> dict[str, str]:
    votes = defaultdict(Counter)
    for text in texts:
        for match in ACRONYM.finditer(text):
            words = match.group(1).split()
            short = match.group(2)
            for first in range(len(words)):
                tail = words[first:]
                initials = "".join(word[0] for word in tail if word.casefold() not in SMALL_WORDS)
                if initials.upper() == short:
                    votes[short.casefold()][normalize_entity(" ".join(tail))] += 1
                    break
    return {short: counts.most_common(1)[0][0] for short, counts in votes.items()}


def merge_spellings(counts: Counter) -> dict[str, str]:
    groups = defaultdict(list)
    for key in counts:
        groups[squash(key)].append(key)
    merged = {}
    for variants in groups.values():
        best = min(variants, key=lambda key: (-counts[key], key))
        merged.update(dict.fromkeys(variants, best))
    return merged


def resolve_names(mentions: list[Mention], keys: list[str | None]) -> list[str | None]:
    surnames = defaultdict(lambda: defaultdict(Counter))
    for mention, key in zip(mentions, keys, strict=True):
        if key and mention.label == "PERSON" and 2 <= len(key.split()) <= 4:
            surnames[mention.doc_id][key.split()[-1]][key] += 1
    resolved = []
    for mention, key in zip(mentions, keys, strict=True):
        candidates = surnames[mention.doc_id].get(key) if key else None
        resolved.append(next(iter(candidates)) if candidates and len(candidates) == 1 else key)
    return resolved


def resolve_entities(mentions: list[Mention], texts: Iterable[str]) -> Resolution:
    normalized = [normalize_entity(mention.text) for mention in mentions]
    keys = [key if is_entity(key) else None for key in normalized]
    stats = {"surface_forms": len({mention.text for mention in mentions})}
    stats["normalized"] = len({key for key in keys if key})

    spelling = merge_spellings(Counter(key for key in keys if key))
    keys = [spelling[key] if key else None for key in keys]
    stats["merged_spellings"] = len({key for key in keys if key})

    acronyms = {short: spelling.get(full, full) for short, full in find_acronyms(texts).items()}
    known = {key for key in keys if key}
    acronyms = {short: full for short, full in acronyms.items() if full in known and short != full}
    keys = [acronyms.get(key, key) if key else None for key in keys]
    stats["merged_acronyms"] = len({key for key in keys if key})

    keys = resolve_names(mentions, keys)
    stats["merged_names"] = len({key for key in keys if key})

    aliases = defaultdict(Counter)
    for source, key in zip(normalized, keys, strict=True):
        if key:
            aliases[source][key] += 1
    return Resolution(keys, dict(aliases), stats)
