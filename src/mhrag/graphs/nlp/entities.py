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
MIN_VOTES = 2
MIN_AGREEMENT = 0.8
NOISE = frozenset(
    """
    january february march april may june july august september october november december
    jan feb mar apr jun jul aug sep sept oct nov dec
    monday tuesday wednesday thursday friday saturday sunday mon tue wed thu fri sat sun
    i i'm i've i'll i'd he he'll he'd she she'll she'd it it'll it'd we we're we've we'll we'd
    you you're you've you'll you'd they they're they've they'll they'd that that'll there this these those
    who what when where why how don't doesn't didn't isn't wasn't aren't can't won't
    """.split()
)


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
    words = key.split()
    readable = len(key) > 1 and len(words) <= MAX_WORDS and any(char.isalpha() for char in key)
    return readable and any(word not in NOISE and not word.isdigit() for word in words)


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


def initials_of(key: str) -> str:
    words = re.split(r"[\s-]+", key)
    return "".join(word[0] for word in words if word and word not in SMALL_WORDS)


def match_initials(mentions: list[Mention], keys: list[str | None]) -> dict[str, str]:
    full_names, short_names = defaultdict(lambda: defaultdict(set)), defaultdict(set)
    for mention, key in zip(mentions, keys, strict=True):
        if not key:
            continue
        initials = initials_of(key)
        if len(initials) >= 3:
            full_names[mention.doc_id][initials].add(key)
        if 3 <= len(key) <= 6 and key.isalpha() and mention.text.strip(EDGES).isupper():
            short_names[mention.doc_id].add(key)
    votes = defaultdict(Counter)
    for doc_id, names in short_names.items():
        for short in names:
            for full in full_names[doc_id].get(short, ()):
                votes[short][full] += 1
    matched = {}
    for short, counts in votes.items():
        full, best = counts.most_common(1)[0]
        if best >= MIN_VOTES and best >= MIN_AGREEMENT * counts.total():
            matched[short] = full
    return matched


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
    acronyms = match_initials(mentions, keys) | acronyms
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
