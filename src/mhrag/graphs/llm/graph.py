import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from mhrag.chunking import Chunk
from mhrag.graphs.llm.extract import Triple

WORD = re.compile(r"\w+(?:[.&]\w+)*")
POSSESSIVE = re.compile(r"[’']s\b")
SUFFIXES = {"inc", "corp", "corporation", "llc", "ltd", "plc", "co"}
PRONOUNS = "he she it they we i you him her them his their its this that who which"
VAGUE = "none unknown today yesterday tomorrow company author article people users"
WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday"
KINDS = "per org loc product event work money date other type"
EMPTY = set(f"{PRONOUNS} {VAGUE} {WEEKDAYS} {KINDS}".split())
LITERALS = {"DATE", "MONEY"}
MAX_ALIAS = 8

Extracted = tuple[int, Sequence[int], Sequence[Triple]]
Resolved = tuple[int, Sequence[int], Triple, str, str]


@dataclass
class Entity:
    name: str
    kind: str
    aliases: list[str]
    count: int


@dataclass(frozen=True)
class Relation:
    subject: int
    relation: str
    object: int
    doc_id: int
    chunks: tuple[int, ...]


@dataclass
class Graph:
    entities: list[Entity]
    relations: list[Relation]
    mentions: dict[tuple[int, int], int]
    stats: dict = field(default_factory=dict)


def words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text)
    return WORD.findall(POSSESSIVE.sub("", text))


def normal_form(name: str) -> str:
    tokens = [token.lower().replace(".", "") for token in words(name)]
    if len(tokens) > 1 and tokens[0] in ("the", "a", "an"):
        tokens = tokens[1:]
    while len(tokens) > 1 and tokens[-1] in SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def initials(form: str) -> tuple[str, str]:
    tokens = form.split()
    return (
        "".join(token[0] for token in tokens),
        "".join(token[0] for token in tokens if token not in ("of", "and", "the", "for")),
    )


def majority(counter: Counter) -> str:
    return min(counter, key=lambda value: (-counter[value], value))


def article_aliases(kinds: dict[str, str]) -> dict[str, str]:
    people = [form for form, kind in kinds.items() if kind == "PER" and " " in form]
    groups = [form for form, kind in kinds.items() if kind != "PER" and " " in form]
    surnames, acronyms = defaultdict(set), defaultdict(set)
    for form in people:
        surnames[form.split()[-1]].add(form)
        surnames[form.split()[0]].add(form)
    for form in groups:
        for short in set(initials(form)):
            acronyms[short].add(form)
    merged = {}
    for form, kind in kinds.items():
        if " " in form:
            continue
        candidates = surnames[form] if kind == "PER" else acronyms[form] if 3 <= len(form) <= 6 else set()
        if len(candidates) == 1:
            merged[form] = next(iter(candidates))
    return merged


def is_entity(form: str) -> bool:
    return len(form) > 1 and form not in EMPTY


def deduplicate(extracted: Iterable[Extracted]) -> tuple[Graph, list[Resolved]]:
    surfaces, kinds, names = set(), defaultdict(Counter), defaultdict(Counter)
    by_doc = defaultdict(lambda: defaultdict(Counter))
    rows = []
    for doc_id, chunks, triples in extracted:
        for triple in triples:
            left, right = normal_form(triple.subject), normal_form(triple.object)
            if left == right or not is_entity(left) or not is_entity(right):
                continue
            rows.append((doc_id, chunks, triple, left, right))
            for form, name, kind in (
                (left, triple.subject, triple.subject_type),
                (right, triple.object, triple.object_type),
            ):
                surfaces.add(name)
                by_doc[doc_id][form][kind] += 1
                kinds[form][kind] += 1
                names[form][name] += 1
    aliases = {
        doc_id: article_aliases({form: majority(counter) for form, counter in forms.items()})
        for doc_id, forms in by_doc.items()
    }
    resolved = [
        (doc_id, chunks, triple, aliases[doc_id].get(left, left), aliases[doc_id].get(right, right))
        for doc_id, chunks, triple, left, right in rows
    ]
    stats = {"surface_names": len(surfaces), "after_normalization": len(kinds)}
    counts, spelled = Counter(), defaultdict(Counter)
    for (_, _, triple, left, right), (_, _, _, new_left, new_right) in zip(rows, resolved, strict=True):
        for form, merged, name in ((left, new_left, triple.subject), (right, new_right, triple.object)):
            counts[merged] += 1
            spelled[merged][name] += 1
            if form == merged:
                spelled[merged][name] += 1
    order = sorted(counts, key=lambda form: (-counts[form], form))
    entities = [
        Entity(majority(names[form]), majority(kinds[form]), sorted(spelled[form]), counts[form])
        for form in order
    ]
    stats["entities"] = len(entities)
    return Graph(entities, [], {}, stats), resolved


class Gazetteer:
    def __init__(self, aliases: Iterable[tuple[str, int]]):
        self.owners: dict[str, set[int]] = defaultdict(set)
        self.proper: set[str] = set()
        for name, entity in aliases:
            form = normal_form(name)
            if not is_entity(form) or len(form.split()) > MAX_ALIAS:
                continue
            self.owners[form].add(entity)
            if name[:1].isupper() or name[:1].isdigit():
                self.proper.add(form)

    def find(self, text: str) -> list[tuple[str, set[int]]]:
        tokens = words(text)
        lowered = [token.lower().replace(".", "") for token in tokens]
        found, position = [], 0
        while position < len(tokens):
            for size in range(min(MAX_ALIAS, len(tokens) - position), 0, -1):
                form = " ".join(lowered[position : position + size])
                if form not in self.owners:
                    continue
                lower_case = tokens[position][0].islower()
                if size == 1 and lower_case and form in self.proper:
                    continue
                found.append((form, self.owners[form]))
                position += size
                break
            else:
                position += 1
        return found


def linker(entities: Sequence[Entity], max_owners: int = 3) -> Gazetteer:
    forms = {normal_form(entity.name): number for number, entity in enumerate(entities)}
    gazetteer = Gazetteer(
        (name, number) for number, entity in enumerate(entities) for name in (entity.name, *entity.aliases)
    )
    gazetteer.owners = {
        form: owners if len(owners) <= max_owners else {forms[form]}
        for form, owners in gazetteer.owners.items()
        if form in forms or len(owners) <= max_owners
    }
    return gazetteer


def build_graph(extracted: Sequence[Extracted], chunks: Sequence[Chunk]) -> Graph:
    graph, resolved = deduplicate(extracted)
    forms = {normal_form(entity.name): number for number, entity in enumerate(graph.entities)}
    gazetteer = linker(graph.entities)
    mentions: Counter = Counter()
    located = defaultdict(set)
    for position, chunk in enumerate(chunks):
        for _, owners in gazetteer.find(chunk.text):
            for owner in owners:
                mentions[owner, position] += 1
                located[owner].add(position)
    seen = set()
    for doc_id, members, triple, left, right in resolved:
        subject, target = forms[left], forms[right]
        if subject == target:
            continue
        here = set(members)
        both = here & located[subject] & located[target]
        places = both or here & (located[subject] | located[target]) or here
        relation = Relation(subject, triple.relation, target, doc_id, tuple(sorted(places)))
        for entity in (subject, target):
            if not here & located[entity]:
                for place in places:
                    mentions[entity, place] = max(1, mentions[entity, place])
        key = (subject, triple.relation.lower(), target, relation.chunks)
        if key not in seen:
            seen.add(key)
            graph.relations.append(relation)
    graph.mentions = dict(mentions)
    graph.stats |= {
        "triples": sum(len(triples) for *_, triples in extracted),
        "relations": len(graph.relations),
        "mentions": len(graph.mentions),
        "chunks_with_entities": len({place for _, place in graph.mentions}),
    }
    return graph
