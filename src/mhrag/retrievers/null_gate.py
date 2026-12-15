import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from mhrag.protocol import Retrieval, Retriever
from mhrag.registry import BuildContext, build_retriever, register

SIGNALS = ("source", "foreign", "entity")
DEFAULT_SIGNALS = ",".join(SIGNALS)
SOURCE_SEPARATORS = (" | ", " - ")
CONNECTORS = frozenset({"and", "the", "of", "for", "de", "on", "in"})
CALENDAR = frozenset(
    "January February March April May June July August September October November December "
    "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
)
LEADING = frozenset(
    "Considering Does Did Which Who What Was Is After Before Has Have Are Were In On The According Between "
    "Do Following Based Given When Whose How Can Could Would Should Both If While".split()
)
WORD = r"[A-Z][\w&.'’-]*"
NAME = rf"{WORD}(?:\s+(?:{WORD}|of|and|the|de|for))*"
PUBLICATION_PATTERNS = (
    re.compile(
        rf"\b(?:by|from|in|of)\s+(?:an?\s+|the\s+)?(?P<name>{NAME})(?:'s|’s)?\s+"
        r"(?:article|report|piece|story|publication)"
    ),
    re.compile(rf"\b(?:an?|the)\s+(?P<name>{NAME})\s+(?:article|report|piece|story)"),
    re.compile(
        rf"\b(?:reported by|published by|(?:article|report|piece|story)\s+(?:by|from|in))\s+"
        rf"(?:the\s+)?(?P<name>{NAME})"
    ),
)
ENTITY = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")
QUOTED = re.compile(r"(?<!\w)'[^']+'(?!\w)|‘[^’]+’|\"[^\"]+\"|“[^”]+”")


def source_aliases(sources: Iterable[str]) -> dict[str, str]:
    aliases = {}
    for source in sorted(set(sources)):
        aliases.setdefault(source, source)
        for separator in SOURCE_SEPARATORS:
            if separator in source:
                aliases.setdefault(source.split(separator)[0], source)
    return aliases


def linked_sources(query: str, aliases: dict[str, str]) -> list[str]:
    return sorted({source for alias, source in aliases.items() if alias in query})


def fold(name: str) -> str:
    name = name.lower()
    return name[4:] if name.startswith("the ") else name


def clean_name(name: str) -> str:
    words = re.sub(r"(?:'s|’s)$", "", name.strip()).split()
    while words and words[-1].lower() in CONNECTORS:
        words.pop()
    return " ".join(words)


def unquoted(query: str) -> str:
    return QUOTED.sub(" ", query)


def named_publications(query: str) -> list[str]:
    query = unquoted(query)
    names = []
    for pattern in PUBLICATION_PATTERNS:
        for match in pattern.finditer(query):
            start = match.start("name")
            if start and query[start - 1] in "'‘\"“":
                continue
            name = clean_name(match.group("name"))
            if name and name.split()[0] not in CALENDAR and name not in names:
                names.append(name)
    return names


def foreign_publications(query: str, aliases: dict[str, str]) -> list[str]:
    known = [fold(alias) for alias in aliases]
    foreign = []
    for name in named_publications(query):
        folded = fold(name)
        if not any(folded in alias or alias in folded for alias in known):
            foreign.append(name)
    return foreign


def named_entities(query: str, aliases: dict[str, str]) -> list[str]:
    known = [alias.lower() for alias in aliases]
    names = []
    for match in ENTITY.finditer(unquoted(query)):
        words = match.group(0).split()
        if words[0] in LEADING:
            words = words[1:]
        name = " ".join(words)
        folded = name.lower()
        if len(words) < 2 or any(folded in alias or alias in folded for alias in known):
            continue
        if name not in names:
            names.append(name)
    return names


def missing_entities(query: str, aliases: dict[str, str], corpus: str) -> list[str]:
    return [name for name in named_entities(query, aliases) if name not in corpus]


@dataclass(frozen=True)
class GateDecision:
    sources: list[str]
    foreign: list[str]
    missing: list[str]
    top_score: float | None
    reasons: list[str] = field(default_factory=list)

    @property
    def abstain(self) -> bool:
        return bool(self.reasons)


def base_from_params(ctx: BuildContext, base: str, base_params: dict | None, params: dict) -> Retriever:
    nested = dict(base_params or {})
    for name, value in params.items():
        if not name.startswith("base."):
            raise TypeError(f"неизвестный параметр {name}")
        nested[name.removeprefix("base.")] = value
    return build_retriever(base, ctx, nested)


class NullGate:
    def __init__(
        self,
        ctx: BuildContext,
        base: Retriever,
        signals: Sequence[str] = SIGNALS,
        min_score: float | None = None,
    ):
        unknown = set(signals) - set(SIGNALS)
        if unknown:
            raise ValueError(f"неизвестные сигналы: {', '.join(sorted(unknown))}")
        self.base = base
        self.signals = tuple(signals)
        self.min_score = min_score
        self.index_cost = base.index_cost
        self.aliases = source_aliases(article.source for article in ctx.articles)
        self.corpus = "\n".join(f"{article.title}\n{article.body}" for article in ctx.articles)

    def screen(self, query: str) -> GateDecision:
        sources = linked_sources(query, self.aliases)
        foreign = foreign_publications(query, self.aliases)
        missing = missing_entities(query, self.aliases, self.corpus) if "entity" in self.signals else []
        reasons = []
        if "source" in self.signals and not sources:
            reasons.append("source")
        if "foreign" in self.signals and foreign:
            reasons.append("foreign")
        if missing:
            reasons.append("entity")
        return GateDecision(sources, foreign, missing, None, reasons)

    def judge(self, decision: GateDecision, result: Retrieval) -> GateDecision:
        top = float(result.items[0].score) if result.items else None
        reasons = list(decision.reasons)
        if self.min_score is not None and (top is None or top < self.min_score):
            reasons.append("score")
        return GateDecision(decision.sources, decision.foreign, decision.missing, top, reasons)

    def decide(self, query: str, k: int) -> tuple[GateDecision, Retrieval]:
        decision = self.screen(query)
        if decision.abstain:
            return decision, Retrieval(items=[], retrieval_llm_tokens=0, abstain=True)
        result = self.base.retrieve(query, k)
        decision = self.judge(decision, result)
        if decision.abstain:
            tokens = result.retrieval_llm_tokens
            return decision, Retrieval(items=[], retrieval_llm_tokens=tokens, abstain=True)
        return decision, result

    def retrieve(self, query: str, k: int) -> Retrieval:
        return self.decide(query, k)[1]


@register("null-gate")
def build(
    ctx: BuildContext,
    base: str = "bm25",
    base_params: dict | None = None,
    signals: str | list[str] = DEFAULT_SIGNALS,
    min_score: float | None = None,
    **params,
) -> NullGate:
    names = [name for name in signals.split(",") if name] if isinstance(signals, str) else list(signals)
    return NullGate(ctx, base_from_params(ctx, base, base_params, params), names, min_score)
