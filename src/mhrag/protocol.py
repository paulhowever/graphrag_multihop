from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Protocol


@dataclass(frozen=True)
class Item:
    text: str
    doc_id: int | None
    score: float
    chunk_id: str | None = None


@dataclass(frozen=True)
class Retrieval:
    items: Sequence[Item]
    retrieval_llm_tokens: int = 0
    abstain: bool = False


@dataclass(frozen=True)
class IndexCost:
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    embedding_tokens: int = 0
    seconds: float = 0.0

    def __add__(self, other: "IndexCost") -> "IndexCost":
        return IndexCost(*(getattr(self, f.name) + getattr(other, f.name) for f in fields(self)))


class Retriever(Protocol):
    index_cost: IndexCost

    def retrieve(self, query: str, k: int) -> Retrieval: ...
