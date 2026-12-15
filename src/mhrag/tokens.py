from collections.abc import Sequence
from functools import cache

import tiktoken

from mhrag.protocol import Item, Retrieval

ENCODING = "cl100k_base"
SEPARATOR = "\n\n"


@cache
def get_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING)


def count_tokens(text: str) -> int:
    return len(get_encoding().encode_ordinary(text))


def truncate(text: str, budget: int) -> str:
    tokens = get_encoding().encode_ordinary(text)
    if len(tokens) <= budget:
        return text
    return get_encoding().decode_bytes(tokens[:budget]).decode("utf-8", errors="ignore")


def build_context(items: Sequence[Item]) -> str:
    return SEPARATOR.join(item.text for item in items)


def visible_texts(items: Sequence[Item], budget: int) -> list[str]:
    left = len(truncate(build_context(items), budget))
    texts = []
    for item in items:
        if left <= 0:
            break
        texts.append(item.text[:left])
        left -= len(item.text) + len(SEPARATOR)
    return texts


def usage_at(result: Retrieval, ks: Sequence[int], budgets: Sequence[int]) -> dict[str, int]:
    llm_tokens = result.retrieval_llm_tokens
    items = [] if result.abstain else result.items
    total = count_tokens(build_context(items)) if budgets else 0
    context = {f"@{k}": count_tokens(build_context(items[:k])) for k in ks}
    context |= {f"@B{budget}": min(budget, total) for budget in budgets}
    usage = {"retrieval_llm_tokens": llm_tokens}
    for point, tokens in context.items():
        usage[f"context_tokens{point}"] = tokens
        usage[f"query_tokens{point}"] = llm_tokens + tokens
    return usage
