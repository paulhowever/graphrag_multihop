import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from mhrag.llm import LLMClient
from mhrag.protocol import Item, Retrieval
from mhrag.tokens import SEPARATOR, build_context, count_tokens, truncate

ABSTAIN_ANSWER = "Insufficient information."
STAGE = "answer"
MAX_TOKENS = 48
INSTRUCTION = (
    "Answer the question using only the news excerpts below. "
    "Reply with the answer only: a name, a short phrase, or Yes/No. "
    f"If the excerpts do not contain the answer, reply exactly: {ABSTAIN_ANSWER}"
)


@dataclass(frozen=True)
class Answer:
    text: str
    answer_prompt_tokens: int = 0
    answer_completion_tokens: int = 0
    cached: bool = False
    abstained: bool = False
    finish_reason: str | None = None


def pack(items: Sequence[Item], budget: int | None) -> list[Item]:
    if budget is None:
        return list(items)
    packed = []
    for item in items:
        context = build_context([*packed, item])
        if count_tokens(context) <= budget:
            packed.append(item)
            continue
        head = truncate(context, budget)[len(build_context(packed) + SEPARATOR) if packed else 0 :]
        if head.strip():
            packed.append(Item(text=head, doc_id=item.doc_id, score=item.score, chunk_id=item.chunk_id))
        break
    return packed


def build_prompt(query: str, items: Sequence[Item], budget: int | None = None) -> str:
    context = build_context(pack(items, budget))
    return f"{INSTRUCTION}\n\nExcerpts:\n{context}\n\nQuestion: {query}\nAnswer:"


def is_rate_limit(error: Exception) -> bool:
    return getattr(error, "status_code", None) == 429 or "RateLimit" in type(error).__name__


def chat_with_retry(
    llm: LLMClient,
    messages: list[dict],
    attempts: int = 8,
    wait: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
    **params,
):
    for attempt in range(attempts):
        try:
            return llm.chat(messages, stage=STAGE, **params)
        except Exception as error:
            if not is_rate_limit(error) or attempt == attempts - 1:
                raise
            sleep(wait * (attempt + 1))
    raise RuntimeError("недостижимо")


def clean_answer(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return text.removeprefix("Answer:").strip()


def answer(
    llm: LLMClient,
    query: str,
    retrieval: Retrieval,
    budget: int | None = None,
    max_tokens: int = MAX_TOKENS,
    sleep: Callable[[float], None] = time.sleep,
) -> Answer:
    if retrieval.abstain or not retrieval.items:
        return Answer(ABSTAIN_ANSWER, abstained=True)
    messages = [{"role": "user", "content": build_prompt(query, retrieval.items, budget)}]
    reply = chat_with_retry(llm, messages, sleep=sleep, max_tokens=max_tokens)
    return Answer(
        text=clean_answer(reply.text),
        answer_prompt_tokens=reply.prompt_tokens,
        answer_completion_tokens=reply.completion_tokens,
        cached=reply.cached,
        finish_reason=reply.finish_reason,
    )


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", text.lower())).strip()


def is_correct(prediction: str, gold: str) -> bool:
    predicted, expected = normalize(prediction), normalize(gold)
    if not expected:
        return False
    if expected in {"yes", "no"}:
        return predicted.split(" ")[:1] == [expected]
    return expected in predicted
