import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from mhrag.data import Article
from mhrag.llm import LLMClient
from mhrag.protocol import Item, Retrieval
from mhrag.tokens import SEPARATOR, build_context, count_tokens, truncate

ABSTAIN_ANSWER = "Insufficient information."
STAGE = "answer"


@dataclass(frozen=True)
class Prompt:
    instruction: str
    labelled: bool = False
    max_tokens: int = 48


BRIEF = "Reply with the answer only: a name, a short phrase, or Yes/No. "
BY_SOURCE = (
    "Answer the question using only the news excerpts below. "
    "They are grouped by article; each group starts with its publication and date. "
)
PROMPTS = {
    "plain": Prompt(
        "Answer the question using only the news excerpts below. "
        + BRIEF
        + f"If the excerpts do not contain the answer, reply exactly: {ABSTAIN_ANSWER}"
    ),
    "sources": Prompt(
        BY_SOURCE + BRIEF + f"If the excerpts do not contain the answer, reply exactly: {ABSTAIN_ANSWER}",
        labelled=True,
    ),
    "decide": Prompt(
        BY_SOURCE
        + BRIEF
        + "If the question compares articles or asks whether something changed or stayed consistent, "
        "judge each claim against the excerpts of the named publication and commit to Yes or No: "
        "Yes only if every part of the question holds, otherwise No. "
        f"Reply exactly {ABSTAIN_ANSWER} only if the excerpts have nothing about the people, "
        "companies or events in the question.",
        labelled=True,
    ),
    "reason": Prompt(
        BY_SOURCE
        + "First write one short sentence per named publication: what its excerpts say on the question. "
        "Then write a last line in the form 'Answer: ...' with a name, a short phrase, or Yes/No. "
        "For a question that compares articles or asks about a change, commit to Yes or No. "
        f"Write 'Answer: {ABSTAIN_ANSWER}' only if the excerpts have nothing about the people, "
        "companies or events in the question.",
        labelled=True,
        max_tokens=256,
    ),
}
DEFAULT_PROMPT = "reason"


@dataclass(frozen=True)
class Answer:
    text: str
    answer_prompt_tokens: int = 0
    answer_completion_tokens: int = 0
    cached: bool = False
    abstained: bool = False
    finish_reason: str | None = None
    reasoning: str = ""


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


def article_labels(articles: Iterable[Article]) -> dict[int, str]:
    return {article.doc_id: f"{article.source}, {article.published_at[:10]}" for article in articles}


def group_by_article(items: Sequence[Item], labels: Mapping[int, str]) -> str:
    groups: dict[int | None, list[str]] = {}
    for item in items:
        groups.setdefault(item.doc_id, []).append(item.text)
    blocks = []
    for doc_id, texts in groups.items():
        header = [f"[{labels[doc_id]}]"] if doc_id in labels else []
        blocks.append("\n".join([*header, *texts]))
    return SEPARATOR.join(blocks)


def build_prompt(
    query: str,
    items: Sequence[Item],
    budget: int | None = None,
    prompt: str = DEFAULT_PROMPT,
    labels: Mapping[int, str] | None = None,
) -> str:
    chosen = PROMPTS[prompt]
    packed = pack(items, budget)
    context = group_by_article(packed, labels or {}) if chosen.labelled else build_context(packed)
    ending = "" if prompt == "reason" else "\nAnswer:"
    return f"{chosen.instruction}\n\nExcerpts:\n{context}\n\nQuestion: {query}{ending}"


def is_rate_limit(error: Exception) -> bool:
    return getattr(error, "status_code", None) == 429 or "RateLimit" in type(error).__name__


def chat_with_retry(
    llm: LLMClient,
    messages: list[dict],
    attempts: int = 12,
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


def split_reply(text: str) -> tuple[str, str]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    reasoning, _, final = text.rpartition("Answer:")
    return reasoning.strip(" *\n"), final.strip(" *\n")


def answer(
    llm: LLMClient,
    query: str,
    retrieval: Retrieval,
    budget: int | None = None,
    prompt: str = DEFAULT_PROMPT,
    labels: Mapping[int, str] | None = None,
    max_tokens: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Answer:
    if retrieval.abstain or not retrieval.items:
        return Answer(ABSTAIN_ANSWER, abstained=True)
    messages = [{"role": "user", "content": build_prompt(query, retrieval.items, budget, prompt, labels)}]
    reply = chat_with_retry(llm, messages, sleep=sleep, max_tokens=max_tokens or PROMPTS[prompt].max_tokens)
    reasoning, final = split_reply(reply.text)
    return Answer(
        text=final,
        answer_prompt_tokens=reply.prompt_tokens,
        answer_completion_tokens=reply.completion_tokens,
        cached=reply.cached,
        finish_reason=reply.finish_reason,
        reasoning=reasoning,
    )


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", text.lower())).strip()


def is_correct(prediction: str, gold: str) -> bool:
    predicted, expected = normalize(prediction), normalize(gold)
    if not expected:
        return False
    if expected in {"yes", "no"}:
        return predicted.split(" ")[:1] == [expected]
    return f" {expected}" in f" {predicted}"
