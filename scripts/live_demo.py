import argparse
import json
import random
import sys
import textwrap
import time
from collections import defaultdict

from mhrag.answer import answer, is_correct, pack
from mhrag.chunking import build_chunks
from mhrag.cli import parse_param
from mhrag.config import ARTIFACTS_DIR
from mhrag.data import Question, load_articles, load_questions
from mhrag.protocol import Retrieval
from mhrag.registry import BuildContext, build_retriever
from mhrag.retrievers.null_gate import NullGate
from mhrag.split import select
from mhrag.tokens import build_context, count_tokens

DEFAULT_PARAMS = ["base=compress", "base.base=bm25", "base.base.header=true"]
TOKEN_FIELDS = ("retrieval_llm_tokens", "context_tokens", "answer_prompt_tokens", "answer_completion_tokens")
SAMPLE_SYSTEMS = {
    "bm25-header-k10": ("bm25", {"header": True}, 10, None),
    "null-gate-compress-B1000": (
        "null-gate",
        {"base": "compress", "base.base": "bm25", "base.base.header": True},
        None,
        1000,
    ),
}


def find_gate(retriever) -> NullGate | None:
    while retriever is not None:
        if isinstance(retriever, NullGate):
            return retriever
        retriever = getattr(retriever, "base", None)
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="живой прогон одного вопроса")
    parser.add_argument("question", nargs="?", help="текст вопроса")
    parser.add_argument("--qid", type=int, help="номер вопроса в MultiHopRAG.json")
    parser.add_argument("--retriever", default="null-gate")
    parser.add_argument("--param", type=parse_param, action="append", default=None, metavar="ИМЯ=ЗНАЧЕНИЕ")
    parser.add_argument("--k", type=int, default=None, help="сколько элементов отдать генератору")
    parser.add_argument("--budget", type=int, default=500, help="бюджет контекста в токенах, 0 без обрезки")
    parser.add_argument("--depth", type=int, default=300)
    parser.add_argument("--show", type=int, default=8, help="сколько элементов напечатать")
    parser.add_argument("--no-llm", action="store_true", help="не вызывать генератор")
    parser.add_argument("--task", default="query-econ")
    parser.add_argument("--sample", type=int, help="сквозной прогон на выборке такого размера")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.sample:
        return args
    if (args.question is None) == (args.qid is None):
        parser.error("нужен ровно один из вариантов: текст вопроса или --qid")
    return args


def stratified(questions: list[Question], size: int, seed: int) -> list[Question]:
    groups = defaultdict(list)
    for question in questions:
        groups[question.question_type].append(question)
    rng = random.Random(seed)
    chosen = []
    for name in sorted(groups):
        share = round(size * len(groups[name]) / len(questions))
        chosen += rng.sample(groups[name], min(share, len(groups[name])))
    return sorted(chosen, key=lambda question: question.qid)


def run_sample(args: argparse.Namespace) -> None:
    articles = load_articles()
    ctx = BuildContext(articles, build_chunks(articles), ARTIFACTS_DIR / args.task)
    questions = stratified(select(load_questions(), args.split), args.sample, args.seed)
    rows = []
    for system, (name, params, k, budget) in SAMPLE_SYSTEMS.items():
        retriever = build_retriever(name, ctx, params)
        for number, question in enumerate(questions, start=1):
            result = retriever.retrieve(question.query, k or args.depth)
            reply = answer(ctx.llm, question.query, result, budget)
            context = 0 if result.abstain else count_tokens(build_context(pack(result.items, budget)))
            rows.append(
                {
                    "system": system,
                    "qid": question.qid,
                    "question_type": question.question_type,
                    "abstain": result.abstain,
                    "answer": reply.text,
                    "gold": question.answer,
                    "correct": is_correct(reply.text, question.answer),
                    "retrieval_llm_tokens": result.retrieval_llm_tokens,
                    "context_tokens": context,
                    "answer_prompt_tokens": reply.answer_prompt_tokens,
                    "answer_completion_tokens": reply.answer_completion_tokens,
                    "cached": reply.cached,
                }
            )
            progress = f"{number}/{len(questions)} qid={question.qid} ok={rows[-1]['correct']}"
            print(system, progress, flush=True)
    summary = summarize_sample(rows)
    target = ARTIFACTS_DIR / args.task / f"e2e-sample-{args.split}-{args.sample}.json"
    target.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(target)


def summarize_sample(rows: list[dict]) -> dict:
    summary = {}
    for system in dict.fromkeys(row["system"] for row in rows):
        own = [row for row in rows if row["system"] == system]
        groups = defaultdict(list)
        for row in own:
            groups[row["question_type"]].append(row["correct"])
        tokens = {name: round(sum(row[name] for row in own) / len(own), 1) for name in TOKEN_FIELDS}
        spent = ("retrieval_llm_tokens", "answer_prompt_tokens", "answer_completion_tokens")
        tokens["total_tokens"] = round(sum(tokens[name] for name in spent), 1)
        summary[system] = {
            "questions": len(own),
            "accuracy": round(sum(row["correct"] for row in own) / len(own), 4),
            "accuracy_by_type": {name: round(sum(v) / len(v), 4) for name, v in sorted(groups.items())},
            "abstained": sum(row["abstain"] for row in own),
            "llm_calls": sum(not row["abstain"] for row in own),
            **tokens,
        }
    return summary


def main() -> None:
    args = parse_args()
    if args.sample:
        run_sample(args)
        return
    started = time.perf_counter()
    params = dict(args.param or [parse_param(text) for text in DEFAULT_PARAMS])
    question = load_questions()[args.qid] if args.qid is not None else None
    query = question.query if question else args.question
    articles = load_articles()
    ctx = BuildContext(articles, build_chunks(articles), ARTIFACTS_DIR / args.task)
    retriever = build_retriever(args.retriever, ctx, params)
    built = time.perf_counter()

    print(f"Вопрос: {query}")
    if question:
        print(f"qid {question.qid}, тип {question.question_type}")
    print(f"Поисковик: {args.retriever} {params}")

    gate = find_gate(retriever)
    search_started = time.perf_counter()
    if gate is not None and gate is retriever:
        decision, result = gate.decide(query, args.depth)
        print(f"Источники в вопросе: {', '.join(decision.sources) or 'нет'}")
        print(f"Чужие издания: {', '.join(decision.foreign) or 'нет'}")
        print(f"Сущности, которых нет в корпусе: {', '.join(decision.missing) or 'нет'}")
        print(f"Отказ: {'да, ' + ', '.join(decision.reasons) if decision.abstain else 'нет'}")
    else:
        result = retriever.retrieve(query, args.depth)
        print(f"Отказ: {'да' if result.abstain else 'нет'}")
    search_ms = (time.perf_counter() - search_started) * 1000

    items = [] if result.abstain else list(result.items)
    if args.k:
        items = items[: args.k]
    budget = args.budget or None
    sent = build_context(pack(items, budget))
    shown = 0
    for rank, item in enumerate(items, start=1):
        if shown >= args.show:
            print(f"  ... всего элементов {len(items)}")
            break
        body = textwrap.shorten(item.text.replace("\n", " "), 220)
        size = count_tokens(item.text)
        print(f"  {rank:>2}. score={item.score:.3f} doc={item.doc_id} tokens={size}: {body}")
        shown += 1

    if args.no_llm:
        reply = None
        print("Ответ: генератор не вызывался")
    else:
        trimmed = Retrieval(items, result.retrieval_llm_tokens, result.abstain)
        reply = answer(ctx.llm, query, trimmed, budget)
        print(f"Ответ: {reply.text}{' (из кэша)' if reply.cached else ''}")
    if question:
        match = reply is not None and is_correct(reply.text, question.answer)
        verdict = "" if reply is None else f", совпадает: {'да' if match else 'нет'}"
        print(f"Эталон: {question.answer}{verdict}")

    prompt = reply.answer_prompt_tokens if reply else 0
    completion = reply.answer_completion_tokens if reply else 0
    context_tokens = count_tokens(sent) if items else 0
    print("Токены:")
    print(f"  retrieval_llm_tokens     {result.retrieval_llm_tokens}")
    print(f"  context_tokens           {context_tokens}")
    print(f"  answer_prompt_tokens     {prompt}")
    print(f"  answer_completion_tokens {completion}")
    print(f"  всего                    {result.retrieval_llm_tokens + prompt + completion}")
    total = time.perf_counter() - started
    timing = f"сборка {built - started:.1f} с, поиск {search_ms:.0f} мс, всего {total:.1f} с"
    print(f"Время: {timing}", file=sys.stderr)


if __name__ == "__main__":
    main()
