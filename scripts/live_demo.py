import argparse
import json
import random
import shlex
import sys
import tempfile
import textwrap
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from mhrag.answer import DEFAULT_PROMPT, PROMPTS, answer, article_labels, is_correct, pack
from mhrag.chunking import build_chunks
from mhrag.cli import parse_param
from mhrag.config import ARTIFACTS_DIR, RESULTS_DIR
from mhrag.data import Question, load_articles, load_questions
from mhrag.llm import LLMClient
from mhrag.protocol import Retrieval
from mhrag.registry import BuildContext, build_retriever
from mhrag.retrievers.null_gate import NullGate
from mhrag.split import select
from mhrag.tokens import build_context, count_tokens

DEFAULT_PARAMS = ["base=compress", "base.base=graph-nlp", "base.weight=0.5"]
TOKEN_FIELDS = ("retrieval_llm_tokens", "context_tokens", "answer_prompt_tokens", "answer_completion_tokens")
REFUSED_SECONDS = 5
LOCAL_WAIT = 60
LOCAL = "LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:3b LLM_API_KEY=local"
GRAPH_CHAIN = {"base": "compress", "base.base": "graph-nlp", "base.weight": 0.5}
SOURCE_SPREAD = {"base.diversity": 0.02, "base.diversity_by": "source"}
SAMPLE_SYSTEMS = {
    "bm25-header-k10": ("bm25", {"header": True}, 10, None),
    "bm25-compress-B1000": (
        "null-gate",
        {"base": "compress", "base.base": "bm25", "base.base.header": True},
        None,
        1000,
    ),
    "graph-B1000": ("null-gate", GRAPH_CHAIN, None, 1000),
    "graph-spread-B1000": ("null-gate", GRAPH_CHAIN | SOURCE_SPREAD, None, 1000),
    "graph-nogate-B1000": ("compress", {"base": "graph-nlp", "weight": 0.5}, None, 1000),
}


def find_gate(retriever) -> NullGate | None:
    while retriever is not None:
        if isinstance(retriever, NullGate):
            return retriever
        retriever = getattr(retriever, "base", None)
    return None


def within(seconds: float, call: Callable):
    outcome = {}

    def work() -> None:
        try:
            outcome["value"] = call()
        except Exception as error:
            outcome["error"] = error

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise TimeoutError(f"нет ответа за {seconds:.0f} с")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="живой прогон одного вопроса")
    parser.add_argument("question", nargs="?", help="текст вопроса")
    parser.add_argument("--qid", type=int, help="номер вопроса в MultiHopRAG.json")
    parser.add_argument("--retriever", default="null-gate")
    parser.add_argument("--param", type=parse_param, action="append", default=None, metavar="ИМЯ=ЗНАЧЕНИЕ")
    parser.add_argument("--k", type=int, default=None, help="сколько элементов отдать генератору")
    parser.add_argument("--budget", type=int, default=1000, help="бюджет контекста в токенах, 0 без обрезки")
    parser.add_argument("--depth", type=int, default=300)
    parser.add_argument("--show", type=int, default=8, help="сколько элементов напечатать")
    parser.add_argument("--wait", type=float, default=25, help="сколько секунд ждать ответа генератора")
    parser.add_argument("--fresh", action="store_true", help="спросить генератор заново, минуя кэш ответов")
    parser.add_argument("--no-llm", action="store_true", help="не вызывать генератор")
    parser.add_argument("--task", default="fusion-report")
    parser.add_argument("--sample", type=int, help="сквозной прогон на выборке такого размера")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--system", choices=list(SAMPLE_SYSTEMS), default="graph-B1000")
    parser.add_argument("--types", help="типы вопросов выборки через запятую, например temporal_query")
    parser.add_argument("--prompt", choices=list(PROMPTS), default=DEFAULT_PROMPT)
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


def sample_name(args: argparse.Namespace) -> str:
    return f"e2e-{args.system}-{args.prompt}-{args.split}-{args.sample}"


def read_rows(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    return {row["qid"]: row for row in map(json.loads, path.read_text("utf-8").splitlines())}


def run_sample(args: argparse.Namespace) -> None:
    articles = load_articles()
    ctx = BuildContext(articles, build_chunks(articles), ARTIFACTS_DIR / args.task)
    labels = article_labels(articles)
    questions = stratified(select(load_questions(), args.split), args.sample, args.seed)
    types = args.types.split(",") if args.types else sorted({q.question_type for q in questions})
    name, params, k, budget = SAMPLE_SYSTEMS[args.system]
    retriever = build_retriever(name, ctx, params)
    path = ARTIFACTS_DIR / args.task / f"{sample_name(args)}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = read_rows(path)
    chosen = [question for question in questions if question.question_type in types]
    for number, question in enumerate(chosen, start=1):
        if question.qid in done:
            continue
        result = retriever.retrieve(question.query, k or args.depth)
        reply = answer(ctx.llm, question.query, result, budget, prompt=args.prompt, labels=labels)
        row = {
            "qid": question.qid,
            "question_type": question.question_type,
            "abstain": result.abstain,
            "answer": reply.text,
            "gold": question.answer,
            "retrieval_llm_tokens": result.retrieval_llm_tokens,
            "context_tokens": 0
            if result.abstain
            else count_tokens(build_context(pack(result.items, budget))),
            "answer_prompt_tokens": reply.answer_prompt_tokens,
            "answer_completion_tokens": reply.answer_completion_tokens,
            "finish_reason": reply.finish_reason,
        }
        done[question.qid] = row
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"{number}/{len(chosen)} qid={question.qid} {reply.text[:60]!r} / {question.answer}", flush=True
        )
    rows = [done[question.qid] for question in chosen]
    summary = {
        "run": sample_name(args),
        "config": {
            "system": args.system,
            "retriever": name,
            "params": params,
            "k": k,
            "budget": budget,
            "prompt": args.prompt,
            "model": ctx.llm.model,
            "split": args.split,
            "sample": args.sample,
            "seed": args.seed,
        },
        **summarize_sample(rows),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    kinds = "-" + "-".join(kind.removesuffix("_query") for kind in types) if args.types else ""
    target = RESULTS_DIR / f"{summary['run']}{kinds}.json"
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(target)


def summarize_sample(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_type"]].append(row)
    return {
        "overall": summarize_rows(rows),
        "by_type": {name: summarize_rows(own) for name, own in sorted(groups.items())},
    }


def summarize_rows(rows: list[dict]) -> dict:
    tokens = {name: round(sum(row[name] for row in rows) / len(rows), 1) for name in TOKEN_FIELDS}
    spent = ("retrieval_llm_tokens", "answer_prompt_tokens", "answer_completion_tokens")
    tokens["total_tokens"] = round(sum(row[name] for row in rows for name in spent) / len(rows), 1)
    correct = [is_correct(row["answer"], row["gold"]) for row in rows]
    return {
        "questions": len(rows),
        "correct": sum(correct),
        "accuracy": round(sum(correct) / len(rows), 4),
        "abstained": sum(row["abstain"] for row in rows),
        "insufficient": sum("insufficient" in row["answer"].lower() for row in rows),
        "llm_calls": sum(not row["abstain"] for row in rows),
        **tokens,
    }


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
        labels = article_labels(articles)
        llm = LLMClient.from_env(Path(tempfile.mkdtemp())) if args.fresh else ctx.llm
        llm.patience = min(REFUSED_SECONDS, args.wait)
        try:
            reply = within(
                args.wait, lambda: answer(llm, query, trimmed, budget, prompt=args.prompt, labels=labels)
            )
            if reply.reasoning:
                print(f"Разбор: {reply.reasoning}")
            print(f"Ответ: {reply.text}{' (из кэша)' if reply.cached else ''}")
        except Exception as error:
            reply = None
            print(f"Ответ: генератор недоступен ({type(error).__name__}), поиск выше от него не зависит")
            print(f"Запасной вариант: {LOCAL} uv run python {shlex.join(sys.argv)} --wait {LOCAL_WAIT}")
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
