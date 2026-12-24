import argparse
import json
from dataclasses import asdict
from pathlib import Path

from mhrag.chunking import build_chunks, evidence_containment
from mhrag.config import ARTIFACTS_DIR, BUDGETS, CHUNK_OVERLAP, CHUNK_SIZE, DEPTH, KS, RESULTS_DIR
from mhrag.data import fetch, load_articles, load_questions
from mhrag.registry import BuildContext, build_retriever, retriever_names
from mhrag.runner import evaluate, markdown_table, run_name, save_run
from mhrag.split import SPLITS, make_split, save_split, select

TABLE_COLUMNS = (
    "evidence_recall@B1000,query_tokens@B1000,"
    "evidence_recall@10,full_recall@10,hits@4,hits@10,mrr@10,map@10,query_tokens@4,query_tokens@10"
)


def parse_param(text: str) -> tuple[str, object]:
    name, separator, value = text.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError(f"ожидается имя=значение, получено {text}")
    try:
        return name, json.loads(value)
    except json.JSONDecodeError:
        return name, value


def run_fetch(args: argparse.Namespace) -> None:
    print("скачано:", ", ".join(fetch()) or "ничего, файлы уже на месте")


def run_split(args: argparse.Namespace) -> None:
    split = make_split(load_questions())
    save_split(split)
    print(f"dev {len(split['dev'])}, test {len(split['test'])}")


def run_chunks(args: argparse.Namespace) -> None:
    import pandas as pd

    table = build_chunks(load_articles(), args.chunk_size, args.chunk_overlap)
    questions = load_questions()
    target = ARTIFACTS_DIR / args.task
    target.mkdir(parents=True, exist_ok=True)
    for name, rows in (("chunks", table.chunks), ("sentences", table.sentences)):
        pd.DataFrame(map(asdict, rows)).to_parquet(target / f"{name}.parquet", index=False)
        print(f"{name}: {len(rows)}, целиком содержат {evidence_containment(rows, questions):.4f} фактов")


def run_list(args: argparse.Namespace) -> None:
    print("\n".join(retriever_names()))


def run_eval(args: argparse.Namespace) -> None:
    params = dict(args.param)
    articles = load_articles()
    artifacts = ARTIFACTS_DIR / args.task
    table = build_chunks(articles, args.chunk_size, args.chunk_overlap)
    retriever = build_retriever(args.retriever, BuildContext(articles, table, artifacts), params)
    result = evaluate(retriever, select(load_questions(), args.split), args.depth)
    config = {
        "retriever": args.retriever,
        "params": params,
        "split": args.split,
        "depth": args.depth,
        "ks": KS,
        "budgets": BUDGETS,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
    }
    run = args.run or run_name(args.retriever, args.split, params)
    path = save_run(result, run, config, RESULTS_DIR if not args.draft else artifacts / "drafts", artifacts)
    print(markdown_table([path], TABLE_COLUMNS.split(",")))
    print(path)


def run_table(args: argparse.Namespace) -> None:
    print(
        markdown_table([RESULTS_DIR / f"{Path(run).stem}.json" for run in args.runs], args.columns.split(","))
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mhrag")
    commands = parser.add_subparsers(required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--task", default="foundation", help="подпапка artifacts/ для кэшей и дампов")
    common.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    common.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP)

    commands.add_parser("fetch", help="скачать датасет").set_defaults(run_command=run_fetch)
    commands.add_parser("split", help="пересобрать dev/test").set_defaults(run_command=run_split)
    commands.add_parser("list", help="список поисковиков").set_defaults(run_command=run_list)
    chunks = commands.add_parser("chunks", parents=[common], help="таблицы чанков и предложений")
    chunks.set_defaults(run_command=run_chunks)

    evaluation = commands.add_parser("eval", parents=[common], help="прогнать поисковик")
    evaluation.add_argument("--retriever", required=True)
    evaluation.add_argument("--split", choices=SPLITS, default="dev")
    evaluation.add_argument("--param", type=parse_param, action="append", default=[], metavar="ИМЯ=ЗНАЧЕНИЕ")
    evaluation.add_argument("--depth", type=int, default=DEPTH, help="сколько элементов просить у поисковика")
    evaluation.add_argument("--run", help="имя прогона вместо автоматического")
    evaluation.add_argument("--draft", action="store_true", help="сводку писать в artifacts, а не в results")
    evaluation.set_defaults(run_command=run_eval)

    table = commands.add_parser("table", help="таблица markdown по сводкам")
    table.add_argument("runs", nargs="+")
    table.add_argument("--columns", default=TABLE_COLUMNS)
    table.set_defaults(run_command=run_table)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.run_command(args)
