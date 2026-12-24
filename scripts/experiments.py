import argparse
import shlex
import subprocess
import sys
from pathlib import Path

GRAPH = {"parts": "graph-nlp"}
CHAIN = {"base": "compress", "base.base": "graph-nlp", "base.weight": 0.5}
RERANKED = {"rerank": True, "pool": 30}
DENSE = {"parts": "graph-nlp,dense", "weights": "1,0.3", "k0": 10}
DEEP = 300

DEV = {
    "fusion-bm25-equal-dev": ("fusion", {"parts": "graph-nlp,bm25", "bm25.header": True}, None),
    "fusion-dense-equal-dev": ("fusion", {"parts": "graph-nlp,dense"}, None),
    "fusion-both-equal-dev": ("fusion", {"parts": "graph-nlp,bm25,dense", "bm25.header": True}, None),
    "fusion-bm25-dev": (
        "fusion",
        {"parts": "graph-nlp,bm25", "bm25.header": True, "weights": "1,0.05", "k0": 10},
        None,
    ),
    "fusion-dense-dev": ("fusion", DENSE, None),
    "fusion-both-dev": (
        "fusion",
        {"parts": "graph-nlp,bm25,dense", "bm25.header": True, "weights": "1,0.05,0.2", "k0": 10},
        None,
    ),
    "fusion-graph-compress-dev": ("compress", {"base": "graph-nlp", "weight": 0.5}, DEEP),
    "fusion-final-dev": ("null-gate", CHAIN, DEEP),
}
BLEND = {**RERANKED, "rerank_weight": 0.5, "k0": 10}
RERANK = {
    "fusion-graph-rerank-dev": ("fusion", {**GRAPH, **RERANKED}, None),
    "fusion-dense-rerank-dev": ("fusion", {**DENSE, **RERANKED}, None),
    "fusion-graph-blend-dev": ("fusion", {**GRAPH, **BLEND}, None),
    "fusion-dense-blend-dev": ("fusion", {**DENSE, **BLEND}, None),
    "fusion-graph-blend-test": ("fusion", {**GRAPH, **BLEND}, None),
}
TEST = {
    "fusion-bm25-equal-test": ("fusion", {"parts": "graph-nlp,bm25", "bm25.header": True}, None),
    "fusion-dense-test": ("fusion", DENSE, None),
    "fusion-graph-compress-test": ("compress", {"base": "graph-nlp", "weight": 0.5}, DEEP),
    "fusion-final-test": ("null-gate", CHAIN, DEEP),
}
ALL = {
    "fusion-all-bm25-all": ("bm25", {"header": True}, None),
    "fusion-all-graph-all": ("graph-nlp", {}, None),
    "fusion-final-all": ("null-gate", CHAIN, DEEP),
}
RERANK_CHAIN = {"base": "compress", "base.base": "rerank", "base.base.header": True}
EQUAL = {
    f"null-gate-compress-rerank-weight={weight}-{split}": (
        "null-gate",
        {**RERANK_CHAIN, "base.weight": weight},
        DEEP,
    )
    for weight in (0.85, 0.5)
    for split in ("dev", "test")
}
GROUPS = {"dev": DEV, "rerank": RERANK, "test": TEST, "all": ALL, "equal": EQUAL}


def command(run: str, retriever: str, params: dict, depth: int | None) -> list[str]:
    parts = ["mhrag", "eval", "--task", "fusion-report", "--retriever", retriever]
    parts += ["--split", run.rsplit("-", 1)[1], "--run", run]
    parts += ["--depth", str(depth)] if depth else []
    for name, value in params.items():
        text = str(value).lower() if isinstance(value, bool) else str(value)
        parts += ["--param", f"{name}={text}"]
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(description="прогоны отчёта по группам")
    parser.add_argument("groups", nargs="+", choices=list(GROUPS))
    parser.add_argument("--only", help="прогоны, в имени которых есть эта подстрока")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for group in args.groups:
        for run, (retriever, params, depth) in GROUPS[group].items():
            if args.only and args.only not in run:
                continue
            parts = command(run, retriever, params, depth)
            print(shlex.join(parts), flush=True)
            if not args.dry_run:
                code = subprocess.run([str(Path(sys.executable).parent / "mhrag"), *parts[1:]]).returncode
                if code:
                    sys.exit(code)


if __name__ == "__main__":
    main()
