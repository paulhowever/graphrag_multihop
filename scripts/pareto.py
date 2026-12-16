import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator, NullLocator

from mhrag.config import RESULTS_DIR, ROOT

CHARTS_DIR = ROOT / "report" / "charts"
LEVELS = ("@B250", "@B500", "@4", "@B1000", "@B2000", "@10", "@B4000")
RECALL = "evidence_recall"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = {"baseline": "#a3a3a3", "graph": "#257de0", "compressed": "#f47230", "llm": "#00b894"}
FAMILIES = {
    "baseline": "обычный RAG",
    "graph": "граф",
    "compressed": "граф + сжатие",
    "llm": "граф от LLM",
}
LABELED = {
    "bm25-header=True-test": "bm25",
    "rerank-header=True-test": "rerank",
    "graph-nlp-test": "graph-nlp",
    "fusion-final-test": "итоговая цепочка",
}
ENDS = {
    "fusion-final-test": ("итоговая цепочка", 8),
    "graph-nlp-test": ("graph-nlp", -2),
    "rerank-header=True-test": ("rerank", 3),
    "bm25-header=True-test": ("bm25", -6),
    "graph-llm-test": ("graph-llm", -17),
}
TYPES = {"comparison_query": "comparison", "inference_query": "inference", "temporal_query": "temporal"}
STEPS = [
    ("graph-nlp-step0-lexical-dev", "BM25 с заголовком"),
    ("graph-nlp-step1-words-dev", "+ окончания, шаблоны"),
    ("graph-nlp-step2-sources-dev", "+ источники"),
    ("graph-nlp-step3-dates-dev", "+ даты"),
    ("graph-nlp-step4-coverage-dev", "+ покрытие"),
    ("graph-nlp-step5-clauses-dev", "+ части вопроса"),
    ("graph-nlp-step6-bridge-dev", "+ связующие сущности"),
    ("graph-nlp-dev", "+ PageRank"),
]
REMOVED = [
    ("graph-nlp-without-clauses-dev", "части вопроса"),
    ("graph-nlp-without-sources-dev", "источники"),
    ("graph-nlp-without-words-dev", "окончания, шаблоны"),
    ("graph-nlp-without-bridge-dev", "связующие сущности"),
    ("graph-nlp-without-coverage-dev", "покрытие"),
    ("graph-nlp-without-dates-dev", "даты"),
    ("graph-nlp-step6-bridge-dev", "PageRank"),
]
MIXES = [
    ("fusion-both-dev", "bm25 + dense, малый вес"),
    ("fusion-dense-dev", "dense, малый вес"),
    ("fusion-bm25-dev", "bm25, малый вес"),
    ("fusion-bm25-equal-dev", "bm25, равный вес"),
    ("fusion-both-equal-dev", "bm25 + dense, равный вес"),
    ("fusion-dense-equal-dev", "dense, равный вес"),
    ("fusion-dense-blend-dev", "dense + половина кросс-энкодера"),
    ("fusion-graph-blend-dev", "половина кросс-энкодера"),
    ("fusion-graph-rerank-dev", "только кросс-энкодер"),
    ("fusion-dense-rerank-dev", "dense, затем кросс-энкодер"),
]

ANSWERS = [
    ("e2e-bm25-header-k10-plain-dev-150", "BM25, 10 чанков, простой промпт", "#a3a3a3"),
    ("e2e-graph-B1000-plain-dev-150", "граф + сжатие, простой промпт", "#9dc8f7"),
    ("e2e-graph-B1000-reason-dev-150", "граф + сжатие, разбор по изданиям", "#257de0"),
]


@dataclass(frozen=True)
class Point:
    run: str
    level: str
    x: float
    y: float


def front(points: Iterable[Point]) -> list[Point]:
    kept = []
    for point in sorted(points, key=lambda p: (p.x, -p.y, p.run, p.level)):
        if not kept or point.y > kept[-1].y:
            kept.append(point)
    return kept


def load_runs(folder: Path, split: str) -> dict[str, dict]:
    runs = {}
    for path in sorted(folder.glob("*.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if "metrics" in summary and summary["config"]["split"] == split:
            runs[path.stem] = summary
    return runs


def family(summary: dict) -> str:
    config = json.dumps([summary["config"]["retriever"], summary["config"]["params"]])
    if "graph-llm" in config:
        return "graph" if summary["config"]["params"].get("variant") == "none" else "llm"
    if "graph-nlp" in config:
        return "compressed" if "compress" in config else "graph"
    return "baseline"


def run_points(run: str, summary: dict) -> list[Point]:
    metrics, tokens = summary["metrics"]["overall"], summary["tokens"]["overall"]
    found = [
        Point(run, level, tokens[f"query_tokens{level}"], metrics[f"{RECALL}{level}"])
        for level in LEVELS
        if f"{RECALL}{level}" in metrics
    ]
    return sorted(found, key=lambda p: p.x)


def quality_points(runs: dict[str, dict]) -> list[Point]:
    return [point for run, summary in runs.items() for point in run_points(run, summary)]


def index_tokens(summary: dict) -> int:
    cost = summary["index_cost"]
    return cost["index_llm_prompt_tokens"] + cost["index_llm_completion_tokens"]


def style() -> None:
    matplotlib.use("Agg")
    plt.rcParams.update(
        {
            "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 9,
            "svg.hashsalt": "mhrag",
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
        }
    )


def save(figure, name: str, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / f"{name}.svg", bbox_inches="tight", metadata={"Date": None, "Creator": None})
    plt.close(figure)
    print(folder / f"{name}.svg")


def write(axes, text: str, xy, offset=(6, 0), **params):
    box = {"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.9}
    style = {"fontsize": 8, "color": INK, "va": "center", "bbox": box, "zorder": 6, **params}
    axes.annotate(text, xy, xytext=offset, textcoords="offset points", **style)


def dot(axes, x, y, color, size=6, **params):
    axes.plot(x, y, "o", color=color, ms=size, mec="white", mew=1.2, **params)


def tokens_chart(runs: dict[str, dict], folder: Path) -> list[Point]:
    figure, axes = plt.subplots(figsize=(7.2, 3.9))
    for run, summary in sorted(runs.items(), key=lambda pair: list(COLORS).index(family(pair[1]))):
        kind = family(summary)
        named = run in LABELED or kind == "llm"
        points = run_points(run, summary)
        xs, ys = [p.x for p in points], [p.y for p in points]
        color = COLORS[kind]
        axes.plot(xs, ys, color=color, lw=1.8 if named else 0.7, alpha=1 if named else 0.45, zorder=2)
        dot(axes, xs, ys, color, 6 if named else 3.5, alpha=1 if named else 0.5, zorder=3)
    best = front(quality_points(runs))
    axes.plot([p.x for p in best], [p.y for p in best], color=INK, lw=0.9, ls=(0, (5, 3)), zorder=1)
    axes.plot([p.x for p in best], [p.y for p in best], "o", ms=8, mfc="none", mec=INK, mew=0.8, zorder=5)
    for run, name in ENDS.items():
        if run in runs:
            last = run_points(run, runs[run])[-1]
            write(axes, name[0], (4250, last.y), (4, name[1]), bbox=None)
    for run, summary in runs.items():
        if family(summary) == "llm" and run not in ENDS:
            last = run_points(run, summary)[-1]
            write(axes, run.removesuffix("-test"), (last.x, last.y), (9, 0), bbox=None)
    if {"rerank-header=True-test", "fusion-final-test"} <= runs.keys():
        points = {(p.run, p.level): p for p in quality_points(runs)}
        rival, ours = points["rerank-header=True-test", "@10"], points["fusion-final-test", "@B1000"]
        axes.plot([0, rival.x], [rival.y] * 2, color=MUTED, lw=1.1, ls=(0, (6, 4)), zorder=1)
        write(axes, f"rerank@10: {rival.y:.3f} за {rival.x:.0f} токенов", (100, rival.y), (2, 7), bbox=None)
        write(
            axes,
            f"итог: {ours.y:.3f} за {ours.x:.0f} токенов",
            (ours.x, ours.y),
            (-8, 12),
            ha="right",
            bbox=None,
        )
    axes.set_xscale("log")
    axes.set_xticks([100, 250, 500, 1000, 2000, 4000])
    axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}"))
    axes.xaxis.set_minor_locator(NullLocator())
    axes.set_xlim(95, 8200)
    axes.set_ylim(0, 0.9)
    axes.grid(True)
    axes.set_xlabel("токенов на запрос в среднем, логарифмическая шкала")
    axes.set_ylabel("полнота фактов")
    kinds = [kind for kind in COLORS if any(family(s) == kind for s in runs.values())]
    handles = [Line2D([], [], color=COLORS[k], marker="o", mec="white", label=FAMILIES[k]) for k in kinds]
    handles.append(
        Line2D([], [], color=INK, ls=(0, (5, 3)), lw=1.1, marker="o", mfc="none", label="фронт Парето")
    )
    axes.legend(handles=handles, loc="lower right", fontsize=8)
    save(figure, "pareto_tokens", folder)
    return best


def compact(value: float, _=None) -> str:
    if value >= 1e6:
        return f"{value / 1e6:g} млн"
    return f"{value / 1e3:g} тыс." if value >= 1e3 else f"{value:g}"


def index_chart(runs: dict[str, dict], folder: Path) -> list[Point]:
    whole = {run: s for run, s in runs.items() if "compress" not in json.dumps(s["config"])}
    points = [
        Point(r, "@10", index_tokens(s), s["metrics"]["overall"][f"{RECALL}@10"]) for r, s in whole.items()
    ]
    figure, axes = plt.subplots(figsize=(7.2, 2.1))
    best = front(points)
    for point in points:
        kind = family(whole[point.run])
        dot(axes, point.x, point.y, COLORS[kind], 9 if point in best else 7, clip_on=False, zorder=3)
        if point.run in LABELED or kind == "llm":
            name = LABELED.get(point.run, point.run.removesuffix("-test"))
            shift = {"rerank": 4, "bm25": -4, "graph-nlp": -6}.get(name, 0)
            write(
                axes,
                f"{name}: {point.y:.3f}",
                (point.x, point.y),
                (11, shift),
                **({} if kind == "llm" else {"bbox": None}),
            )
    axes.plot([p.x for p in best], [p.y for p in best], "o", ms=13, mfc="none", mec=INK, mew=1, clip_on=False)
    top = max([1e7, *(p.x * 3 for p in points)])
    if best:
        axes.plot(
            [best[0].x, *(p.x for p in best), top], [best[0].y, *(p.y for p in best), best[-1].y], color=INK
        )
        axes.lines[-1].set(lw=1.1, ls=(0, (5, 3)), drawstyle="steps-post", zorder=1)
        write(axes, "фронт Парето", (top, best[-1].y), (0, 8), ha="right", color=MUTED)
    axes.set_xscale("symlog", linthresh=1e5, linscale=0.8)
    axes.set_xticks([0, 1e5, 1e6, 1e7])
    axes.xaxis.set_major_formatter(FuncFormatter(compact))
    axes.xaxis.set_minor_locator(NullLocator())
    axes.set_xlim(0, top)
    axes.set_ylim(0.4, 0.8)
    axes.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8])
    axes.tick_params(axis="y", pad=8)
    axes.grid(True)
    axes.set_xlabel("токенов LLM на построение индекса")
    axes.set_ylabel("полнота фактов@10")
    kinds = [kind for kind in COLORS if any(family(s) == kind for s in whole.values())]
    handles = [Line2D([], [], color=COLORS[k], marker="o", ls="", ms=7, label=FAMILIES[k]) for k in kinds]
    axes.legend(handles=handles, loc="lower right", fontsize=8)
    save(figure, "pareto_index", folder)
    return best


def recall10(summary: dict) -> float:
    return summary["metrics"]["overall"][f"{RECALL}@10"]


def intervals(folder: Path) -> dict[tuple[str, str], dict]:
    path = folder / "fusion-bootstrap.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["pairs"] if path.exists() else []
    return {(row["run"], row["baseline"]): row for row in rows if row["metric"].endswith("@10")}


def forest(axes, rows: list[tuple[str, dict]], color: str) -> None:
    for place, (_, row) in enumerate(rows):
        axes.plot([row["low"], row["high"]], [place, place], color=color, lw=2, solid_capstyle="round")
        dot(axes, row["difference"], place, color, 7)
        text = f"{row['difference']:+.3f}".replace("-", "−")
        axes.text(1.02, place, text, transform=axes.get_yaxis_transform(), va="center", fontsize=8, color=INK)
    axes.axvline(0, color=MUTED, lw=1.2, ls=(0, (6, 4)), zorder=1)
    axes.set_yticks(range(len(rows)), [name for name, _ in rows], color=INK)
    axes.set_ylim(len(rows) - 0.5, -0.5)
    axes.grid(True, axis="x")
    axes.xaxis.set_major_locator(MultipleLocator(0.05))
    axes.spines["left"].set_visible(False)


def ablation_chart(dev: dict[str, dict], pairs: dict, folder: Path) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.7), width_ratios=[1, 1])
    steps = [(name, recall10(dev[run])) for run, name in STEPS if run in dev]
    values = [value for _, value in steps]
    left.plot(values, range(len(values)), color=COLORS["graph"], lw=1.8, zorder=2)
    for place, value in enumerate(values):
        dot(left, value, place, COLORS["graph"], 7, zorder=3)
        write(left, f"{value:.3f}", (value, place), (8, 0))
    left.set_yticks(range(len(steps)), [name for name, _ in steps], color=INK)
    left.set_ylim(len(steps) - 0.5, -0.5)
    left.set_xlim(0.57, 0.77)
    left.grid(True, axis="x")
    left.spines["left"].set_visible(False)
    left.set_title("Части добавляются по одной")
    left.set_xlabel("полнота фактов@10, dev")
    rows = [(name, pairs[run, "graph-nlp-dev"]) for run, name in REMOVED if (run, "graph-nlp-dev") in pairs]
    forest(right, rows, COLORS["graph"])
    right.set_xlim(-0.105, 0.02)
    right.set_title("Из полной версии убрана одна часть")
    right.set_xlabel("изменение полноты, 95% интервал")
    figure.tight_layout(w_pad=1.5)
    save(figure, "ablation", folder)


def fusion_chart(pairs: dict, folder: Path) -> None:
    rows = [(name, pairs[run, "graph-nlp-dev"]) for run, name in MIXES if (run, "graph-nlp-dev") in pairs]
    if not rows:
        return
    rows.sort(key=lambda pair: -pair[1]["difference"])
    figure, axes = plt.subplots(figsize=(7.2, 0.27 * len(rows) + 0.7))
    forest(axes, rows, COLORS["graph"])
    axes.set_xlim(-0.125, 0.03)
    axes.set_xlabel("изменение полноты фактов@10 против одного graph-nlp, dev, 95% интервал")
    save(figure, "fusion", folder)


def types_chart(runs: dict[str, dict], folder: Path) -> None:
    shades = {
        "bm25-header=True-test": "#c9c9c9",
        "rerank-header=True-test": "#8a8a8a",
        "graph-nlp-test": "#257de0",
    }
    extra = [run for run, summary in runs.items() if run == "graph-llm-test" and family(summary) == "llm"]
    shades |= {run: COLORS["llm"] for run in extra}
    figure, axes = plt.subplots(figsize=(3.6, 2.5))
    width = 0.86 / len(shades)
    for number, (run, color) in enumerate(shades.items()):
        metrics = runs[run]["metrics"]["by_type"]
        places = [n + (number - (len(shades) - 1) / 2) * width for n in range(len(TYPES))]
        values = [metrics[kind][f"{RECALL}@10"] for kind in TYPES]
        axes.bar(places, values, width * 0.92, color=color, label=LABELED.get(run, "graph-llm"))
        for x, y in zip(places, values, strict=True):
            write(axes, f"{y:.2f}", (x, y), (0, 4), ha="center", fontsize=5.8, bbox=None)
    axes.set_xticks(range(len(TYPES)), TYPES.values(), color=INK)
    axes.set_ylim(0, 1)
    axes.grid(True, axis="y")
    axes.set_ylabel("полнота фактов@10, test")
    axes.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncols=len(shades), fontsize=7.5)
    axes.legend_.set(in_layout=True)
    save(figure, "types", folder)


def answers_chart(folder: Path, target: Path) -> None:
    found = [(folder / f"{run}.json", name, color) for run, name, color in ANSWERS]
    if not all(path.exists() for path, _, _ in found):
        return
    kinds = {**TYPES, "null_query": "null"}
    figure, axes = plt.subplots(figsize=(7.2, 1.75))
    width = 0.8 / len(found)
    for number, (path, name, color) in enumerate(found):
        groups = json.loads(path.read_text(encoding="utf-8"))["by_type"]
        places = [n + (number - (len(found) - 1) / 2) * width for n in range(len(kinds))]
        values = [groups[kind]["accuracy"] for kind in kinds]
        axes.bar(places, values, width * 0.92, color=color, label=name)
        for x, y in zip(places, values, strict=True):
            write(axes, f"{y:.2f}", (x, y), (0, 6), ha="center")
    axes.set_xticks(range(len(kinds)), kinds.values(), color=INK)
    axes.set_ylim(0, 1.1)
    axes.set_yticks([0, 0.25, 0.5, 0.75, 1])
    axes.grid(True, axis="y")
    axes.set_ylabel("доля верных ответов")
    axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=len(found), fontsize=8)
    save(figure, "answers", target)


def main() -> None:
    style()
    test, dev, pairs = load_runs(RESULTS_DIR, "test"), load_runs(RESULTS_DIR, "dev"), intervals(RESULTS_DIR)
    best = tokens_chart(test, CHARTS_DIR)
    index_chart(test, CHARTS_DIR)
    ablation_chart(dev, pairs, CHARTS_DIR)
    fusion_chart(pairs, CHARTS_DIR)
    types_chart(test, CHARTS_DIR)
    answers_chart(RESULTS_DIR, CHARTS_DIR)
    print("фронт Парето по токенам запроса:")
    for point in best:
        print(f"  {point.x:7.0f}  {point.y:.3f}  {point.run} {point.level}")


if __name__ == "__main__":
    main()
