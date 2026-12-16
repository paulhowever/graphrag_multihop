import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import networkx as nx

from mhrag.config import ARTIFACTS_DIR, RESULTS_DIR, ROOT
from mhrag.graphs.nlp.graph import load_graph, subgraph

COLORS = {"entity": "#257de0", "article": "#f47230", "source": "#00b894"}
NAMES = {"entity": "сущность", "article": "статья", "source": "источник"}
EDGES = {
    "co_occurs": "вместе в предложении",
    "about": "сущность в заголовке",
    "published_by": "опубликовано",
    "mentions": "упоминает",
}


def core(graph, center: str, entities: int, articles: int) -> nx.Graph:
    area = nx.Graph(subgraph(graph, [center], hops=1, types=["article", "entity"]))
    links = {node: area.edges[center, node]["weight"] for node in area.neighbors(center)}
    kinds = nx.get_node_attributes(area, "type")
    ranked = sorted(links, key=lambda node: (-links[node], node))
    kept = [node for node in ranked if kinds[node] == "entity"][:entities]
    kept += sorted(
        (node for node in ranked if kinds[node] == "article"),
        key=lambda node: (-sum(other in kept for other in area.neighbors(node)), node),
    )[:articles]
    view = nx.Graph(area.subgraph([center, *kept]))
    labels = dict(zip(graph.nodes["node_id"], graph.nodes["label"], strict=True))
    published = graph.edges[graph.edges["type"] == "published_by"]
    for article, source in zip(published["source"], published["target"], strict=True):
        if article in view:
            view.add_node(source, type="source", label=labels[source])
            view.add_edge(article, source, type="published_by", weight=1)
    stable = nx.Graph()
    stable.add_nodes_from(sorted(view.nodes(data=True), key=lambda node: node[0]))
    edges = [(*sorted((left, right)), data) for left, right, data in view.edges(data=True)]
    stable.add_edges_from(sorted(edges, key=lambda edge: edge[:2]))
    return stable


def shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


def arc(nodes: list[str], side: int, width: float, height: float) -> dict[str, tuple]:
    places = {}
    for number, node in enumerate(nodes):
        level = 1 - 2 * (number + 0.5) / len(nodes)
        places[node] = (side * width * math.sqrt(1 - level**2), height * level)
    return places


def arrange(view: nx.Graph, center: str) -> dict[str, tuple]:
    kinds = {kind: [n for n, k in view.nodes(data="type") if k == kind and n != center] for kind in COLORS}
    order = sorted(kinds["entity"], key=lambda node: (-view.edges[center, node]["weight"], node))
    order = order[::-2] + order[len(order) % 2 :: 2]
    articles = sorted(kinds["article"], key=lambda node: sorted(view.neighbors(node))[-1])
    sources = sorted(kinds["source"], key=lambda node: min(articles.index(a) for a in view.neighbors(node)))
    places = {center: (0.0, 0.0)}
    places |= arc(order, -1, 1.7, 1.15)
    places |= arc(articles, 1, 1.25, 1.1)
    places |= arc(sources, 1, 2.6, 0.9)
    return places


def draw(view: nx.Graph, center: str, target: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from pareto import INK, MUTED, style

    style()
    hops = nx.single_source_shortest_path_length(view, center)
    places = arrange(view, center)
    figure, axes = plt.subplots(figsize=(7.4, 4.6))
    for left, right, data in view.edges(data=True):
        (x1, y1), (x2, y2) = places[left], places[right]
        color = {"about": "#f47230", "published_by": "#00b894"}.get(data["type"], "#b9c9dc")
        axes.plot([x1, x2], [y1, y2], color=color, lw=0.5 + 0.45 * math.log1p(data["weight"]), alpha=0.7)
    for node, data in view.nodes(data=True):
        x, y = places[node]
        size = 17 if node == center else 11 if hops[node] == 1 else 8
        axes.plot(x, y, "o", color=COLORS[data["type"]], ms=size, mec="white", mew=1.5, zorder=3)
        aside = data["type"] == "entity" and node != center
        axes.annotate(
            shorten(data["label"], 30),
            (x, y),
            xytext=(-size / 2 - 4, 0) if aside else (0, -size / 2 - 3),
            textcoords="offset points",
            ha="right" if aside else "center",
            va="center" if aside else "top",
            fontsize=9 if node == center else 7.5,
            fontweight="bold" if node == center else "normal",
            color=INK if data["type"] == "entity" else MUTED,
            zorder=4,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4, "alpha": 0.75},
        )
    kinds = {data["type"] for _, data in view.nodes(data=True)}
    handles = [
        Line2D([], [], marker="o", ls="", color=COLORS[kind], ms=8, label=NAMES[kind])
        for kind in COLORS
        if kind in kinds
    ]
    axes.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncols=3, fontsize=8)
    axes.margins(0.08)
    axes.axis("off")
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, bbox_inches="tight", metadata={"Date": None, "Creator": None})
    plt.close(figure)


def page(view: nx.Graph, center: str, target: Path) -> None:
    nodes = [
        {"id": node, "type": data["type"], "label": data["label"]} for node, data in view.nodes(data=True)
    ]
    edges = [
        {"source": left, "target": right, "type": data["type"], "weight": float(data["weight"])}
        for left, right, data in view.edges(data=True)
    ]
    payload = {
        "center": center,
        "nodes": nodes,
        "edges": edges,
        "colors": COLORS,
        "names": NAMES,
        "kinds": EDGES,
    }
    template = (Path(__file__).parent / "graph_view.html").read_text(encoding="utf-8")
    text = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(template.replace("__DATA__", text), encoding="utf-8")


def save_stats(graph, folder: Path, target: Path) -> None:
    names = ("nodes.parquet", "edges.parquet", "aliases.parquet", "graph.graphml")
    sizes = {name: round((folder / name).stat().st_size / 1e6, 1) for name in names}
    totals = {kind: sum(graph.stats[kind].values()) for kind in ("nodes", "edges")}
    record = {"totals": totals, "stats": graph.stats, "cost": asdict(graph.cost), "megabytes": sizes}
    target.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="картинка и интерактивный вид окрестности узла")
    parser.add_argument("--node", default="entity:sam altman")
    parser.add_argument("--graph", type=Path, default=ARTIFACTS_DIR / "graph-nlp" / "graph")
    parser.add_argument("--out", type=Path, default=ROOT / "report")
    args = parser.parse_args()
    graph = load_graph(args.graph)
    save_stats(graph, args.graph, RESULTS_DIR / "fusion-graph-stats.json")
    small = core(graph, args.node, entities=11, articles=5)
    large = core(graph, args.node, entities=60, articles=30)
    draw(small, args.node, args.out / "charts" / "graph.svg")
    page(large, args.node, args.out / "graph.html")
    for name, view in (("charts/graph.svg", small), ("graph.html", large)):
        print(f"{args.out / name}: узлов {view.number_of_nodes()}, рёбер {view.number_of_edges()}")


if __name__ == "__main__":
    main()
