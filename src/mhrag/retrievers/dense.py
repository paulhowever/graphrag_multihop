import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from mhrag.protocol import IndexCost
from mhrag.registry import BuildContext, register
from mhrag.retrievers.base import ChunkRetriever, Ranking, descending, index_texts
from mhrag.tokens import count_tokens

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Encoder(Protocol):
    name: str

    def encode(self, texts: list[str], query: bool = False) -> np.ndarray: ...


class SentenceEncoder:
    def __init__(self, name: str = MODEL):
        from sentence_transformers import SentenceTransformer

        self.name = name
        self.model = SentenceTransformer(name)

    def encode(self, texts: list[str], query: bool = False) -> np.ndarray:
        prefix = QUERY_PREFIX if query and "bge" in self.name else ""
        return self.model.encode(
            [prefix + text for text in texts],
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
        )


def embed_cached(encoder: Encoder, texts: list[str], cache_dir: Path) -> tuple[np.ndarray, IndexCost]:
    digest = hashlib.sha256(json.dumps([encoder.name, texts]).encode()).hexdigest()[:16]
    vectors_path = cache_dir / f"{encoder.name.replace('/', '--')}-{digest}.npy"
    cost_path = vectors_path.with_suffix(".json")
    if vectors_path.exists() and cost_path.exists():
        return np.load(vectors_path), IndexCost(**json.loads(cost_path.read_text()))
    started = time.perf_counter()
    vectors = encoder.encode(texts)
    seconds = time.perf_counter() - started
    cost = IndexCost(embedding_tokens=sum(map(count_tokens, texts)), seconds=seconds)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(vectors_path, vectors)
    cost_path.write_text(json.dumps(asdict(cost)))
    return vectors, cost


class DenseRetriever(ChunkRetriever):
    def __init__(self, ctx: BuildContext, encoder: Encoder, header: bool = False):
        super().__init__(ctx)
        self.encoder = encoder
        cache_dir = ctx.artifacts / "embeddings"
        self.vectors, self.index_cost = embed_cached(encoder, index_texts(ctx, header), cache_dir)

    def rank(self, query: str) -> Ranking:
        scores = self.vectors @ self.encoder.encode([query], query=True)[0]
        order = descending(scores)
        return order, scores[order]


@register("dense")
def build(ctx: BuildContext, model: str = MODEL, header: bool = False) -> DenseRetriever:
    return DenseRetriever(ctx, SentenceEncoder(model), header)
