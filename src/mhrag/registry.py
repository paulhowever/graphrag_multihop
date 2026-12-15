import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from mhrag import retrievers
from mhrag.chunking import ChunkTable
from mhrag.data import Article
from mhrag.llm import LLMClient
from mhrag.protocol import Retriever

_factories: dict[str, Callable[..., Retriever]] = {}


@dataclass(frozen=True)
class BuildContext:
    articles: list[Article]
    table: ChunkTable
    artifacts: Path

    @cached_property
    def llm(self) -> LLMClient:
        return LLMClient.from_env(cache_dir=self.artifacts / "llm_cache")


def register(name: str) -> Callable[[Callable[..., Retriever]], Callable[..., Retriever]]:
    def add(factory: Callable[..., Retriever]) -> Callable[..., Retriever]:
        if name in _factories:
            raise ValueError(f"поисковик {name} уже зарегистрирован")
        _factories[name] = factory
        return factory

    return add


def discover() -> None:
    for module in pkgutil.iter_modules(retrievers.__path__):
        importlib.import_module(f"{retrievers.__name__}.{module.name}")


def retriever_names() -> list[str]:
    discover()
    return sorted(_factories)


def build_retriever(name: str, ctx: BuildContext, params: dict) -> Retriever:
    names = retriever_names()
    if name not in names:
        raise KeyError(f"нет поисковика {name}, доступны: {', '.join(names)}")
    return _factories[name](ctx, **params)
