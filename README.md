# GraphRAG на MultiHopRAG

Практическая работа: граф знаний по корпусу из 609 статей MultiHopRAG, сравнение с обычным RAG по метрикам поиска и расходу токенов.

```bash
uv sync
uv run mhrag fetch
uv run mhrag eval --retriever bm25 --split dev
uv run pytest
```

- [Контракт стенда](docs/contract.md): метрики, учёт токенов, как добавить поисковик.
- [Бейзлайны](docs/baselines.md): BM25, dense, гибрид, кросс-энкодер.
