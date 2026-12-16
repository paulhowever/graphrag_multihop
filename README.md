# GraphRAG на MultiHopRAG

Граф знаний по 609 новостным статьям против обычного RAG: качество поиска и расход токенов. Граф строится без LLM, итоговая цепочка находит больше фактов, чем лучший обычный RAG, и тратит в 2.6 раза меньше токенов на запрос.

## Итог на test, 2045 вопросов

| Поисковик | Полнота фактов | Токенов на запрос | Токенов LLM на индекс | мс на запрос |
|---|---:|---:|---:|---:|
| BM25 с заголовком, 10 чанков | 0.609 | 2313 | 0 | 0.4 |
| гибрид с кросс-энкодером (`rerank`), 10 чанков | 0.629 | 2313 | 0 | 743 |
| граф (`graph-nlp`), 10 чанков | 0.723 | 2309 | 0 | 14 |
| граф (`graph-nlp`), до 1000 токенов | 0.565 | 1000 | 0 | 14 |
| `rerank`, до 1000 токенов | 0.457 | 1000 | 0 | 743 |
| **отказ → сжатие → граф, до 1000 токенов** | **0.649** | **883** | **0** | **14** |

Полнота фактов это доля золотых фактов вопроса, которые дословно есть в найденном контексте. Разница итоговой цепочки с `rerank` на 10 чанках +0.020, 95% интервал от 0.006 до 0.035.

Ответы на 150 вопросах dev: 0.83 верных за 1158 токенов на вопрос против 0.63 за 2420 у BM25 с десятью чанками.

## Запуск

Нужны Python 3.11 и `uv`.

```bash
uv sync
uv run mhrag fetch
uv run mhrag eval --retriever null-gate --split dev --depth 300 \
  --param base=compress --param base.base=graph-nlp --param base.weight=0.5 --run fusion-final-dev --draft
uv run python scripts/live_demo.py --qid 2047
uv run pytest
```

Для ответов нужен любой OpenAI-совместимый сервер: `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` в `.env` (образец в `.env.example`). Без него работает всё, кроме ответов: `--no-llm`. Локальный вариант через `ollama` описан в [шпаргалке](docs/defense.md).

## Как воспроизвести отчёт

```bash
uv run python scripts/experiments.py dev rerank test all
uv run python scripts/merge_splits.py rerank-header=True --out fusion-all-rerank-all
uv run python scripts/bootstrap.py
uv run python scripts/pareto.py
uv run python scripts/graph_view.py
uv run python scripts/build_report.py
```

Первые две команды и `bootstrap.py` используют выдачу бейзлайнов и `graph-nlp` из `artifacts/`; как её получить, написано в документах ниже. Последние три команды работают по готовым сводкам `results/*.json` и графу. Для PDF нужен Google Chrome.

Новый поисковик попадает на графики сам: достаточно положить его сводку в `results/` и повторить `pareto.py`.

## Документы

- [Отчёт, PDF](report/report.pdf) и [интерактивный граф](report/graph.html)
- [Шпаргалка к защите](docs/defense.md): команды живого показа, ожидаемый вывод, ответы на вопросы
- [Слияние и итоговая цепочка](docs/fusion.md): абляция, интервалы, числа на test
- [Граф без LLM](docs/graph_nlp.md): вершины, рёбра, дедупликация, поиск
- [Экономия токенов и ответы](docs/query_econ.md): отказ, сжатие, промпты, живой прогон
- [Бейзлайны](docs/baselines.md): BM25, dense, гибрид, кросс-энкодер
- [Контракт стенда](docs/contract.md): метрики, учёт токенов, как добавить поисковик
