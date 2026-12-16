from collections import Counter
from collections.abc import Sequence

import numpy as np
from scipy import sparse

from mhrag.graphs.llm.extract import Unit
from mhrag.graphs.llm.ppr import pagerank, transition
from mhrag.retrievers.bm25 import tokenize

NEIGHBOURS = 10
MAX_SHARE = 0.1


def term_matrix(texts: Sequence[str], max_share: float = MAX_SHARE) -> tuple[sparse.csr_matrix, list[str]]:
    counts = [Counter(tokens) for tokens in tokenize(list(texts))]
    frequency = Counter(term for count in counts for term in count)
    limit = max(2, max_share * len(texts))
    terms = sorted(term for term, df in frequency.items() if 2 <= df <= limit)
    column = {term: index for index, term in enumerate(terms)}
    rows, columns, values = [], [], []
    for row, count in enumerate(counts):
        for term, tf in count.items():
            if term in column:
                rows.append(row)
                columns.append(column[term])
                values.append((1 + np.log(tf)) * np.log(len(texts) / frequency[term]))
    shape = (len(texts), len(terms))
    return sparse.csr_matrix((values, (rows, columns)), shape=shape), terms


def centrality(units: Sequence[Unit], neighbours: int = NEIGHBOURS) -> np.ndarray:
    weights, _ = term_matrix([unit.text for unit in units])
    norms = np.sqrt(np.asarray(weights.multiply(weights).sum(axis=1)).ravel())
    norms[norms == 0] = 1
    unit_vectors = sparse.diags(1 / norms) @ weights
    similarity = (unit_vectors @ unit_vectors.T).toarray()
    docs = np.array([unit.doc_id for unit in units])
    similarity[docs[:, None] == docs[None, :]] = 0
    nearest = np.argsort(-similarity, axis=1, kind="stable")[:, :neighbours]
    rows = np.repeat(np.arange(len(units)), nearest.shape[1])
    values = np.take_along_axis(similarity, nearest, axis=1).ravel()
    graph = sparse.csr_matrix((values, (rows, nearest.ravel())), shape=similarity.shape)
    graph = graph.maximum(graph.T)
    return pagerank(transition(graph), np.ones(len(units)), damping=0.85)


def ordered_units(units: Sequence[Unit]) -> list[Unit]:
    return [units[index] for index in np.argsort(-centrality(units), kind="stable")]
