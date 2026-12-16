import numpy as np
from scipy import sparse


def transition_matrix(
    size: int, rows: np.ndarray, columns: np.ndarray, weights: np.ndarray
) -> sparse.csr_matrix:
    adjacency = sparse.coo_matrix((weights, (rows, columns)), shape=(size, size)).tocsr()
    adjacency = adjacency + adjacency.T
    totals = np.asarray(adjacency.sum(axis=1)).ravel()
    inverse = np.divide(1.0, totals, out=np.zeros_like(totals), where=totals > 0)
    return (sparse.diags(inverse) @ adjacency).T.tocsr()


def personalized_pagerank(
    transition: sparse.csr_matrix, seeds: np.ndarray, damping: float = 0.5, steps: int = 20
) -> np.ndarray:
    total = seeds.sum()
    if total <= 0:
        return np.zeros_like(seeds, dtype=float)
    restart = seeds / total
    scores = restart
    for _ in range(steps):
        walked = damping * (transition @ scores)
        scores = walked + (1 - walked.sum()) * restart
    return scores
