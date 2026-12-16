import numpy as np
from scipy import sparse


def transition(adjacency: sparse.spmatrix) -> sparse.csr_matrix:
    matrix = adjacency.tocsr().astype(np.float64)
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    inverse = np.divide(1.0, totals, out=np.zeros_like(totals), where=totals > 0)
    return (sparse.diags(inverse) @ matrix).T.tocsr()


def pagerank(
    step: sparse.csr_matrix, seeds: np.ndarray, damping: float = 0.5, tolerance: float = 1e-8, limit: int = 50
) -> np.ndarray:
    total = seeds.sum()
    if total <= 0:
        return np.zeros(len(seeds))
    restart = seeds / total
    scores = restart.copy()
    for _ in range(limit):
        moved = damping * (step @ scores)
        updated = moved + (1.0 - moved.sum()) * restart
        change = np.abs(updated - scores).sum()
        scores = updated
        if change < tolerance:
            break
    return scores
