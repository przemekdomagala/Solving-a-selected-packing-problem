"""Packing N equal circles in a square <=> spreading N points in the unit square.

Point-spreading formulation:
    maximize d(P) = min_{i<j} ||p_i - p_j||,   p_i in [0, 1]^2
Equivalent circle packing in the unit square: radius r = d / (2 (1 + d)).

The search space is R^{2N}; a genotype x is decoded to points by reflecting
each coordinate into [0, 1] (box-constraint handling by reflection).
"""
from __future__ import annotations

import numpy as np

# Best-known max-min distances of N points in the unit square
# (source: E. Specht, Packomania, http://hydra.nat.uni-magdeburg.de/packing/csq/).
BEST_KNOWN = {
    5: 0.707106781186548,
    10: 0.421279543983903,
    15: 0.341081377402108,
    20: 0.286611652351681,
    25: 0.250000000000000,
    30: 0.224502964531300,
}


def reflect(x: np.ndarray) -> np.ndarray:
    """Map any real value into [0, 1] by mirror reflection (period 2)."""
    y = np.mod(x, 2.0)
    return np.where(y > 1.0, 2.0 - y, y)


def decode(x: np.ndarray, n: int) -> np.ndarray:
    """Genotype (..., 2N) -> points (..., N, 2) inside the unit square."""
    x = np.asarray(x, dtype=float)
    return reflect(x).reshape(*x.shape[:-1], n, 2)


def min_dist(points: np.ndarray) -> np.ndarray:
    """Minimum pairwise distance; works on (N, 2) or a batch (P, N, 2)."""
    diff = points[..., :, None, :] - points[..., None, :, :]
    d2 = np.einsum("...ijk,...ijk->...ij", diff, diff)
    n = points.shape[-2]
    iu = np.triu_indices(n, 1)
    return np.sqrt(d2[..., iu[0], iu[1]].min(axis=-1))


def radius_from_distance(d):
    """Radius of N equal circles packed in the unit square."""
    return d / (2.0 * (1.0 + d))


class PackingProblem:
    """Counts fitness evaluations so all methods get exactly the same budget."""

    def __init__(self, n: int):
        self.n = n
        self.dim = 2 * n
        self.best_known = BEST_KNOWN.get(n)
        self.evals = 0

    def evaluate(self, x: np.ndarray) -> float:
        self.evals += 1
        return float(min_dist(decode(x, self.n)))

    def evaluate_batch(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        self.evals += X.shape[0]
        return min_dist(decode(X, self.n))

    def gap(self, d: float) -> float:
        """Relative gap to best known (0 = optimum reached)."""
        return (self.best_known - d) / self.best_known
