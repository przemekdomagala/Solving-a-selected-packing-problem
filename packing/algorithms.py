"""Three optimizers behind one interface: run(problem, budget, seed) -> Result.

* CMA-ES (with restarts)          - main evolutionary method
* Differential Evolution          - second evolutionary method (DE/rand/1/bin)
* Simulated Annealing             - non-population baseline

All maximize the minimum pairwise distance and stop after exactly `budget`
fitness evaluations, so the comparison is fair.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cma
import numpy as np

from .problem import PackingProblem, decode

N_CHECKPOINTS = 100


@dataclass
class Result:
    method: str
    best_x: np.ndarray
    best_d: float
    history: list = field(default_factory=list)  # [(evals, best_d_so_far)]


class _Tracker:
    """Keeps the best-so-far value and logs it at evenly spaced checkpoints."""

    def __init__(self, budget: int):
        self.best_d = -np.inf
        self.best_x = None
        self.history = []
        self.step = max(1, budget // N_CHECKPOINTS)
        self.next_cp = self.step

    def update(self, evals: int, X: np.ndarray, d: np.ndarray):
        i = int(np.argmax(d))
        if d[i] > self.best_d:
            self.best_d, self.best_x = float(d[i]), X[i].copy()
        while evals >= self.next_cp:
            self.history.append((self.next_cp, self.best_d))
            self.next_cp += self.step


# --------------------------------------------------------------------------- CMA-ES
def run_cmaes(problem: PackingProblem, budget: int, seed: int, sigma0: float = 0.25) -> Result:
    rng = np.random.default_rng(seed)
    tr = _Tracker(budget)
    restart = 0
    while problem.evals < budget:
        es = cma.CMAEvolutionStrategy(
            rng.uniform(0, 1, problem.dim), sigma0,
            {"seed": int(seed * 1000 + restart + 1), "verbose": -9,
             "maxfevals": budget - problem.evals, "tolfun": 1e-12, "tolx": 1e-12},
        )
        while not es.stop() and problem.evals < budget:
            X = np.array(es.ask())
            X = X[: budget - problem.evals]
            d = problem.evaluate_batch(X)
            tr.update(problem.evals, X, d)
            if len(X) < es.popsize:
                break
            es.tell(list(X), list(-d))  # cma minimizes
        restart += 1
    return Result("CMA-ES", tr.best_x, tr.best_d, tr.history)


# --------------------------------------------------------------------------- DE
def run_de(problem: PackingProblem, budget: int, seed: int,
           pop_size: int = 40, F: float = 0.5, CR: float = 0.1) -> Result:
    rng = np.random.default_rng(seed)
    tr = _Tracker(budget)
    D = problem.dim
    pop = rng.uniform(0, 1, (pop_size, D))
    fit = problem.evaluate_batch(pop)
    tr.update(problem.evals, pop, fit)
    idx = np.arange(pop_size)
    while problem.evals < budget:
        # choose r1, r2, r3 distinct and different from the target index
        r = np.array([rng.choice(np.delete(idx, i), 3, replace=False) for i in idx])
        mutant = pop[r[:, 0]] + F * (pop[r[:, 1]] - pop[r[:, 2]])
        cross = rng.random((pop_size, D)) < CR
        cross[idx, rng.integers(0, D, pop_size)] = True  # at least one gene from mutant
        trial = np.where(cross, mutant, pop)
        k = min(pop_size, budget - problem.evals)
        trial = trial[:k]
        f_trial = problem.evaluate_batch(trial)
        better = f_trial >= fit[:k]
        pop[:k][better], fit[:k][better] = trial[better], f_trial[better]
        tr.update(problem.evals, trial, f_trial)
    return Result("DE", tr.best_x, tr.best_d, tr.history)


# --------------------------------------------------------------------------- SA
def run_sa(problem: PackingProblem, budget: int, seed: int,
           T0: float = 1e-2, T1: float = 1e-6, s0: float = 0.1, s1: float = 1e-3) -> Result:
    """Move one random point per step; geometric cooling of T and step size."""
    rng = np.random.default_rng(seed)
    tr = _Tracker(budget)
    n = problem.n
    x = rng.uniform(0, 1, problem.dim)
    d = problem.evaluate(x)
    tr.update(problem.evals, x[None], np.array([d]))
    steps = budget - 1
    for t in range(steps):
        frac = t / max(1, steps - 1)
        T = T0 * (T1 / T0) ** frac
        s = s0 * (s1 / s0) ** frac
        y = x.copy()
        i = rng.integers(n)
        y[2 * i: 2 * i + 2] += rng.normal(0, s, 2)
        y = decode(y, n).ravel()  # keep genotype inside the square
        dy = problem.evaluate(y)
        if dy >= d or rng.random() < np.exp((dy - d) / T):
            x, d = y, dy
        tr.update(problem.evals, y[None], np.array([dy]))
    return Result("SA", tr.best_x, tr.best_d, tr.history)


METHODS = {"CMA-ES": run_cmaes, "DE": run_de, "SA": run_sa}
