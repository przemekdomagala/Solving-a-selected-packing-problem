"""Grid: instances x methods x seeds -> results/runs.csv, results/history.csv.

Usage:  python run_experiments.py [--seeds 30] [--budget-per-n 2000]
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from packing.algorithms import METHODS
from packing.problem import BEST_KNOWN, PackingProblem

OUT = os.path.join(os.path.dirname(__file__), "results")


def one_run(args):
    method, n, seed, budget = args
    prob = PackingProblem(n)
    t0 = time.perf_counter()
    res = METHODS[method](prob, budget, seed)
    assert prob.evals == budget, (method, prob.evals, budget)
    assert prob.gap(res.best_d) > -1e-9, f"{method} beat best known for N={n}: check BEST_KNOWN"
    row = dict(method=method, n=n, seed=seed, budget=budget, best_d=res.best_d,
               gap=prob.gap(res.best_d), time_s=time.perf_counter() - t0,
               best_x=" ".join(f"{v:.10f}" for v in res.best_x))
    hist = [dict(method=method, n=n, seed=seed, evals=e, best_d=d, gap=prob.gap(d))
            for e, d in res.history]
    return row, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--budget-per-n", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()

    tasks = [(m, n, s, a.budget_per_n * n)
             for n in BEST_KNOWN for m in METHODS for s in range(a.seeds)]
    rows, hist = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (r, h) in enumerate(ex.map(one_run, tasks, chunksize=1), 1):
            rows.append(r)
            hist.extend(h)
            if i % 20 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} done", flush=True)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "runs.csv"), index=False)
    pd.DataFrame(hist).to_csv(os.path.join(OUT, "history.csv"), index=False)
    print(pd.DataFrame(rows).groupby(["n", "method"])["gap"].median().unstack())


if __name__ == "__main__":
    main()
