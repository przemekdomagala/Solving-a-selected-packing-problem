# Solving-a-selected-packing-problem
Solving a selected packing problem with various methods in continuous space

**Problem:** pack N equal circles into the unit square with maximal radius, equivalently
spread N points in [0,1]² maximizing the minimum pairwise distance `d`
(radius `r = d / (2(1+d))`). Quality = relative gap to the best known value
(E. Specht, Packomania).

**Methods** (same budget: `2000·N` fitness evaluations):
CMA-ES with restarts, Differential Evolution (DE/rand/1/bin), Simulated Annealing (baseline).

## Run

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_experiments.py --seeds 30 --workers 6   # -> results/runs.csv, results/history.csv
.venv\Scripts\python analysis.py                                  # -> results/*.csv|tex, figures/, presentation/generated/
```

## Layout

| Path | What |
|---|---|
| `packing/problem.py` | objective, decoding (reflection into the square), evaluation counter, best-known values |
| `packing/algorithms.py` | CMA-ES, DE, SA behind `run(problem, budget, seed)` |
| `run_experiments.py` | instances × methods × seeds grid, parallel |
| `analysis.py` | sign test, Wilcoxon, Mann–Whitney + Holm, Vargha–Delaney A12, figures |
| `presentation/` | Beamer slides (AGH theme); compile `main.tex` twice with pdflatex |
