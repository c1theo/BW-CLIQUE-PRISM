# BW-CLIQUE-PRISM

**Clean-Room Native C++20/OpenMP Maximum Clique Solver Across All `80` Official Second DIMACS Benchmarks (`n = 28..4,000`, `50,864` Vertices, `25,065,565` Edges)**

- **Author:** Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))
- **Preprint:** Preprint #89 (`BW_CLIQUE_PRISM_PREPRINT.pdf`, CC-BY-4.0) | **Code License:** MIT
- **Zero External Solvers:** Pure C++20 + OpenMP (`g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror`, `0` warnings, strictly blind CLI reading `p edge` / `e u v` lines only).

## Key Verified Results (`80/80` Independently Verified `.clq.json` Certificates, `0` Drift)

- **Part A Controlled Equal-Time 1T 4-Arm Ablation (`640` runs = `80` graphs x `4` arms x `2` seeds, `N = 160` paired trials):**
  - **`BW-CLIQUE-PRISM (1T)` ranks `#1` on all 4 metrics (`mean_size 59.4188`, `mean_gap 2.6742%`, `125/160` BKS, `45` `OPT*`)**, sweeping all `3/3` baselines on paired one-sided Wilcoxon:
    - vs `greedy_degree` (`5.3256%`): **`63W-93T-4L` (`+637`, `p = 9.29e-11`)**
    - vs `bitset_tabu_nocc` (`2.9797%`): **`21W-131T-8L` (`+74`, `p = 3.91e-03`)**
    - vs `bls_nomulti` (`3.3940%`): **`17W-137T-6L` (`+61`, `p = 3.08e-03`)**
- **Part B Deep Multi-Thread Push (`80/80` Verified Disk Certificates, `0` Missing Edges / `0` Duplicates):**
  - **`77 / 80 (96.25%)` Exact Published DIMACS BKS/Optima**, **`0.0528%` Mean Gap** (`0.0000%` median, `4,810 / 4,816` clique vertices).
  - **`31 / 80 (38.75%)` Direct Mathematical `BBMC` `OPT*` Proofs** (incl. `san1000 = 15 OPT*` in `0.45s`, `c-fat` `7/7`, `san` `10/11`, `brock200_2/3/4`).
  - **`100.0%` Sweep on `10 / 12` DIMACS Families:** `brock` `12/12` (all `brock200/400/800`), `p_hat` `15/15` (`p_hat1500-3 = 94`), `san` `11/11`, `c-fat` `7/7`, `hamming` `6/6` (`hamming10-2 = 512`, `hamming10-4 = 40`), `gen` `5/5`, `johnson` `4/4`, `sanr` `4/4`, `keller` `3/3` (`keller6 = 59`), `DSJC` `2/2`, plus `C1000.9 = 68` and `C4000.5 = 18`.

## Reproduce & Independently Verify

```bash
python fetch_dimacs_clique.py
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_clique_prism.cpp -o bw_clique_prism
./bw_clique_prism --self-test
python -m pytest -v test_clique_op16.py
```

![BW-CLIQUE-PRISM Dashboard](results/clique_prism_dashboard.png)
