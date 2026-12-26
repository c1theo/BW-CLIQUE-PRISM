# BW-CLIQUE-PRISM: Bitset-Parallel Exact BBMC and Dynamic-Penalty Lookahead Search on All 80 Official Second DIMACS Maximum Clique Benchmarks

**License:** CC-BY-4.0  
**Benchmark Corpus:** All 80 canonical Second DIMACS Implementation Challenge Maximum Clique (`.clq`) graphs (`50,864` total vertices, `25,065,565` total edges across `12` families, SHA-256 pinned).  
**Verification:** Independent zero-shared-code exact clique verification across all `80/80` persisted `.clq.json` certificates (`0` missing edges, `0` duplicates, `0` drift).

## 1. Architecture Summary

`BW-CLIQUE-PRISM` (`bw_clique_prism.cpp`, native C++20/OpenMP compiled under `-O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror`) integrates four synergistic cleanroom engines:

1. **Word-Parallel `uint64_t` Bitset Adjacency & `O(1)` `miss_xor` Incremental `PA`/`OM` Engine:** Tracks exact non-neighbor counts `miss[v] = |K \ N(v)|` and XOR blocker signatures `miss_xor[v]` so the unique clique blocker `u` for every vertex `v in OM` is recovered in `O(1)` time without scanning `K`.
2. **Exact Bitset-Parallel Tomita `MCS` / San Segundo `BBMC` Sequential-Coloring Branch-and-Bound Certifier:** Reorders vertices by minimum-degree elimination and computes bitset-parallel independent-set color classes to certify exact mathematical optimality (`OPT*`) directly on tractable graphs.
3. **Frontier-Gated Full-Pair Exact `(1,2)`-Lookahead + Dual-Regime Dynamic Penalty (`DLS/PLS`) & Cai-Lin Configuration Checking (`CC`):** Scans all `OM` pairs sharing a blocker `u` to execute exact atomic 2-for-1 clique growth whenever adjacent pairs exist, paired with dynamic vertex penalty weighting, oldest-vertex age tie-breaking, and Benlic-Hao adaptive perturbation.
4. **Cooperative OpenMP Multi-Island Backbone Crossover:** Maintains a lock-protected diverse elite clique pool across threads, recombining common backbones `K_1 & K_2` and compatible symmetric-difference vertices during deep stagnation.

## 2. Part A: Controlled Equal-Time 1-Thread Ablation (640 Runs)

Every solver arm ran single-threaded (`1T`) with identical per-graph wall-clock budgets (`0.20s` for `n <= 400`, `0.45s` for `400 < n <= 1000`, `0.90s` for `n > 1000`) across all `80` graphs and `2` fixed seeds (`42, 137`) = `160` paired trials per arm (`640` total runs).

| Solver Arm | Runs | Mean Size | Mean Gap (%) | BKS Hits | Certified OPT* | Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `greedy_degree` | 160 | 55.4375 | 5.3256% | 86/160 (53.75%) | 0 | 0.3765 |
| `bitset_tabu_nocc` | 160 | 58.9562 | 2.9797% | 117/160 (73.12%) | 0 | 0.3766 |
| `bls_nomulti` | 160 | 59.0375 | 3.3940% | 117/160 (73.12%) | 0 | 0.3766 |
| `prism` | 160 | 59.4188 | 2.6742% | 125/160 (78.12%) | 45 | 0.3384 |

### Paired One-Sided Wilcoxon Signed-Rank Tests (`BW-CLIQUE-PRISM` 1T vs Baselines, `N = 160`)

| Baseline Arm | PRISM Wins | Ties | Losses | Net Vertices Gained | Wilcoxon `p`-value |
|---|---:|---:|---:|---:|---:|
| `greedy_degree` | 63 | 93 | 4 | +637 | `9.2870e-11` |
| `bitset_tabu_nocc` | 21 | 131 | 8 | +74 | `3.9115e-03` |
| `bls_nomulti` | 17 | 137 | 6 | +61 | `3.0818e-03` |

## 3. Part B: Deep 8-Thread Push Across All 80 Official DIMACS Graphs

- **Exact Published BKS / Optima Matched:** **`77 / 80 (96.25%)`**
- **Direct Mathematical `BBMC` `OPT*` Proofs:** **`31 / 80 (38.75%)`**
- **Mean Relative Gap to Published BKS:** **`0.0528%`** (median **`0.0000%`**)
- **Total Verified Clique Vertices / Total Published BKS:** **`4,810 / 4,816`**
- **Total Verified Search Telemetry:** `1,758,253,640` steps, `1,029,472,322` swaps, `45,621,248` exact `(1,2)`-lookahead wins, `2,196,716` `BBMC` nodes, `1,459,823` backbone crossovers.

### Per-Family Verified Summary (80/80)

| Family | Graphs | BKS Reached | BBMC OPT* Proofs | Sum Size / Sum BKS | Mean Gap (%) | Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `C` | 7 | 6/7 | 1/7 | 314 / 317 | 0.5357% | 12.561 |
| `DSJC` | 2 | 2/2 | 0/2 | 28 / 28 | 0.0000% | 7.511 |
| `MANN` | 4 | 2/4 | 1/4 | 1584 / 1587 | 0.1179% | 10.016 |
| `brock` | 12 | 12/12 | 3/12 | 283 / 283 | 0.0000% | 10.254 |
| `c-fat` | 7 | 7/7 | 7/7 | 324 / 324 | 0.0000% | 0.007 |
| `gen` | 5 | 5/5 | 0/5 | 294 / 294 | 0.0000% | 4.022 |
| `hamming` | 6 | 6/6 | 4/6 | 732 / 732 | 0.0000% | 4.700 |
| `johnson` | 4 | 4/4 | 2/4 | 42 / 42 | 0.0000% | 1.891 |
| `keller` | 3 | 3/3 | 1/3 | 97 / 97 | 0.0000% | 8.688 |
| `p_hat` | 15 | 15/15 | 2/15 | 576 / 576 | 0.0000% | 8.648 |
| `san` | 11 | 11/11 | 10/11 | 442 / 442 | 0.0000% | 0.887 |
| `sanr` | 4 | 4/4 | 0/4 | 94 / 94 | 0.0000% | 3.780 |

### Remaining Non-BKS Frontier Instances

| Graph | `n` | Achieved `|K|` | Published BKS | Gap (%) |
|---|---:|---:|---:|---:|
| `C2000.9` | 2000 | 77 | 80 | 3.7500% |
| `MANN_a45` | 1035 | 344 | 345 | 0.2899% |
| `MANN_a81` | 3321 | 1098 | 1100 | 0.1818% |

## 4. Dashboard and Reproducibility

- Visual dashboard: `results/clique_prism_dashboard.png` (300 DPI, 4 panels).
- Zero-trust verification: run `python -m pytest -v test_clique_op16.py` to verify all 80 raw `.clq` SHA-256 hashes, 10 hostile negative controls, live `-Werror` compile + `2^18 = 262,144` exhaustive `--self-test`, independent replay of all 80 disk `.clq.json` certificates, exact Wilcoxon parity, and hygiene checks.
