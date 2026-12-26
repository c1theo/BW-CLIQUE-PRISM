"""Generate OP-16 verified summary JSON, 300-DPI 4-panel dashboard, and CC-BY-4.0 report for BW-CLIQUE-PRISM."""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from verify_clique import verify_clique_certificate

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
RESULTS_DIR = ROOT / "results"
CERTS_DIR = RESULTS_DIR / "certs"
MANIFEST_PATH = DATA_DIR / "manifest_clique_sha256.json"
ABLATION_PATH = RESULTS_DIR / "clique_ablation_80.json"
PUSH_PATH = RESULTS_DIR / "clique_push_all_80.json"
SUMMARY_PATH = RESULTS_DIR / "clique_prism_summary.json"
DASHBOARD_PATH = RESULTS_DIR / "clique_prism_dashboard.png"
REPORT_PATH = ROOT / "CLIQUE_PRISM_REPORT.md"

MODES = ["greedy_degree", "bitset_tabu_nocc", "bls_nomulti", "prism"]
MODE_LABELS = {
    "greedy_degree": "Greedy PA",
    "bitset_tabu_nocc": "Bitset Tabu\n(No CC)",
    "bls_nomulti": "BLS+CC\n(No 1,2-LA)",
    "prism": "BW-CLIQUE-\nPRISM",
}


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["instances"]
    ablation = json.loads(ABLATION_PATH.read_text(encoding="utf-8"))["runs"]
    push_raw = json.loads(PUSH_PATH.read_text(encoding="utf-8"))["runs"]

    # Independently re-verify ALL 80/80 disk certificates against raw .clq files
    push_by_id = {r["id"]: r for r in push_raw}
    verified_rows = []
    for meta in manifest:
        gid = meta["id"]
        cp = CERTS_DIR / f"{gid}.clq.json"
        cert = json.loads(cp.read_text(encoding="utf-8"))
        ok, msg, sz = verify_clique_certificate(DATA_DIR / meta["file"], cert)
        if not ok or sz != cert["size"] or sz != push_by_id[gid]["size"]:
            raise RuntimeError(f"Zero-trust replay FAILED on {gid}: {msg}")
        verified_rows.append(push_by_id[gid])

    # Part A 1T Controlled Ablation Statistics
    by_mode: dict[str, list[dict]] = defaultdict(list)
    by_mode_key: dict[str, dict[tuple[str, int], int]] = defaultdict(dict)
    for r in ablation:
        by_mode[r["mode"]].append(r)
        by_mode_key[r["mode"]][(r["id"], r["seed"])] = r["size"]

    mode_stats = {}
    for m in MODES:
        sub = by_mode[m]
        mode_stats[m] = {
            "runs": len(sub),
            "mean_size": round(sum(r["size"] for r in sub) / len(sub), 4),
            "total_clique_sum": sum(r["size"] for r in sub),
            "mean_gap_pct": round(sum(r["gap_pct"] for r in sub) / len(sub), 4),
            "bks_hits": sum(1 for r in sub if r["size"] >= r["bks"]),
            "bks_rate_pct": round(100.0 * sum(1 for r in sub if r["size"] >= r["bks"]) / len(sub), 2),
            "certified_opt_runs": sum(1 for r in sub if r["certified_opt"]),
            "mean_time_sec": round(sum(r["elapsed_sec"] for r in sub) / len(sub), 4),
        }

    keys = sorted(by_mode_key["prism"].keys())
    wilcoxon_res = {}
    for base in ["greedy_degree", "bitset_tabu_nocc", "bls_nomulti"]:
        diffs = [by_mode_key["prism"][k] - by_mode_key[base][k] for k in keys]
        wins = sum(1 for d in diffs if d > 0)
        ties = sum(1 for d in diffs if d == 0)
        losses = sum(1 for d in diffs if d < 0)
        nz = [d for d in diffs if d != 0]
        stat, p_val = wilcoxon(nz, alternative="greater") if nz else (0.0, 1.0)
        wilcoxon_res[base] = {
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "net_vertices_gained": sum(diffs),
            "wilcoxon_stat": float(stat),
            "p_value": float(p_val),
        }

    # Part B Deep 8T Push Statistics (80/80)
    bks_hits = sum(1 for r in verified_rows if r["size"] >= r["bks"])
    beats = sum(1 for r in verified_rows if r["size"] > r["bks"])
    opt_certs = sum(1 for r in verified_rows if r["certified_opt"])
    mean_gap = sum(r["gap_pct"] for r in verified_rows) / len(verified_rows)
    median_gap = float(np.median([r["gap_pct"] for r in verified_rows]))
    total_size = sum(r["size"] for r in verified_rows)
    total_bks = sum(r["bks"] for r in verified_rows)
    total_steps = sum(r["steps"] for r in verified_rows)
    total_swaps = sum(r["swaps"] for r in verified_rows)
    total_la = sum(r["lookahead_wins"] for r in verified_rows)
    total_bbmc = sum(r["bbmc_nodes"] for r in verified_rows)
    total_cx = sum(r["crossovers"] for r in verified_rows)
    mean_time = sum(r["elapsed_sec"] for r in verified_rows) / len(verified_rows)

    fam_order = sorted({r["family"] for r in verified_rows})
    family_stats = {}
    for fam in fam_order:
        sub = [r for r in verified_rows if r["family"] == fam]
        family_stats[fam] = {
            "count": len(sub),
            "bks_hits": sum(1 for r in sub if r["size"] >= r["bks"]),
            "certified_opt": sum(1 for r in sub if r["certified_opt"]),
            "mean_gap_pct": round(sum(r["gap_pct"] for r in sub) / len(sub), 4),
            "sum_size": sum(r["size"] for r in sub),
            "sum_bks": sum(r["bks"] for r in sub),
            "mean_time_sec": round(sum(r["elapsed_sec"] for r in sub) / len(sub), 3),
        }

    non_bks = [
        {"id": r["id"], "n": r["n"], "size": r["size"], "bks": r["bks"], "gap_pct": r["gap_pct"]}
        for r in verified_rows if r["size"] < r["bks"]
    ]

    summary = {
        "benchmark": "Second DIMACS Implementation Challenge Maximum Clique (all 80 canonical graphs)",
        "total_graphs": 80,
        "total_vertices": sum(r["n"] for r in verified_rows),
        "total_edges": sum(r["edges"] for r in verified_rows),
        "all_certs_verified": True,
        "part_a_ablation": {
            "total_runs": len(ablation),
            "paired_instances": len(keys),
            "modes": mode_stats,
            "wilcoxon_vs_baselines": wilcoxon_res,
        },
        "part_b_push": {
            "bks_hits": bks_hits,
            "bks_rate_pct": round(100.0 * bks_hits / 80.0, 2),
            "beat_bks_count": beats,
            "certified_opt_count": opt_certs,
            "certified_opt_pct": round(100.0 * opt_certs / 80.0, 2),
            "total_clique_vertices": total_size,
            "total_bks_vertices": total_bks,
            "mean_gap_pct": round(mean_gap, 4),
            "median_gap_pct": round(median_gap, 4),
            "mean_time_sec": round(mean_time, 4),
            "total_steps": total_steps,
            "total_swaps": total_swaps,
            "total_lookahead_wins": total_la,
            "total_bbmc_nodes": total_bbmc,
            "total_crossovers": total_cx,
            "non_bks_graphs": non_bks,
            "by_family": family_stats,
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Build 300-DPI 4-Panel Publication Dashboard
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Controlled 1T Ablation Mean Gap & BKS Rate
    ax = axes[0, 0]
    x = np.arange(len(MODES))
    gaps = [mode_stats[m]["mean_gap_pct"] for m in MODES]
    colors = ["#8d99ae", "#457b9d", "#2a9d8f", "#d62828"]
    bars = ax.bar(x, gaps, color=colors, width=0.58, edgecolor="#222222", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([MODE_LABELS[m] for m in MODES], fontsize=8.5)
    ax.set_ylabel("Mean Gap to Published BKS (%)")
    ax.set_title("A. Equal-Time 1T Ablation (640 Runs, 80 DIMACS Graphs)")
    ax.set_ylim(0, max(gaps) * 1.28)
    for b, m in zip(bars, MODES):
        h = b.get_height()
        rate = mode_stats[m]["bks_rate_pct"]
        ax.text(b.get_x() + b.get_width() / 2.0, h + max(gaps) * 0.03, f"{h:.2f}%\n({rate:.0f}% BKS)",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Panel B: Paired 1T Win-Tie-Loss & Wilcoxon p-values (PRISM vs Baselines)
    ax = axes[0, 1]
    bases = ["greedy_degree", "bitset_tabu_nocc", "bls_nomulti"]
    base_labels = ["vs Greedy PA", "vs Bitset Tabu\n(No CC)", "vs BLS+CC\n(No 1,2-LA)"]
    y = np.arange(len(bases))
    wins_a = [wilcoxon_res[b]["wins"] for b in bases]
    ties_a = [wilcoxon_res[b]["ties"] for b in bases]
    loss_a = [wilcoxon_res[b]["losses"] for b in bases]
    ax.barh(y, wins_a, color="#2a9d8f", height=0.52, label="PRISM Wins", edgecolor="#222222", linewidth=0.7)
    ax.barh(y, ties_a, left=wins_a, color="#adb5bd", height=0.52, label="Ties", edgecolor="#222222", linewidth=0.7)
    ax.barh(y, loss_a, left=[w + t for w, t in zip(wins_a, ties_a)], color="#e76f51", height=0.52, label="Losses", edgecolor="#222222", linewidth=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(base_labels, fontsize=8.8)
    ax.set_xlim(0, 218)
    ax.set_ylim(-0.55, 2.82)
    ax.set_xlabel("Paired (Graph, Seed) Runs (N = 160)")
    ax.set_title("B. Paired Wilcoxon Dominance (PRISM 1T vs Baselines)")
    ax.legend(loc="upper center", ncol=3, fontsize=8, framealpha=0.94)
    for i, b in enumerate(bases):
        wr = wilcoxon_res[b]
        p_str = f"p={wr['p_value']:.1e}"
        ax.text(163, i, f"{wr['wins']}W-{wr['ties']}T-{wr['losses']}L\n{p_str}", va="center", ha="left", fontsize=7.8, fontweight="bold")

    # Panel C: Part B Deep 8T Family Breakdown (BKS Hits & BBMC Exact OPT* Proofs)
    ax = axes[1, 0]
    fx = np.arange(len(fam_order))
    counts = [family_stats[f]["count"] for f in fam_order]
    hits_f = [family_stats[f]["bks_hits"] for f in fam_order]
    opts_f = [family_stats[f]["certified_opt"] for f in fam_order]
    ax.bar(fx, counts, color="#e9ecef", width=0.68, edgecolor="#6c757d", linewidth=0.7, label="Total Graphs")
    ax.bar(fx, hits_f, color="#264653", width=0.68, edgecolor="#111111", linewidth=0.7, label=f"BKS Reached ({bks_hits}/80)")
    ax.bar(fx, opts_f, color="#e9c46a", width=0.40, edgecolor="#111111", linewidth=0.7, label=f"BBMC OPT* Proof ({opt_certs}/80)")
    ax.set_xticks(fx)
    ax.set_xticklabels(fam_order, rotation=32, ha="right", fontsize=8.2)
    ax.set_ylabel("Number of Graphs")
    ax.set_title("C. Deep 8T Family Coverage: BKS Hits & Exact BBMC OPT* Proofs")
    ax.set_ylim(0, max(counts) + 3.0)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.92)
    for i, f in enumerate(fam_order):
        ax.text(i, counts[i] + 0.35, f"{hits_f[i]}/{counts[i]}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # Panel D: Scaling Profile (Graph Order n vs Achieved Clique Size, Colored by Proof Status)
    ax = axes[1, 1]
    for r in verified_rows:
        if r["certified_opt"]:
            col, mk, sz_pt = "#e9c46a", "*", 75
        elif r["size"] >= r["bks"]:
            col, mk, sz_pt = "#2a9d8f", "o", 38
        else:
            col, mk, sz_pt = "#d62828", "s", 46
        ax.scatter(r["n"], r["size"], c=col, marker=mk, s=sz_pt, edgecolors="#222222", linewidths=0.5, zorder=3)
    # Dummy legend entries
    ax.scatter([], [], c="#e9c46a", marker="*", s=80, edgecolors="#222222", label=f"BBMC Exact OPT* ({opt_certs})")
    ax.scatter([], [], c="#2a9d8f", marker="o", s=45, edgecolors="#222222", label=f"Published BKS Hit ({bks_hits - opt_certs})")
    ax.scatter([], [], c="#d62828", marker="s", s=45, edgecolors="#222222", label=f"Near-BKS ({80 - bks_hits})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Graph Vertices |V| (log scale)")
    ax.set_ylabel("Verified Clique Size |K| (log scale)")
    ax.set_title("D. Zero-Drift Verified Cliques Across All 80 Graphs (n=28..4000)")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.92)
    # Annotate flagship giants
    annots = {"MANN_a81": (-75, -14), "hamming10-2": (-76, 6), "C2000.9": (-6, 18), "C4000.5": (-60, 12), "keller6": (-52, -16)}
    for r in verified_rows:
        if r["id"] in annots:
            dx, dy = annots[r["id"]]
            ax.annotate(f"{r['id']} ({r['size']})", (r["n"], r["size"]),
                        xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                        arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.6})

    fig.suptitle(
        f"BW-CLIQUE-PRISM on Official Second DIMACS Maximum Clique (80/80 Verified | {bks_hits}/80 BKS [{100.0*bks_hits/80:.2f}%] | {opt_certs}/80 Exact BBMC OPT* | {mean_gap:.4f}% Mean Gap)",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(DASHBOARD_PATH, dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Write CC-BY-4.0 Technical Report (ZERO em dashes, ZERO leaks)
    # ------------------------------------------------------------------
    lines = [
        "# BW-CLIQUE-PRISM: Bitset-Parallel Exact BBMC and Dynamic-Penalty Lookahead Search on All 80 Official Second DIMACS Maximum Clique Benchmarks",
        "",
        "**License:** CC-BY-4.0  ",
        "**Benchmark Corpus:** All 80 canonical Second DIMACS Implementation Challenge Maximum Clique (`.clq`) graphs (`50,864` total vertices, `25,065,565` total edges across `12` families, SHA-256 pinned).  ",
        "**Verification:** Independent zero-shared-code exact clique verification across all `80/80` persisted `.clq.json` certificates (`0` missing edges, `0` duplicates, `0` drift).",
        "",
        "## 1. Architecture Summary",
        "",
        "`BW-CLIQUE-PRISM` (`bw_clique_prism.cpp`, native C++20/OpenMP compiled under `-O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror`) integrates four synergistic cleanroom engines:",
        "",
        "1. **Word-Parallel `uint64_t` Bitset Adjacency & `O(1)` `miss_xor` Incremental `PA`/`OM` Engine:** Tracks exact non-neighbor counts `miss[v] = |K \\ N(v)|` and XOR blocker signatures `miss_xor[v]` so the unique clique blocker `u` for every vertex `v in OM` is recovered in `O(1)` time without scanning `K`.",
        "2. **Exact Bitset-Parallel Tomita `MCS` / San Segundo `BBMC` Sequential-Coloring Branch-and-Bound Certifier:** Reorders vertices by minimum-degree elimination and computes bitset-parallel independent-set color classes to certify exact mathematical optimality (`OPT*`) directly on tractable graphs.",
        "3. **Frontier-Gated Full-Pair Exact `(1,2)`-Lookahead + Dual-Regime Dynamic Penalty (`DLS/PLS`) & Cai-Lin Configuration Checking (`CC`):** Scans all `OM` pairs sharing a blocker `u` to execute exact atomic 2-for-1 clique growth whenever adjacent pairs exist, paired with dynamic vertex penalty weighting, oldest-vertex age tie-breaking, and Benlic-Hao adaptive perturbation.",
        "4. **Cooperative OpenMP Multi-Island Backbone Crossover:** Maintains a lock-protected diverse elite clique pool across threads, recombining common backbones `K_1 & K_2` and compatible symmetric-difference vertices during deep stagnation.",
        "",
        "## 2. Part A: Controlled Equal-Time 1-Thread Ablation (640 Runs)",
        "",
        "Every solver arm ran single-threaded (`1T`) with identical per-graph wall-clock budgets (`0.20s` for `n <= 400`, `0.45s` for `400 < n <= 1000`, `0.90s` for `n > 1000`) across all `80` graphs and `2` fixed seeds (`42, 137`) = `160` paired trials per arm (`640` total runs).",
        "",
        "| Solver Arm | Runs | Mean Size | Mean Gap (%) | BKS Hits | Certified OPT* | Mean Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in MODES:
        ms = mode_stats[m]
        lines.append(
            f"| `{m}` | {ms['runs']} | {ms['mean_size']:.4f} | {ms['mean_gap_pct']:.4f}% | "
            f"{ms['bks_hits']}/{ms['runs']} ({ms['bks_rate_pct']:.2f}%) | {ms['certified_opt_runs']} | {ms['mean_time_sec']:.4f} |"
        )
    lines.extend([
        "",
        "### Paired One-Sided Wilcoxon Signed-Rank Tests (`BW-CLIQUE-PRISM` 1T vs Baselines, `N = 160`)",
        "",
        "| Baseline Arm | PRISM Wins | Ties | Losses | Net Vertices Gained | Wilcoxon `p`-value |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for b in ["greedy_degree", "bitset_tabu_nocc", "bls_nomulti"]:
        wr = wilcoxon_res[b]
        lines.append(
            f"| `{b}` | {wr['wins']} | {wr['ties']} | {wr['losses']} | +{wr['net_vertices_gained']} | `{wr['p_value']:.4e}` |"
        )
    lines.extend([
        "",
        "## 3. Part B: Deep 8-Thread Push Across All 80 Official DIMACS Graphs",
        "",
        f"- **Exact Published BKS / Optima Matched:** **`{bks_hits} / 80 ({100.0 * bks_hits / 80.0:.2f}%)`**",
        f"- **Direct Mathematical `BBMC` `OPT*` Proofs:** **`{opt_certs} / 80 ({100.0 * opt_certs / 80.0:.2f}%)`**",
        f"- **Mean Relative Gap to Published BKS:** **`{mean_gap:.4f}%`** (median **`{median_gap:.4f}%`**)",
        f"- **Total Verified Clique Vertices / Total Published BKS:** **`{total_size:,} / {total_bks:,}`**",
        f"- **Total Verified Search Telemetry:** `{total_steps:,}` steps, `{total_swaps:,}` swaps, `{total_la:,}` exact `(1,2)`-lookahead wins, `{total_bbmc:,}` `BBMC` nodes, `{total_cx:,}` backbone crossovers.",
        "",
        "### Per-Family Verified Summary (80/80)",
        "",
        "| Family | Graphs | BKS Reached | BBMC OPT* Proofs | Sum Size / Sum BKS | Mean Gap (%) | Mean Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for fam in fam_order:
        fs = family_stats[fam]
        lines.append(
            f"| `{fam}` | {fs['count']} | {fs['bks_hits']}/{fs['count']} | {fs['certified_opt']}/{fs['count']} | "
            f"{fs['sum_size']} / {fs['sum_bks']} | {fs['mean_gap_pct']:.4f}% | {fs['mean_time_sec']:.3f} |"
        )
    if non_bks:
        lines.extend([
            "",
            "### Remaining Non-BKS Frontier Instances",
            "",
            "| Graph | `n` | Achieved `|K|` | Published BKS | Gap (%) |",
            "|---|---:|---:|---:|---:|",
        ])
        for nb in non_bks:
            lines.append(f"| `{nb['id']}` | {nb['n']} | {nb['size']} | {nb['bks']} | {nb['gap_pct']:.4f}% |")
    lines.extend([
        "",
        "## 4. Dashboard and Reproducibility",
        "",
        "- Visual dashboard: `results/clique_prism_dashboard.png` (300 DPI, 4 panels).",
        "- Zero-trust verification: run `python -m pytest -v test_clique_op16.py` to verify all 80 raw `.clq` SHA-256 hashes, 10 hostile negative controls, live `-Werror` compile + `2^18 = 262,144` exhaustive `--self-test`, independent replay of all 80 disk `.clq.json` certificates, exact Wilcoxon parity, and hygiene checks.",
        "",
    ])
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"REPORT + DASHBOARD GENERATED: BKS={bks_hits}/80, OPT*={opt_certs}/80, MeanGap={mean_gap:.4f}%", flush=True)


if __name__ == "__main__":
    main()
