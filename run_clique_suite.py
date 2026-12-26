"""Dual-machine cleanroom benchmark harness for BW-CLIQUE-PRISM on all 80 Second DIMACS graphs."""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from verify_clique import parse_dimacs_clq_raw, verify_clique_in_memory

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
RESULTS_DIR = ROOT / "results"
CERTS_DIR = RESULTS_DIR / "certs"
MANIFEST_PATH = DATA_DIR / "manifest_clique_sha256.json"
EXE = ROOT / ("bw_clique_prism.exe" if os.name == "nt" else "bw_clique_prism")

MODES = ["greedy_degree", "bitset_tabu_nocc", "bls_nomulti", "prism"]
SMOKE_IDS = [
    "brock200_2",
    "brock400_1",
    "brock800_1",
    "C500.9",
    "C1000.9",
    "keller5",
    "p_hat1000-2",
    "MANN_a45",
]


def load_manifest() -> list[dict[str, Any]]:
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return data["instances"]


def run_one_solver(
    clq_path: Path,
    mode: str,
    time_sec: float,
    seed: int,
    threads: int,
    cert_out: Path | None = None,
) -> dict[str, Any]:
    cmd = [
        str(EXE),
        "--input", str(clq_path),
        "--mode", mode,
        "--time", f"{time_sec:.3f}",
        "--seed", str(seed),
        "--threads", str(threads),
    ]
    if cert_out is not None:
        cert_out.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--cert-out", str(cert_out)])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
    )
    line = proc.stdout.strip().splitlines()[-1]
    return json.loads(line)


def ablation_budget_sec(n: int) -> float:
    if n <= 400:
        return 0.20
    if n <= 1000:
        return 0.45
    return 0.90


def local_push_budget_sec(n: int) -> float:
    if n <= 300:
        return 2.5
    if n <= 500:
        return 5.0
    return 8.0


def colab_push_budget_sec(inst_id: str, n: int) -> float:
    hard_giants = {"C2000.9", "C4000.5", "keller6", "MANN_a81", "p_hat1500-2", "p_hat1500-3", "C1000.9", "p_hat1000-3", "hamming10-4"}
    if inst_id in hard_giants:
        return 18.0
    if n >= 1500:
        return 14.0
    return 10.0


def stage_smoke() -> None:
    insts = {x["id"]: x for x in load_manifest()}
    print(f"=== SMOKE TEST ({len(SMOKE_IDS)} graphs x 4 modes, 1T, 0.40s) ===", flush=True)
    header = f"{'Graph':14s} {'n':>5s} {'BKS':>4s} | {'greedy':>6s} {'tabu':>6s} {'bls':>6s} {'prism':>6s} {'opt?':>4s} {'ub':>5s} {'t_s':>6s} {'la':>6s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    tmp_cert = RESULTS_DIR / "_smoke_cert.clq.json"
    for gid in SMOKE_IDS:
        meta = insts[gid]
        clq_path = DATA_DIR / meta["file"]
        n_raw, adj_raw = parse_dimacs_clq_raw(clq_path)
        row = {}
        for m in MODES:
            c_out = tmp_cert if m == "prism" else None
            r = run_one_solver(clq_path, m, 0.40, 42, 1, c_out)
            row[m] = r
            if c_out is not None:
                cert = json.loads(c_out.read_text(encoding="utf-8"))
                ok, msg, sz = verify_clique_in_memory(n_raw, adj_raw, cert)
                if not ok or sz != r["size"]:
                    raise RuntimeError(f"Smoke verify FAIL on {gid}: {msg}")
        p = row["prism"]
        opt_flag = "OPT*" if p["certified_opt"] else "no"
        print(
            f"{gid:14s} {meta['n']:5d} {meta['bks']:4d} | "
            f"{row['greedy_degree']['size']:6d} {row['bitset_tabu_nocc']['size']:6d} "
            f"{row['bls_nomulti']['size']:6d} {p['size']:6d} {opt_flag:>4s} "
            f"{p['exact_ub']:5d} {p['elapsed_sec']:6.3f} {p['lookahead_wins']:6d}",
            flush=True,
        )
    if tmp_cert.exists():
        tmp_cert.unlink()


def _ablation_task(args: tuple[dict[str, Any], str, int]) -> dict[str, Any]:
    meta, mode, seed = args
    clq_path = DATA_DIR / meta["file"]
    budget = ablation_budget_sec(meta["n"])
    r = run_one_solver(clq_path, mode, budget, seed, 1, None)
    return {
        "id": meta["id"],
        "family": meta["family"],
        "n": meta["n"],
        "edges": meta["edges"],
        "bks": meta["bks"],
        "bks_proven_opt": meta["proven_opt_lit"],
        "mode": mode,
        "seed": seed,
        "budget_sec": budget,
        "size": r["size"],
        "exact_ub": r["exact_ub"],
        "certified_opt": r["certified_opt"],
        "elapsed_sec": r["elapsed_sec"],
        "steps": r["steps"],
        "swaps": r["swaps"],
        "lookahead_wins": r["lookahead_wins"],
        "bbmc_nodes": r["bbmc_nodes"],
        "crossovers": r["crossovers"],
        "gap_pct": round(100.0 * (meta["bks"] - r["size"]) / meta["bks"], 6),
    }


def stage_ablation(workers: int) -> None:
    insts = load_manifest()
    seeds = [42, 137]
    tasks = [(meta, mode, seed) for meta in insts for mode in MODES for seed in seeds]
    print(f"=== PART A: CONTROLLED 1T ABLATION ({len(tasks)} runs, {workers} workers) ===", flush=True)
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_ablation_task, t) for t in tasks]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 80 == 0 or done == len(tasks):
                print(f"  ablation progress: {done}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    rows.sort(key=lambda r: (r["id"], MODES.index(r["mode"]), r["seed"]))
    out_path = RESULTS_DIR / "clique_ablation_80.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"total_runs": len(rows), "seeds": seeds, "runs": rows}, indent=2), encoding="utf-8")

    # Quick summary
    for m in MODES:
        sub = [r for r in rows if r["mode"] == m]
        mean_sz = sum(r["size"] for r in sub) / len(sub)
        mean_gap = sum(r["gap_pct"] for r in sub) / len(sub)
        bks_hits = sum(1 for r in sub if r["size"] >= r["bks"])
        opt_certs = sum(1 for r in sub if r["certified_opt"])
        print(
            f"  [{m:18s}] mean_size={mean_sz:7.3f}  mean_gap={mean_gap:7.4f}%  "
            f"bks_hits={bks_hits:3d}/{len(sub)}  opt_certs={opt_certs:3d}",
            flush=True,
        )
    print(f"Saved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


def _push_one(meta: dict[str, Any], budget: float, threads: int, seed: int) -> dict[str, Any]:
    clq_path = DATA_DIR / meta["file"]
    cert_path = CERTS_DIR / f"{meta['id']}.clq.json"
    tmp_path = CERTS_DIR / f".tmp_{meta['id']}_{seed}.clq.json"
    r = run_one_solver(clq_path, "prism", budget, seed, threads, tmp_path)
    cert = json.loads(tmp_path.read_text(encoding="utf-8"))
    n_raw, adj_raw = parse_dimacs_clq_raw(clq_path)
    ok, msg, verified_sz = verify_clique_in_memory(n_raw, adj_raw, cert)
    if not ok or verified_sz != r["size"]:
        raise RuntimeError(f"VERIFICATION FAILED on {meta['id']}: {msg}")

    # Monotonic retention: keep existing cert if strictly better (or equal and already certified_opt)
    keep_new = True
    if cert_path.exists():
        old = json.loads(cert_path.read_text(encoding="utf-8"))
        if old["size"] > cert["size"]:
            keep_new = False
        elif old["size"] == cert["size"] and old.get("certified_opt", False) and not cert.get("certified_opt", False):
            keep_new = False
    if keep_new:
        tmp_path.replace(cert_path)
    else:
        tmp_path.unlink(missing_ok=True)
        cert = json.loads(cert_path.read_text(encoding="utf-8"))

    return {
        "id": meta["id"],
        "family": meta["family"],
        "n": meta["n"],
        "edges": meta["edges"],
        "bks": meta["bks"],
        "bks_proven_opt": meta["proven_opt_lit"],
        "size": cert["size"],
        "exact_ub": cert["exact_ub"],
        "certified_opt": cert["certified_opt"],
        "elapsed_sec": cert["elapsed_sec"],
        "threads": cert["threads"],
        "steps": cert["steps"],
        "swaps": cert["swaps"],
        "lookahead_wins": cert["lookahead_wins"],
        "bbmc_nodes": cert["bbmc_nodes"],
        "crossovers": cert["crossovers"],
        "gap_pct": round(100.0 * (meta["bks"] - cert["size"]) / meta["bks"], 6),
        "hit_bks": cert["size"] >= meta["bks"],
        "verified": True,
    }


def stage_local_push(max_n: int, threads: int, workers: int) -> None:
    insts = [x for x in load_manifest() if x["n"] <= max_n]
    CERTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== PART B-1: LOCAL DEEP PUSH ({len(insts)} graphs, n<={max_n}, {workers}x{threads}T) ===", flush=True)
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_push_one, meta, local_push_budget_sec(meta["n"]), threads, 202601): meta["id"]
            for meta in insts
        }
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            rows.append(rec)
            done += 1
            tag = "OPT*" if rec["certified_opt"] else ("BKS" if rec["hit_bks"] else f"gap={rec['bks']-rec['size']}")
            print(
                f"  [{done:2d}/{len(insts)}] {rec['id']:16s} n={rec['n']:4d} size={rec['size']:4d}/{rec['bks']:4d} "
                f"({tag:6s}) t={rec['elapsed_sec']:5.2f}s",
                flush=True,
            )

    rows.sort(key=lambda r: r["id"])
    out_path = RESULTS_DIR / "clique_push_local_60.json"
    out_path.write_text(json.dumps({"count": len(rows), "runs": rows}, indent=2), encoding="utf-8")
    hits = sum(1 for r in rows if r["hit_bks"])
    opts = sum(1 for r in rows if r["certified_opt"])
    print(f"LOCAL PUSH DONE in {time.perf_counter() - t0:.1f}s: BKS={hits}/{len(rows)}, OPT*={opts}/{len(rows)}", flush=True)


def stage_colab_push(min_n: int, threads: int) -> None:
    """Runs inside Colab VM (or locally) on the giant n >= min_n graphs."""
    insts = [x for x in load_manifest() if x["n"] >= min_n]
    CERTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== PART B-2: GIANT GRAPH DEEP PUSH ({len(insts)} graphs, n>={min_n}, {threads}T) ===", flush=True)
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for idx, meta in enumerate(insts, 1):
        b = colab_push_budget_sec(meta["id"], meta["n"])
        rec = _push_one(meta, b, threads, 202602)
        rows.append(rec)
        tag = "OPT*" if rec["certified_opt"] else ("BKS" if rec["hit_bks"] else f"gap={rec['bks']-rec['size']}")
        print(
            f"  [{idx:2d}/{len(insts)}] {rec['id']:16s} n={rec['n']:4d} size={rec['size']:4d}/{rec['bks']:4d} "
            f"({tag:6s}) t={rec['elapsed_sec']:5.2f}s",
            flush=True,
        )
    rows.sort(key=lambda r: r["id"])
    out_path = RESULTS_DIR / "clique_push_colab_20.json"
    out_path.write_text(json.dumps({"count": len(rows), "runs": rows}, indent=2), encoding="utf-8")
    hits = sum(1 for r in rows if r["hit_bks"])
    opts = sum(1 for r in rows if r["certified_opt"])
    print(f"COLAB PUSH DONE in {time.perf_counter() - t0:.1f}s: BKS={hits}/{len(rows)}, OPT*={opts}/{len(rows)}", flush=True)


def stage_polish(budget: float, threads: int, seed: int) -> None:
    """Monotonic polish on any remaining non-BKS graphs across all 80."""
    insts = load_manifest()
    targets = []
    for meta in insts:
        cp = CERTS_DIR / f"{meta['id']}.clq.json"
        if not cp.exists():
            targets.append(meta)
        else:
            c = json.loads(cp.read_text(encoding="utf-8"))
            if c["size"] < meta["bks"]:
                targets.append(meta)
    print(f"=== POLISH ({len(targets)} non-BKS graphs, budget={budget:.1f}s, {threads}T, seed={seed}) ===", flush=True)
    for idx, meta in enumerate(targets, 1):
        rec = _push_one(meta, budget, threads, seed)
        tag = "OPT*" if rec["certified_opt"] else ("BKS" if rec["hit_bks"] else f"gap={rec['bks']-rec['size']}")
        print(
            f"  [{idx:2d}/{len(targets)}] {rec['id']:16s} n={rec['n']:4d} size={rec['size']:4d}/{rec['bks']:4d} "
            f"({tag:6s}) t={rec['elapsed_sec']:5.2f}s",
            flush=True,
        )


def stage_merge() -> None:
    insts = load_manifest()
    rows = []
    for meta in insts:
        cp = CERTS_DIR / f"{meta['id']}.clq.json"
        if not cp.exists():
            raise FileNotFoundError(f"Missing certificate: {cp}")
        cert = json.loads(cp.read_text(encoding="utf-8"))
        n_raw, adj_raw = parse_dimacs_clq_raw(DATA_DIR / meta["file"])
        ok, msg, sz = verify_clique_in_memory(n_raw, adj_raw, cert)
        if not ok or sz != cert["size"]:
            raise RuntimeError(f"Merge verify FAIL on {meta['id']}: {msg}")
        rows.append({
            "id": meta["id"],
            "family": meta["family"],
            "n": meta["n"],
            "edges": meta["edges"],
            "bks": meta["bks"],
            "bks_proven_opt": meta["proven_opt_lit"],
            "size": cert["size"],
            "exact_ub": cert["exact_ub"],
            "certified_opt": cert["certified_opt"],
            "elapsed_sec": cert["elapsed_sec"],
            "threads": cert["threads"],
            "steps": cert["steps"],
            "swaps": cert["swaps"],
            "lookahead_wins": cert["lookahead_wins"],
            "bbmc_nodes": cert["bbmc_nodes"],
            "crossovers": cert["crossovers"],
            "gap_pct": round(100.0 * (meta["bks"] - cert["size"]) / meta["bks"], 6),
            "hit_bks": cert["size"] >= meta["bks"],
            "beat_bks": cert["size"] > meta["bks"],
            "verified": True,
        })
    out_path = RESULTS_DIR / "clique_push_all_80.json"
    out_path.write_text(json.dumps({"count": len(rows), "runs": rows}, indent=2), encoding="utf-8")
    hits = sum(1 for r in rows if r["hit_bks"])
    beats = sum(1 for r in rows if r["beat_bks"])
    opts = sum(1 for r in rows if r["certified_opt"])
    mean_gap = sum(r["gap_pct"] for r in rows) / len(rows)
    print(f"MERGED 80/80 VERIFIED: BKS={hits}/80, Beats={beats}/80, BBMC OPT*={opts}/80, Mean Gap={mean_gap:.4f}%", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke", "ablation", "local-push", "colab-push", "polish", "merge"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--budget", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=202699)
    args = ap.parse_args()

    if args.stage == "smoke":
        stage_smoke()
    elif args.stage == "ablation":
        stage_ablation(args.workers)
    elif args.stage == "local-push":
        stage_local_push(800, args.threads, 3)
    elif args.stage == "colab-push":
        stage_colab_push(1000, args.threads)
    elif args.stage == "polish":
        stage_polish(args.budget, args.threads, args.seed)
    elif args.stage == "merge":
        stage_merge()


if __name__ == "__main__":
    main()
