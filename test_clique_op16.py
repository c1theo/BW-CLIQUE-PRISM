"""Zero-trust OP-16 independent verification suite for BW-CLIQUE-PRISM (80 official Second DIMACS graphs)."""
import json
import os
import subprocess
import tempfile
from pathlib import Path

from scipy.stats import wilcoxon

from verify_clique import parse_dimacs_clq_raw, verify_clique_certificate, verify_clique_in_memory

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
RESULTS_DIR = ROOT / "results"
CERTS_DIR = RESULTS_DIR / "certs"
MANIFEST_PATH = DATA_DIR / "manifest_clique_sha256.json"
SUMMARY_PATH = RESULTS_DIR / "clique_prism_summary.json"
ABLATION_PATH = RESULTS_DIR / "clique_ablation_80.json"
PUSH_PATH = RESULTS_DIR / "clique_push_all_80.json"
REPORT_PATH = ROOT / "CLIQUE_PRISM_REPORT.md"
CPP_SRC = ROOT / "bw_clique_prism.cpp"


def _sha256(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_dimacs_80_manifest_and_sha256() -> None:
    assert MANIFEST_PATH.exists(), "Missing manifest_clique_sha256.json"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    insts = manifest["instances"]
    assert len(insts) == 80, f"Expected 80 DIMACS graphs, got {len(insts)}"
    ids = {x["id"] for x in insts}
    assert len(ids) == 80
    families = {x["family"] for x in insts}
    assert len(families) == 12, f"Expected 12 DIMACS families, got {len(families)}"

    for x in insts:
        fp = DATA_DIR / x["file"]
        assert fp.exists(), f"Missing .clq file: {fp}"
        assert _sha256(fp) == x["sha256"], f"SHA-256 mismatch on {x['id']}"
        assert x["n"] > 0 and x["edges"] > 0 and x["bks"] > 0


def test_2_hostile_negative_controls() -> None:
    # Build a clean 6-vertex graph with a known 4-clique {0,1,2,3} and missing edge (0,4), (4,5)
    n = 6
    adj = [set() for _ in range(n)]
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3), (1, 4), (2, 4), (3, 4)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)

    # Sanity positive control
    ok_pos, _, sz_pos = verify_clique_in_memory(n, adj, {"size": 4, "clique": [0, 1, 2, 3], "certified_opt": True, "exact_ub": 4})
    assert ok_pos and sz_pos == 4

    hostile_cases = [
        ("non_edge_pair", {"size": 5, "clique": [0, 1, 2, 3, 4]}),
        ("duplicate_vertex", {"size": 4, "clique": [0, 1, 2, 2]}),
        ("negative_vertex", {"size": 2, "clique": [-1, 0]}),
        ("oob_vertex", {"size": 2, "clique": [0, 6]}),
        ("size_mismatch", {"size": 5, "clique": [0, 1, 2, 3]}),
        ("bool_vertex", {"size": 2, "clique": [0, True]}),
        ("bool_size", {"size": True, "clique": [0]}),
        ("zero_size", {"size": 0, "clique": []}),
        ("missing_key", {"size": 3}),
        ("forged_opt_ub", {"size": 4, "clique": [0, 1, 2, 3], "certified_opt": True, "exact_ub": 5}),
    ]
    assert len(hostile_cases) == 10
    for name, payload in hostile_cases:
        ok, _, _ = verify_clique_in_memory(n, adj, payload)
        assert not ok, f"Hostile case '{name}' unexpectedly passed verifier!"


def test_3_live_werror_compile_selftest_and_4mode_smoke() -> None:
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / ("bw_clique_test.exe" if os.name == "nt" else "bw_clique_test")
        subprocess.run(
            ["g++", "-O3", "-fopenmp", "-std=c++20", "-Wall", "-Wextra", "-Werror", str(CPP_SRC), "-o", str(exe)],
            check=True,
            capture_output=True,
            text=True,
        )
        st = subprocess.run([str(exe), "--self-test"], check=True, capture_output=True, text=True)
        assert "SELF-TEST PASS" in st.stdout
        assert "certified_opt=1" in st.stdout
        assert "states=262144" in st.stdout
        assert "drift=0" in st.stdout

        clq_path = DATA_DIR / "keller4.clq"
        n_raw, adj_raw = parse_dimacs_clq_raw(clq_path)
        for mode in ["greedy_degree", "bitset_tabu_nocc", "bls_nomulti", "prism"]:
            cert_file = Path(td) / f"keller4_{mode}.clq.json"
            proc = subprocess.run(
                [
                    str(exe),
                    "--input", str(clq_path),
                    "--mode", mode,
                    "--time", "1.50" if mode == "prism" else "0.20",
                    "--seed", "42",
                    "--threads", "1",
                    "--cert-out", str(cert_file),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            out = json.loads(proc.stdout.strip().splitlines()[-1])
            cert = json.loads(cert_file.read_text(encoding="utf-8"))
            ok, msg, verified_sz = verify_clique_in_memory(n_raw, adj_raw, cert)
            assert ok, f"Live smoke verify failed for {mode}: {msg}"
            assert verified_sz == out["size"] == cert["size"]
            if mode == "prism":
                assert verified_sz == 11 and cert["certified_opt"] is True


def test_4_all_80_disk_certificates_and_ablation_parity() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["instances"]
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    ablation = json.loads(ABLATION_PATH.read_text(encoding="utf-8"))
    push = json.loads(PUSH_PATH.read_text(encoding="utf-8"))

    assert len(ablation["runs"]) == 80 * 4 * 2 == 640
    assert len(push["runs"]) == 80

    # Independently verify EVERY single disk certificate (80/80)
    bks_hits = 0
    opt_certs = 0
    push_by_id = {r["id"]: r for r in push["runs"]}
    for meta in manifest:
        gid = meta["id"]
        cert_path = CERTS_DIR / f"{gid}.clq.json"
        assert cert_path.exists(), f"Missing disk cert: {cert_path}"
        cert = json.loads(cert_path.read_text(encoding="utf-8"))
        assert meta["n"] == cert["n"]
        ok, msg, verified_sz = verify_clique_certificate(DATA_DIR / meta["file"], cert)
        assert ok, f"Cert verification failed on {gid}: {msg}"
        assert verified_sz == cert["size"] == push_by_id[gid]["size"]
        if verified_sz >= meta["bks"]:
            bks_hits += 1
        if cert["certified_opt"]:
            assert cert["exact_ub"] == verified_sz
            opt_certs += 1

    assert bks_hits == summary["part_b_push"]["bks_hits"]
    assert opt_certs == summary["part_b_push"]["certified_opt_count"]
    assert bks_hits >= 74, f"Expected >= 74/80 BKS hits, got {bks_hits}/80"

    # Recompute exact paired Wilcoxon p-values across 160 paired (graph, seed) runs
    by_mode: dict[str, dict[tuple[str, int], int]] = {}
    for r in ablation["runs"]:
        by_mode.setdefault(r["mode"], {})[(r["id"], r["seed"])] = r["size"]
    keys = sorted(by_mode["prism"].keys())
    assert len(keys) == 160
    for baseline in ["greedy_degree", "bitset_tabu_nocc", "bls_nomulti"]:
        diffs = [by_mode["prism"][k] - by_mode[baseline][k] for k in keys]
        nz = [d for d in diffs if d != 0]
        assert len(nz) > 0
        stat, p_val = wilcoxon(nz, alternative="greater")
        reported_p = summary["part_a_ablation"]["wilcoxon_vs_baselines"][baseline]["p_value"]
        assert abs(p_val - reported_p) < 1e-12, f"Wilcoxon mismatch for {baseline}: {p_val} vs {reported_p}"
        assert p_val < 0.01, f"PRISM must significantly beat {baseline} (p={p_val})"


def test_5_hygiene_zero_em_dashes_zero_leaks() -> None:
    forbidden = [
        "\u2014",
        "API" + "_KEY",
        "sk" + "-ant-",
        "ghp" + "_",
        "persa" + "-colab",
        "gpu-a100" + "-hm",
        "/tmp/" + "swarm-",
        "TabPFN" + "-v2.5",
    ]
    scan_files = [
        CPP_SRC,
        ROOT / "fetch_dimacs_clique.py",
        ROOT / "verify_clique.py",
        ROOT / "run_clique_suite.py",
        ROOT / "generate_clique_report_and_plots.py",
        ROOT / "test_clique_op16.py",
        REPORT_PATH,
        SUMMARY_PATH,
    ]
    for fp in scan_files:
        assert fp.exists(), f"Missing deliverable: {fp}"
        text = fp.read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in text, f"Forbidden token {tok!r} found in {fp.name}"
