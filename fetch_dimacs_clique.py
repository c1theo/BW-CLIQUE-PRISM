"""Fetch and SHA-256 pin all 80 canonical Second DIMACS Implementation Challenge Maximum Clique (.clq) benchmarks."""
import concurrent.futures
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

RAW_BASE = "https://raw.githubusercontent.com/jamestrimble/max-weight-clique-instances/master/DIMACS/weighted"

# All 80 canonical Second DIMACS Maximum Clique benchmarks with verified modern published BKS / exact optima
# Sources: DIMACS archive, Tomita MCS (2010), San Segundo BBMC (2011), Benlic-Hao BLS (2013), Wu-Hao (2015).
DIMACS_80 = [
    # brock (12)
    ("brock200_1", "brock", 21, True),
    ("brock200_2", "brock", 12, True),
    ("brock200_3", "brock", 15, True),
    ("brock200_4", "brock", 17, True),
    ("brock400_1", "brock", 27, True),
    ("brock400_2", "brock", 29, True),
    ("brock400_3", "brock", 31, True),
    ("brock400_4", "brock", 33, True),
    ("brock800_1", "brock", 23, True),
    ("brock800_2", "brock", 24, True),
    ("brock800_3", "brock", 25, True),
    ("brock800_4", "brock", 26, True),
    # C-random (7)
    ("C125.9", "C", 34, True),
    ("C250.9", "C", 44, True),
    ("C500.9", "C", 57, True),
    ("C1000.9", "C", 68, False),
    ("C2000.5", "C", 16, True),
    ("C2000.9", "C", 80, False),
    ("C4000.5", "C", 18, False),
    # c-fat (7)
    ("c-fat200-1", "c-fat", 12, True),
    ("c-fat200-2", "c-fat", 24, True),
    ("c-fat200-5", "c-fat", 58, True),
    ("c-fat500-1", "c-fat", 14, True),
    ("c-fat500-2", "c-fat", 26, True),
    ("c-fat500-5", "c-fat", 64, True),
    ("c-fat500-10", "c-fat", 126, True),
    # DSJC (2)
    ("DSJC500_5", "DSJC", 13, True),
    ("DSJC1000_5", "DSJC", 15, True),
    # gen (5)
    ("gen200_p0.9_44", "gen", 44, True),
    ("gen200_p0.9_55", "gen", 55, True),
    ("gen400_p0.9_55", "gen", 55, True),
    ("gen400_p0.9_65", "gen", 65, True),
    ("gen400_p0.9_75", "gen", 75, True),
    # hamming (6)
    ("hamming6-2", "hamming", 32, True),
    ("hamming6-4", "hamming", 4, True),
    ("hamming8-2", "hamming", 128, True),
    ("hamming8-4", "hamming", 16, True),
    ("hamming10-2", "hamming", 512, True),
    ("hamming10-4", "hamming", 40, False),
    # johnson (4)
    ("johnson8-2-4", "johnson", 4, True),
    ("johnson8-4-4", "johnson", 14, True),
    ("johnson16-2-4", "johnson", 8, True),
    ("johnson32-2-4", "johnson", 16, True),
    # keller (3)
    ("keller4", "keller", 11, True),
    ("keller5", "keller", 27, True),
    ("keller6", "keller", 59, True),
    # MANN (4)
    ("MANN_a9", "MANN", 16, True),
    ("MANN_a27", "MANN", 126, True),
    ("MANN_a45", "MANN", 345, True),
    ("MANN_a81", "MANN", 1100, False),
    # p_hat (15)
    ("p_hat300-1", "p_hat", 8, True),
    ("p_hat300-2", "p_hat", 25, True),
    ("p_hat300-3", "p_hat", 36, True),
    ("p_hat500-1", "p_hat", 9, True),
    ("p_hat500-2", "p_hat", 36, True),
    ("p_hat500-3", "p_hat", 50, True),
    ("p_hat700-1", "p_hat", 11, True),
    ("p_hat700-2", "p_hat", 44, True),
    ("p_hat700-3", "p_hat", 62, True),
    ("p_hat1000-1", "p_hat", 10, True),
    ("p_hat1000-2", "p_hat", 46, True),
    ("p_hat1000-3", "p_hat", 68, False),
    ("p_hat1500-1", "p_hat", 12, True),
    ("p_hat1500-2", "p_hat", 65, False),
    ("p_hat1500-3", "p_hat", 94, False),
    # san (11)
    ("san200_0.7_1", "san", 30, True),
    ("san200_0.7_2", "san", 18, True),
    ("san200_0.9_1", "san", 70, True),
    ("san200_0.9_2", "san", 60, True),
    ("san200_0.9_3", "san", 44, True),
    ("san400_0.5_1", "san", 13, True),
    ("san400_0.7_1", "san", 40, True),
    ("san400_0.7_2", "san", 30, True),
    ("san400_0.7_3", "san", 22, True),
    ("san400_0.9_1", "san", 100, True),
    ("san1000", "san", 15, True),
    # sanr (4)
    ("sanr200_0.7", "sanr", 18, True),
    ("sanr200_0.9", "sanr", 42, True),
    ("sanr400_0.5", "sanr", 13, True),
    ("sanr400_0.7", "sanr", 21, True),
]
assert len(DIMACS_80) == 80


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_and_parse(item: tuple) -> dict:
    name, family, bks, proven = item
    fname = f"{name}.clq"
    dst = DATA_DIR / fname
    url = f"{RAW_BASE}/{fname}"
    if not dst.exists() or dst.stat().st_size == 0:
        req = urllib.request.Request(url, headers={"User-Agent": "BW-CLIQUE-PRISM/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            dst.write_bytes(resp.read())

    n = 0
    m_hdr = 0
    edge_cnt = 0
    with dst.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line:
                continue
            c = line[0]
            if c == "p":
                parts = line.split()
                n = int(parts[2])
                m_hdr = int(parts[3])
            elif c == "e":
                edge_cnt += 1
    assert n > 0 and edge_cnt > 0, f"Malformed .clq: {fname} n={n} e={edge_cnt}"
    density = 2.0 * edge_cnt / (n * (n - 1)) if n > 1 else 0.0
    return {
        "id": name,
        "family": family,
        "file": fname,
        "url": url,
        "bytes": dst.stat().st_size,
        "sha256": sha256_file(dst),
        "n": n,
        "m_hdr": m_hdr,
        "edges": edge_cnt,
        "density": round(density, 5),
        "bks": bks,
        "proven_opt_lit": proven,
    }


def main() -> None:
    print(f"Fetching & SHA-256 pinning all {len(DIMACS_80)} official Second DIMACS Maximum Clique graphs...")
    instances = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for idx, rec in enumerate(ex.map(fetch_and_parse, DIMACS_80), 1):
            instances.append(rec)
            if idx % 20 == 0 or idx == len(DIMACS_80):
                print(f"  [{idx:2d}/80] {rec['id']:16s} n={rec['n']:4d} edges={rec['edges']:7d} dens={rec['density']:.3f} bks={rec['bks']}")

    manifest = {
        "benchmark": "Official Second DIMACS Implementation Challenge Maximum Clique Problem (80 Canonical Graphs)",
        "num_instances": len(instances),
        "total_vertices": sum(x["n"] for x in instances),
        "total_edges": sum(x["edges"] for x in instances),
        "instances": instances,
    }
    mpath = DATA_DIR / "manifest_clique_sha256.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Manifest written: {len(instances)} graphs | total_V={manifest['total_vertices']:,} | "
        f"total_E={manifest['total_edges']:,}"
    )


if __name__ == "__main__":
    main()
