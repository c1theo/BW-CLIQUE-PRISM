"""Independent zero-shared-code exact verifier for Second DIMACS Maximum Clique (.clq.json) certificates."""
from pathlib import Path
from typing import Any


def parse_dimacs_clq_raw(clq_path: Path) -> tuple[int, list[set[int]]]:
    """Parse strictly (n, adjacency sets) from a raw DIMACS .clq file (ignoring comments and vertex weights)."""
    n = 0
    adj: list[set[int]] = []
    with clq_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line:
                continue
            c = line[0]
            if c == "p":
                parts = line.split()
                n = int(parts[2])
                adj = [set() for _ in range(n)]
            elif c == "e":
                parts = line.split()
                u = int(parts[1]) - 1
                v = int(parts[2]) - 1
                if u != v and 0 <= u < n and 0 <= v < n:
                    adj[u].add(v)
                    adj[v].add(u)
    if n <= 0:
        raise ValueError(f"Failed to parse problem header from {clq_path}")
    return n, adj


def verify_clique_in_memory(
    n: int,
    adj: list[set[int]],
    cert: dict[str, Any],
) -> tuple[bool, str, int]:
    """Zero-trust verification that cert['clique'] is a valid clique of exact size cert['size']."""
    if not isinstance(cert, dict):
        return False, "certificate must be a dict", -1
    if "clique" not in cert or "size" not in cert:
        return False, "missing required keys 'clique' or 'size'", -1

    claimed = cert["size"]
    if isinstance(claimed, bool) or not isinstance(claimed, int):
        return False, f"claimed size must be strict int, got {type(claimed).__name__}", -1
    if claimed <= 0:
        return False, f"claimed size must be positive, got {claimed}", -1

    clique = cert["clique"]
    if not isinstance(clique, list):
        return False, "clique must be a list", -1
    if len(clique) != claimed:
        return False, f"len(clique)={len(clique)} != claimed size={claimed}", -1

    seen = set()
    for idx, v in enumerate(clique):
        if isinstance(v, bool) or not isinstance(v, int):
            return False, f"clique[{idx}] is not strict int: {v!r}", -1
        if v < 0 or v >= n:
            return False, f"clique[{idx}]={v} out of bounds [0, {n - 1}]", -1
        if v in seen:
            return False, f"duplicate vertex {v} in clique", -1
        seen.add(v)

    # Check EVERY pair (u, v) in clique is an actual edge in raw .clq
    k = len(clique)
    for i in range(k):
        u = clique[i]
        nu = adj[u]
        for j in range(i + 1, k):
            v = clique[j]
            if v not in nu:
                return False, f"missing edge ({u}, {v}) between clique vertices", -1

    if cert.get("certified_opt", False):
        ub = cert.get("exact_ub", -1)
        if isinstance(ub, bool) or not isinstance(ub, int) or ub != claimed:
            return False, f"invalid exact_ub={ub} for certified_opt with size={claimed}", -1

    return True, "OK", k


def verify_clique_certificate(clq_path: Path, cert: dict[str, Any]) -> tuple[bool, str, int]:
    """Zero-trust streaming exact verifier: checks every pair in cert['clique'] directly against raw .clq edges."""
    if not isinstance(cert, dict):
        return False, "certificate must be a dict", -1
    if "clique" not in cert or "size" not in cert:
        return False, "missing required keys 'clique' or 'size'", -1
    claimed = cert["size"]
    if isinstance(claimed, bool) or not isinstance(claimed, int) or claimed <= 0:
        return False, f"invalid claimed size: {claimed!r}", -1
    clique = cert["clique"]
    if not isinstance(clique, list) or len(clique) != claimed:
        return False, "invalid clique list or size mismatch", -1

    kset: set[int] = set()
    for idx, v in enumerate(clique):
        if isinstance(v, bool) or not isinstance(v, int):
            return False, f"clique[{idx}] is not strict int: {v!r}", -1
        if v in kset:
            return False, f"duplicate vertex {v} in clique", -1
        kset.add(v)

    n = 0
    found_edges: set[tuple[int, int]] = set()
    with clq_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line:
                continue
            c = line[0]
            if c == "p":
                parts = line.split()
                n = int(parts[2])
            elif c == "e":
                parts = line.split()
                u = int(parts[1]) - 1
                v = int(parts[2]) - 1
                if u in kset and v in kset and u != v:
                    found_edges.add((u, v) if u < v else (v, u))

    if n <= 0:
        return False, f"failed to parse n from {clq_path}", -1
    for v in kset:
        if v < 0 or v >= n:
            return False, f"vertex {v} out of bounds [0, {n - 1}]", -1
    needed = claimed * (claimed - 1) // 2
    if len(found_edges) != needed:
        return False, f"missing edges in clique: found {len(found_edges)} of {needed}", -1
    if cert.get("certified_opt", False):
        ub = cert.get("exact_ub", -1)
        if isinstance(ub, bool) or not isinstance(ub, int) or ub != claimed:
            return False, f"invalid exact_ub={ub} for certified_opt with size={claimed}", -1
    return True, "OK", claimed
