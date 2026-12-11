"""
experiments/exp_d_parity_and_100pct_core.py — Deep Follow-Up on Two Breakthroughs from Exp B:
  D1. EVEN-n Universal f(r)=1 Conjecture at n = 12 (ALL 4,766 non-isomorphic rooted trees!):
      Exp B revealed fail_f1_nonstar(n) = 0 for EVERY EVEN n in {2, 4, 6, 8, 10}!
      Does fail_f1_nonstar(12) == 0 across ALL 4,766 rooted trees?!
  D2. Exact Structural Anatomy of ALL Odd-n f(r)=1 Exceptions (n=5,7,9,11) and ALL f(r)=0 Exceptions (n=6..11):
      Check bipartition sizes, degree of r, diameter, whether T is a caterpillar, and whether
      an exact parity/degree formula explains 100% of them!
  D3. Combined Cut-Dist-0 + Cut-Dist-1 Rule-D1 Peeling on ALL Trees n = 11, 12, 13, 14 (5,406 trees!):
      Check if adding Cut-Dist-0 peels (like double-star D(r, s) at its center) closes the SOLE
      remaining tree at n=13 to 100.00% and audit n=14 (3,159 trees)!
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from conjecture_discovery import find_graceful_with_constraint
from core import (
    bipartition,
    build_adj,
    enumerate_free_trees_c,
    is_caterpillar,
    tree_invariants,
)
from unified_laws import rooted_ahu_hash

NUM_WORKERS = min(12, os.cpu_count() or 4)


def is_star(n: int, adj: List[List[int]]) -> bool:
    return any(len(adj[u]) == n - 1 for u in range(n))


# =========================================================================
# D1: Exhaustive Check of f(r) = 1 on ALL 4,766 Non-Isomorphic Rooted Trees at n = 12!
# =========================================================================
def _check_f1_n12(args: Tuple[int, int, List[Tuple[int, int]]]) -> Tuple[int, List[Dict]]:
    idx, n, edges = args
    adj = build_adj(n, edges)
    star = is_star(n, adj)
    seen = set()
    cnt = 0
    fails = []
    for r in range(n):
        oh = rooted_ahu_hash(adj, r)
        if oh in seen:
            continue
        seen.add(oh)
        cnt += 1
        ok = find_graceful_with_constraint(n, edges, pinned={r: 1}, max_nodes=120000) is not None
        if not ok:
            ok = find_graceful_with_constraint(n, edges, pinned={r: 1}, max_nodes=1000000) is not None
        if not ok:
            fails.append({
                "root": r,
                "deg_r": len(adj[r]),
                "is_star": star,
                "edges": edges,
                "inv": tree_invariants(n, edges),
            })
    return cnt, fails


def run_d1_even_n12_f1() -> Dict:
    t0 = time.time()
    trees = enumerate_free_trees_c(12)
    tasks = [(i, 12, e) for i, e in enumerate(trees)]
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
        outs = list(pool.map(_check_f1_n12, tasks))
    total_r = sum(c for c, _ in outs)
    all_fails = [f for _, fl in outs for f in fl]
    nonstar_fails = [f for f in all_fails if not f["is_star"]]
    dt = round(time.time() - t0, 2)
    print(
        f"  [D1 EVEN n=12 f(r)=1] rooted={total_r} | total_fails={len(all_fails)} | "
        f"nonstar_fails={len(nonstar_fails)} | {dt}s",
        flush=True,
    )
    return {
        "n": 12,
        "rooted_total": total_r,
        "total_fails": len(all_fails),
        "nonstar_fails": len(nonstar_fails),
        "nonstar_fail_examples": nonstar_fails[:5],
        "elapsed_sec": dt,
    }


# =========================================================================
# D2: Structural Anatomy of Odd-n f(r)=1 Exceptions & All f(r)=0 Exceptions (n <= 11)
# =========================================================================
def analyze_b1_exceptions() -> Dict:
    b1_path = ROOT / "results" / "exp_b_h4_closure_and_p5_core.json"
    data = json.loads(b1_path.read_text())["b1_exact_anchor_catalog"]["by_n"]

    # Re-collect ALL exact exceptions for n = 5..10 (fast) with full invariants:
    f1_odd_summary = {}
    f0_summary = {}

    for n in range(5, 11):
        trees = enumerate_free_trees_c(n)
        f1_list = []
        f0_list = []
        for edges in trees:
            adj = build_adj(n, edges)
            if is_star(n, adj):
                continue
            col = bipartition(n, adj)
            c0 = sum(1 for c in col if c == 0)
            c1 = n - c0
            seen = set()
            for r in range(n):
                oh = rooted_ahu_hash(adj, r)
                if oh in seen:
                    continue
                seen.add(oh)
                r_part = c0 if col[r] == 0 else c1
                other_part = n - r_part
                inv = tree_invariants(n, edges)
                if n % 2 == 1:
                    ok1 = find_graceful_with_constraint(n, edges, pinned={r: 1}, max_nodes=300000) is not None
                    if not ok1:
                        # Check distances from r!
                        from core import bfs_dist
                        dist, _ = bfs_dist(n, adj, r)
                        ecc = max(dist)
                        nbr_degs = sorted(len(adj[w]) for w in adj[r])
                        f1_list.append({
                            "root": r, "deg_r": len(adj[r]), "ecc_r": ecc,
                            "diam": inv["diameter"], "is_cat": inv["is_caterpillar"],
                            "r_part": r_part, "other_part": other_part,
                            "nbr_degs": nbr_degs,
                        })
                ok0 = find_graceful_with_constraint(n, edges, pinned={r: 0}, max_nodes=300000) is not None
                if not ok0:
                    from core import bfs_dist
                    dist, _ = bfs_dist(n, adj, r)
                    ecc = max(dist)
                    nbr_degs = sorted(len(adj[w]) for w in adj[r])
                    f0_list.append({
                        "root": r, "deg_r": len(adj[r]), "ecc_r": ecc,
                        "diam": inv["diameter"], "is_cat": inv["is_caterpillar"],
                        "r_part": r_part, "other_part": other_part,
                        "nbr_degs": nbr_degs,
                    })
        if n % 2 == 1:
            f1_odd_summary[str(n)] = {
                "count": len(f1_list),
                "max_ecc": max((x["ecc_r"] for x in f1_list), default=0),
                "max_diam": max((x["diam"] for x in f1_list), default=0),
                "all_ecc_le_2": all(x["ecc_r"] <= 2 for x in f1_list),
                "all_diam_le_4": all(x["diam"] <= 4 for x in f1_list),
                "items": f1_list[:15],
            }
            print(
                f"  [D2 Odd f(r)=1 Anatomy n={n}] count={len(f1_list):2d} | "
                f"max_ecc(r)={f1_odd_summary[str(n)]['max_ecc']} | "
                f"max_diam={f1_odd_summary[str(n)]['max_diam']} | "
                f"all_ecc<=2: {f1_odd_summary[str(n)]['all_ecc_le_2']}",
                flush=True,
            )
        f0_summary[str(n)] = {
            "count": len(f0_list),
            "max_ecc": max((x["ecc_r"] for x in f0_list), default=0),
            "max_diam": max((x["diam"] for x in f0_list), default=0),
            "items": f0_list,
        }
        print(
            f"  [D2 All f(r)=0 Anatomy n={n}] count={len(f0_list):2d} | "
            f"max_diam={f0_summary[str(n)]['max_diam']} | items={[(x['deg_r'], x['ecc_r'], x['diam']) for x in f0_list]}",
            flush=True,
        )
    return {"f1_odd_anatomy": f1_odd_summary, "f0_anatomy": f0_summary}


# =========================================================================
# D3: Full Conditional Rule-D1 Peeling Audit on n = 11, 12, 13, 14
#     (Adding Cut-Dist-0 peels when B admits g(b)=0, i.e., diameter(B) >= 5 or verified g(b)=0!)
# =========================================================================
def classify_full_peel(n: int, edges: Sequence[Tuple[int, int]]) -> str:
    adj = build_adj(n, edges)
    if is_caterpillar(n, adj):
        return "L0_Caterpillar"
    inv = tree_invariants(n, edges)
    if inv["diameter"] <= 5:
        return "L1_Diam_le_5"

    # L2: S1 (P_3) or S2 (depth-2 star via leaf)
    for a in range(n):
        if len(adj[a]) != 2:
            continue
        u, v = adj[a]
        for b, y in ((u, v), (v, u)):
            y_other = [w for w in adj[y] if w != a]
            if len(y_other) >= 1 and all(len(adj[w]) == 1 for w in y_other):
                return "L2_S1_or_S2"

    # General pendant alpha-subtrees A of size 3..min(7, n-3)
    best = None
    for u, v in edges:
        for b, a in ((u, v), (v, u)):
            comp = [a]
            seen = {b, a}
            q = [a]
            while q and len(comp) <= 8:
                cur = q.pop()
                for w in adj[cur]:
                    if w not in seen:
                        seen.add(w)
                        comp.append(w)
                        q.append(w)
            sz = len(comp)
            if not (3 <= sz <= min(7, n - 3)):
                continue

            idx_map = {x: i for i, x in enumerate(comp)}
            sub_e = [(idx_map[x], idx_map[w]) for x in comp for w in adj[x] if w in idx_map and idx_map[x] < idx_map[w]]
            a_loc = idx_map[a]
            sub_adj = build_adj(sz, sub_e)
            col = bipartition(sz, sub_adj)
            c0 = sum(1 for c in col if c == 0)
            c1 = sz - c0
            L_low = c0 if col[a_loc] == 0 else c1

            has_d0 = (
                L_low >= 1
                and find_graceful_with_constraint(sz, sub_e, pinned={a_loc: L_low - 1}, require_alpha=True, max_nodes=25000) is not None
            )
            has_d1 = (
                L_low >= 2
                and find_graceful_with_constraint(sz, sub_e, pinned={a_loc: L_low - 2}, require_alpha=True, max_nodes=25000) is not None
            )
            if has_d0 and has_d1:
                return "L2_S3_H4Safe"

            if has_d0 or has_d1:
                # Build B = T - A and check if B actually has g(b)=0 (for d0) or g(b)=1 (for d1)!
                b_verts = [x for x in range(n) if x not in idx_map]
                b_map = {x: i for i, x in enumerate(b_verts)}
                b_e = [(b_map[x], b_map[y]) for x, y in edges if x in b_map and y in b_map]
                b_loc = b_map[b]
                if has_d1 and find_graceful_with_constraint(len(b_verts), b_e, pinned={b_loc: 1}, max_nodes=40000) is not None:
                    best = "L3_CutDist1_g1"
                elif has_d0 and find_graceful_with_constraint(len(b_verts), b_e, pinned={b_loc: 0}, max_nodes=40000) is not None:
                    if best is None:
                        best = "L3_CutDist0_g0"

    return best if best is not None else "IRREDUCIBLE"


def run_d3_peel_up_to_n14() -> Dict:
    t0 = time.time()
    by_n = {}
    for n in (11, 12, 13, 14):
        tn = time.time()
        trees = enumerate_free_trees_c(n)
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            tags = list(pool.map(lambda e: classify_full_peel(n, e), trees))
        cnt = Counter(tags)
        irred = cnt["IRREDUCIBLE"]
        pct = round(100.0 * (len(trees) - irred) / len(trees), 4)
        by_n[str(n)] = {
            "total": len(trees),
            "covered": len(trees) - irred,
            "irreducible": irred,
            "pct": pct,
            "breakdown": dict(cnt),
            "elapsed_sec": round(time.time() - tn, 2),
        }
        print(
            f"  [D3 Full-Peel n={n:2d}] total={len(trees):4d} | covered={len(trees)-irred:4d} ({pct:7.3f}%) | "
            f"irred={irred} | {by_n[str(n)]['elapsed_sec']}s",
            flush=True,
        )
    return {"by_n": by_n, "total_sec": round(time.time() - t0, 2)}


def main():
    print("=" * 72)
    print("EXPERIMENT D: Even-n f(r)=1 Conjecture (n=12), Exception Anatomy & n<=14 Core")
    print("=" * 72, flush=True)

    res = {}
    res["d1_even_n12_f1"] = run_d1_even_n12_f1()
    res["d2_exception_anatomy"] = analyze_b1_exceptions()
    res["d3_full_peel_n11_n14"] = run_d3_peel_up_to_n14()

    out_path = ROOT / "results" / "exp_d_parity_and_100pct_core.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
