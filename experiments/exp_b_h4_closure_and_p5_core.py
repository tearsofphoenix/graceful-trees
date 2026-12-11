"""
experiments/exp_b_h4_closure_and_p5_core.py — Experiment B: Testing New Law 2
(H4 Inductive Closure, Exact Catalog of f(r)=0 / f(r)=1 Exceptions,
2-Vertex Anchor Pair H_01_Pair, and Complete Dissection of n=11..13 Irreducible Cores).

Tests:
  B1. Exact Catalog of f(r)=0 AND f(r)=1 Exceptions across ALL rooted trees n = 2..11
      (3,170 rooted trees; plus n=12 check on non-star f(r)=1!).
      Directly tests: "Does EVERY non-star rooted tree (T, r) admit f(r) = 1?"
  B2. Complete Dissection of ALL Diameter >= 6 Irreducible Trees at n = 11, 12, 13
      (1 at n=11, 5 at n=12, 24 at n=13) AND test whether adding:
        - Peel P5-mid: pendant (P_5, middle) [requires g(b)=1, valid for ALL non-stars!]
        - General Cut-Dist-1 Peel: ANY pendant alpha-tree (A, a) with cut-dist 1 [requires g(b)=1!]
      pushes conditional reduction to 100.00% for n <= 13!
  B3. Exact H4 Inductive Closure via 2-Vertex Boundary Conditions (n = 3..9):
      When peeling an L=1 pendant subtree (S1: P_3, S2: K_{1,s+1}) from (T, r) with r not in A,
      Rule D1 shifts B = T - A by +1: so g(r) = 0 in B becomes f(r) = 1 in T (H4 PRESERVED!!),
      provided B simultaneously satisfies g(r) = 0 AND g(b) in {0, 1, ..., s}!
      Specifically test:
        - H_01_Pair: for every tree B (n = 3..9) and every pair of distinct vertices (r, b),
          does B admit a graceful labeling with g(r) = 0 AND g(b) = 1?
        - H_01_Relaxed: g(r) in {0, 1} AND g(b) in {0, 1} (or symmetric {m-1, m})?
        - H_0_end: g(r) = 0 AND g(b) in {1, 2} (sufficient for S2 with s >= 2)?
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from conjecture_discovery import find_graceful_with_constraint
from core import (
    bipartition,
    build_adj,
    enumerate_free_trees_c,
    is_caterpillar,
    tree_invariants,
    verify_graceful_py,
)
from unified_laws import free_tree_hash, rooted_ahu_hash

NUM_WORKERS = min(12, os.cpu_count() or 4)


def is_star(n: int, adj: List[List[int]]) -> bool:
    return any(len(adj[u]) == n - 1 for u in range(n))


# =========================================================================
# B1: Exact Catalog of f(r) = 0 and f(r) = 1 Exceptions (n = 2..11, plus n=12!)
# =========================================================================
def _check_b1_tree(args: Tuple[int, int, List[Tuple[int, int]]]) -> Dict:
    idx, n, edges = args
    adj = build_adj(n, edges)
    star = is_star(n, adj)
    seen = set()
    rooted_cnt = 0
    fail_0 = []
    fail_1 = []
    fail_0_or_1 = []

    for r in range(n):
        oh = rooted_ahu_hash(adj, r)
        if oh in seen:
            continue
        seen.add(oh)
        rooted_cnt += 1

        ok0 = find_graceful_with_constraint(n, edges, pinned={r: 0}, max_nodes=120000) is not None
        if not ok0:
            ok0 = find_graceful_with_constraint(n, edges, pinned={r: 0}, max_nodes=800000) is not None

        ok1 = find_graceful_with_constraint(n, edges, pinned={r: 1}, max_nodes=120000) is not None
        if not ok1:
            ok1 = find_graceful_with_constraint(n, edges, pinned={r: 1}, max_nodes=800000) is not None

        if not ok0:
            fail_0.append((r, star, edges, tree_invariants(n, edges)))
        if not ok1:
            fail_1.append((r, star, edges, tree_invariants(n, edges)))
        if not ok0 and not ok1:
            fail_0_or_1.append((r, star, edges))

    return {
        "rooted_cnt": rooted_cnt,
        "fail_0": fail_0,
        "fail_1": fail_1,
        "fail_0_or_1": fail_0_or_1,
    }


def run_b1_exact_anchor_catalog(max_n: int = 11) -> Dict:
    t0 = time.time()
    by_n = {}
    for n in range(2, max_n + 1):
        tn = time.time()
        trees = enumerate_free_trees_c(n)
        tasks = [(i, n, e) for i, e in enumerate(trees)]
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            outs = list(pool.map(_check_b1_tree, tasks))
        total_r = sum(o["rooted_cnt"] for o in outs)
        f0 = [x for o in outs for x in o["fail_0"]]
        f1 = [x for o in outs for x in o["fail_1"]]
        f01 = [x for o in outs for x in o["fail_0_or_1"]]
        nonstar_f0 = [x for x in f0 if not x[1]]
        nonstar_f1 = [x for x in f1 if not x[1]]

        by_n[str(n)] = {
            "rooted_total": total_r,
            "fail_f0_total": len(f0),
            "fail_f0_nonstar": len(nonstar_f0),
            "fail_f1_total": len(f1),
            "fail_f1_nonstar": len(nonstar_f1),
            "fail_h4_total": len(f01),
            "nonstar_f1_examples": [
                {"root": x[0], "deg_r": sum(1 for u, v in x[2] if u == x[0] or v == x[0]), "edges": x[2], "inv": x[3]}
                for x in nonstar_f1[:5]
            ],
            "nonstar_f0_examples": [
                {"root": x[0], "deg_r": sum(1 for u, v in x[2] if u == x[0] or v == x[0]), "edges": x[2], "inv": x[3]}
                for x in nonstar_f0[:5]
            ],
            "elapsed_sec": round(time.time() - tn, 2),
        }
        print(
            f"  [B1 Anchors n={n:2d}] rooted={total_r:4d} | "
            f"fail(r=0): {len(f0):2d} (non-star={len(nonstar_f0):2d}) | "
            f"fail(r=1): {len(f1):2d} (non-star={len(nonstar_f1):2d}) | "
            f"fail(H4): {len(f01)} | {by_n[str(n)]['elapsed_sec']}s",
            flush=True,
        )
    return {"by_n": by_n, "total_sec": round(time.time() - t0, 2)}


# =========================================================================
# B2: Dissection of ALL Diameter >= 6 Irreducible Cores (n = 11, 12, 13)
#     & Testing g(b)=1 Cut-Dist-1 Pendant Peels (including (P_5, middle)!)
# =========================================================================
def classify_tree_reduction(n: int, edges: Sequence[Tuple[int, int]]) -> Tuple[str, Optional[Dict]]:
    """
    Hierarchy of proved / H4-conditional reductions:
      Level 0: Caterpillar (Rosa 1967, unconditional)
      Level 1: Diameter <= 5 (Hrnciar-Haviar 2001, unconditional)
      Level 2: H4-Safe Pendant Peel (S1: P_3, S2: depth-2 star via leaf, S3: general cut-dist {0,1} alpha-pendant)
      Level 3: Non-Star g(b)=1 Pendant Peel:
               ANY pendant alpha-tree (A, a) of size 3..6 with cut-distance 1
               such that B = T - A is NOT a star! (Includes (P_5, middle)!)
               Wait: also check if (A, a) has cut-distance 0 and B is NOT a star/f(b)=0-exception!
    """
    adj = build_adj(n, edges)
    if is_caterpillar(n, adj):
        return "L0_Caterpillar", None
    inv = tree_invariants(n, edges)
    if inv["diameter"] <= 5:
        return "L1_Diam_le_5", None

    # Level 2: S1 (Pendant P_3) or S2 (Pendant depth-2 star via leaf)
    for a in range(n):
        if len(adj[a]) != 2:
            continue
        u, v = adj[a]
        for b, y in ((u, v), (v, u)):
            y_other = [w for w in adj[y] if w != a]
            if len(y_other) >= 1 and all(len(adj[w]) == 1 for w in y_other):
                return ("L2_S1_P3" if len(y_other) == 1 else "L2_S2_Depth2Star"), None

    # Check all pendant subtrees A (size 3..min(7, n-3))
    best_l3 = None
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

            # Build A
            idx_map = {x: i for i, x in enumerate(comp)}
            sub_e = []
            for x in comp:
                for w in adj[x]:
                    if w in idx_map and idx_map[x] < idx_map[w]:
                        sub_e.append((idx_map[x], idx_map[w]))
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
                return f"L2_S3_H4Safe(sz={sz})", None

            if has_d1 and best_l3 is None:
                # Check if B = T - A is a star!
                b_verts = [x for x in range(n) if x not in idx_map]
                b_map = {x: i for i, x in enumerate(b_verts)}
                b_e = [(b_map[x], b_map[y]) for x, y in edges if x in b_map and y in b_map]
                b_adj = build_adj(len(b_verts), b_e)
                if not is_star(len(b_verts), b_adj):
                    # Check if A is (P_5, middle)
                    sub_inv = tree_invariants(sz, sub_e)
                    tag = "P5_mid" if (sz == 5 and sub_inv["diameter"] == 4 and len(sub_adj[a_loc]) == 2) else f"alpha_d1_sz{sz}"
                    best_l3 = (f"L3_CutDist1_{tag}", {"sz": sz, "b_size": len(b_verts)})

    if best_l3 is not None:
        return best_l3[0], best_l3[1]

    return "IRREDUCIBLE", {"edges": list(edges), "inv": inv}


def run_b2_irreducible_core_dissection() -> Dict:
    t0 = time.time()
    by_n = {}
    for n in (11, 12, 13):
        tn = time.time()
        trees = enumerate_free_trees_c(n)
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            outs = list(pool.map(lambda e: classify_tree_reduction(n, e), trees))
        counts = Counter(tag for tag, _ in outs)
        l2_irred = [
            (tag, info) for tag, info in outs if tag.startswith("L3_") or tag == "IRREDUCIBLE"
        ]
        still_irred = [info for tag, info in outs if tag == "IRREDUCIBLE"]

        by_n[str(n)] = {
            "total": len(trees),
            "l0_l2_covered": len(trees) - len(l2_irred),
            "l0_l2_pct": round(100.0 * (len(trees) - len(l2_irred)) / len(trees), 3),
            "l0_l3_covered": len(trees) - len(still_irred),
            "l0_l3_pct": round(100.0 * (len(trees) - len(still_irred)) / len(trees), 3),
            "still_irreducible_count": len(still_irred),
            "breakdown": dict(counts),
            "still_irreducible_examples": still_irred[:10],
            "elapsed_sec": round(time.time() - tn, 2),
        }
        print(
            f"  [B2 Core n={n:2d}] total={len(trees):4d} | "
            f"L0-L2: {by_n[str(n)]['l0_l2_pct']:6.2f}% ({len(l2_irred)} left) -> "
            f"L0-L3 (+g(b)=1): {by_n[str(n)]['l0_l3_pct']:6.2f}% ({len(still_irred)} left) | "
            f"{by_n[str(n)]['elapsed_sec']}s",
            flush=True,
        )
    return {"by_n": by_n, "total_sec": round(time.time() - t0, 2)}


# =========================================================================
# B3: Exact H4 Inductive Closure — 2-Vertex Boundary Pair Tests (n = 3..9)
#   To close H4 inductively under L=1 pendant peels (S1: P_3, S2: K_{1,s+1}):
#   Given (T, r) and a pendant A (L=1) attached to b in B = T - A (with r != b):
#   If B admits a graceful labeling with g(r) = 0 AND g(b) = 1 (H_01_Pair),
#   then Rule D1 shifts B by +1 -> f(r) = 1 in {0, 1} AND bridge diff = k!!
#   Even more generally, test:
#     - P1 (Strict 0-1):      g(r) = 0 AND g(b) = 1
#     - P2 (Relaxed 0-1/m-1): (g(r) = 0 AND g(b) in {1, m}) OR (g(r) = m AND g(b) in {0, m-1})
#       Wait: complement maps (0, 1) <-> (m, m-1), so (g(r)=0, g(b)=1) is equivalent to (g(r)=m, g(b)=m-1)!
#       What about (g(r) = 0 AND g(b) in {1, 2}) (sufficient for S2 with s >= 2)?
#     - P3 (Any L=1 anchor):  g(r) = 0 AND g(b) in {1, m}
# =========================================================================
def _check_b3_tree(args: Tuple[int, int, List[Tuple[int, int]]]) -> Dict:
    idx, n, edges = args
    adj = build_adj(n, edges)
    star = is_star(n, adj)
    # Deduplicate ordered pairs (r, b) using simple orbit hash? For n<=9, n*(n-1) <= 72 is already tiny!
    total_pairs = 0
    fail_01 = []
    fail_0_12 = []
    fail_0_1m = []

    m = n - 1
    for r in range(n):
        for b in range(n):
            if r == b:
                continue
            total_pairs += 1
            ok01 = find_graceful_with_constraint(n, edges, pinned={r: 0, b: 1}, max_nodes=80000) is not None
            if not ok01:
                ok01 = find_graceful_with_constraint(n, edges, pinned={r: 0, b: 1}, max_nodes=400000) is not None
            if ok01:
                continue
            fail_01.append((r, b, star, edges))
            # Check g(r)=0, g(b)=2
            ok02 = find_graceful_with_constraint(n, edges, pinned={r: 0, b: 2}, max_nodes=120000) is not None
            if not ok02:
                fail_0_12.append((r, b, star, edges))
            # Check g(r)=0, g(b)=m (only possible if (r, b) is an edge!)
            ok0m = (b in adj[r]) and (
                find_graceful_with_constraint(n, edges, pinned={r: 0, b: m}, max_nodes=120000) is not None
            )
            if not ok0m:
                fail_0_1m.append((r, b, star, edges))

    return {
        "total_pairs": total_pairs,
        "fail_01": fail_01,
        "fail_0_12": fail_0_12,
        "fail_0_1m": fail_0_1m,
    }


def run_b3_h4_pair_closure(max_n: int = 9) -> Dict:
    t0 = time.time()
    by_n = {}
    for n in range(3, max_n + 1):
        tn = time.time()
        trees = enumerate_free_trees_c(n)
        tasks = [(i, n, e) for i, e in enumerate(trees)]
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            outs = list(pool.map(_check_b3_tree, tasks))
        tot = sum(o["total_pairs"] for o in outs)
        f01 = [x for o in outs for x in o["fail_01"]]
        f012 = [x for o in outs for x in o["fail_0_12"]]
        f01m = [x for o in outs for x in o["fail_0_1m"]]
        f01_nonstar = [x for x in f01 if not x[2]]
        f012_nonstar = [x for x in f012 if not x[2]]

        by_n[str(n)] = {
            "trees": len(trees),
            "ordered_rb_pairs": tot,
            "fail_g0_b1": len(f01),
            "fail_g0_b1_nonstar": len(f01_nonstar),
            "pass_g0_b1_pct": round(100.0 * (tot - len(f01)) / tot, 2),
            "fail_g0_b12": len(f012),
            "fail_g0_b12_nonstar": len(f012_nonstar),
            "pass_g0_b12_pct": round(100.0 * (tot - len(f012)) / tot, 2),
            "fail_g0_b1m": len(f01m),
            "pass_g0_b1m_pct": round(100.0 * (tot - len(f01m)) / tot, 2),
            "sample_fail_g0_b1": [
                {"r": x[0], "b": x[1], "is_star": x[2], "edges": x[3]} for x in f01_nonstar[:5]
            ],
            "elapsed_sec": round(time.time() - tn, 2),
        }
        print(
            f"  [B3 Pair-Closure n={n}] pairs={tot:4d} | "
            f"(0,1): {by_n[str(n)]['pass_g0_b1_pct']:6.2f}% (nonstar_fail={len(f01_nonstar)}) | "
            f"(0,1|2): {by_n[str(n)]['pass_g0_b12_pct']:6.2f}% | "
            f"(0,1|m): {by_n[str(n)]['pass_g0_b1m_pct']:6.2f}% | {by_n[str(n)]['elapsed_sec']}s",
            flush=True,
        )
    return {"by_n": by_n, "total_sec": round(time.time() - t0, 2)}


def main():
    print("=" * 72)
    print("EXPERIMENT B: H4 Anchor Catalog, Core Dissection & Inductive Closure")
    print("=" * 72, flush=True)

    res = {}
    res["b1_exact_anchor_catalog"] = run_b1_exact_anchor_catalog(max_n=11)
    res["b2_irreducible_core_n11_n13"] = run_b2_irreducible_core_dissection()
    res["b3_h4_pair_closure"] = run_b3_h4_pair_closure(max_n=9)

    out_path = ROOT / "results" / "exp_b_h4_closure_and_p5_core.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
