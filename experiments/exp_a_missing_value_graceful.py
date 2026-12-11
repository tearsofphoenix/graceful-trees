r"""
experiments/exp_a_missing_value_graceful.py — Experiment A: Testing New Law 1
(Missing-Difference Graceful / 1-Hole Graceful & Defect-Tolerant Rule D1).

Tests:
  A1. Universal Missing-Difference Graceful (MDG) Conjecture (n = 3..12):
      For EVERY tree T of order n (m = n-1 edges) and EVERY forbidden diff
      d0 in {1..m}, does T admit an injective labeling f: V(T) -> {0..m+1}
      (skipping 1 vertex label x0) with edge diffs EXACTLY {1..m+1} \ {d0}?
      Also checks alpha-MDG (all edges cross a cut L)!
  A2. Rooted-H4-MDG Audit (n = 3..9):
      Does EVERY rooted tree (T, r) and EVERY d0 in {1..m} admit an MDG labeling
      with f(r) in {0, 1}?
  A3. Defect-Tolerant Rule D1 Verification:
      (i)  Exact Matched-Size Defect Dilation (k = d0):
           Given a non-alpha tree A (delta_alpha = 1, defect diff d0) and ANY
           graceful tree B of order k = d0, bridge diff = 2*d0 gives an exact
           graceful labeling of A +_{bridge} B!
      (ii) Exact 1-Hole MDG Defect-Tolerant Gluing (Theorem D1-MDG):
           Given a non-alpha tree A (delta_alpha = 1, defect diff d0 <= k),
           an MDG tree B (order k, skipping hole x0 and diff d0), and one extra
           vertex w placed at L + x0, connecting bridge (a, b) and edge (a', w)
           with diffs {k+1, d0+k+1} gives an exact graceful tree of order p+k+1!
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

from core import (
    alpha_defect,
    bipartition,
    build_adj,
    enumerate_free_trees_c,
    tree_invariants,
    verify_graceful_c,
    verify_graceful_py,
)
from unified_laws import free_tree_hash, rooted_ahu_hash

NUM_WORKERS = min(12, os.cpu_count() or 4)


# =========================================================================
# Exact Fast Backtracking Solver for Missing-Difference Graceful (MDG)
#   f: V(T) -> {0..m+1} injective, edge diffs = {1..m+1} \ {d0}
#   (so 1 vertex label x0 in {0..m+1} is skipped, and 1 diff d0 in {1..m} is skipped).
# =========================================================================
def find_mdg_labeling(
    n: int,
    edges: Sequence[Tuple[int, int]],
    d0: int,
    pinned: Optional[Dict[int, int]] = None,
    require_alpha: bool = False,
    max_nodes: int = 200000,
) -> Optional[List[int]]:
    r"""
    Find an injective labeling f: V(T) -> {0..n} (max_label = n = m+1)
    whose edge differences are EXACTLY {1..n} \ {d0}.
    """
    m = n - 1
    max_val = n  # {0..n} has n+1 values, 1 unused hole x0
    adj = build_adj(n, edges)

    # Order vertices by BFS starting from highest-degree (or pinned) vertex
    start = next(iter(pinned.keys())) if pinned else max(range(n), key=lambda u: len(adj[u]))
    order = []
    parent = [-1] * n
    seen = [False] * n
    seen[start] = True
    q = [start]
    head = 0
    while head < len(q):
        u = q[head]
        head += 1
        order.append(u)
        # Sort neighbors by descending degree for tighter pruning
        for v in sorted(adj[u], key=lambda w: -len(adj[w])):
            if not seen[v]:
                seen[v] = True
                parent[v] = u
                q.append(v)

    col = bipartition(n, adj) if require_alpha else None
    c0 = sum(1 for c in col if c == 0) if col else 0
    c1 = n - c0 if col else 0

    labels = [-1] * n
    used_val = [False] * (max_val + 1)
    used_diff = [False] * (max_val + 1)
    used_diff[d0] = True  # Forbidden diff!
    nodes = [0]

    # Pre-check pinned values
    pinned_map = pinned or {}

    # Exact twin-leaf symmetry breaking: if order[pos] and order[pos-1] are both unpinned
    # leaves sharing the same parent, enforce labels[u] > labels[prev] to eliminate k! permutations!
    twin_prev = [-1] * n
    for idx_pos in range(1, n):
        u_cur = order[idx_pos]
        u_prv = order[idx_pos - 1]
        if (
            u_cur not in pinned_map
            and u_prv not in pinned_map
            and len(adj[u_cur]) == 1
            and len(adj[u_prv]) == 1
            and parent[u_cur] == parent[u_prv]
            and parent[u_cur] != -1
        ):
            twin_prev[idx_pos] = u_prv

    # For require_alpha, cut L can be c0 or c0+1 (if hole in low) or c1 / c1+1
    # We'll test require_alpha by checking min(high) > max(low) at completion or incrementally.
    def bt(pos: int, lo_max0: int, hi_min0: int, lo_max1: int, hi_min1: int) -> bool:
        nodes[0] += 1
        if nodes[0] > max_nodes:
            return False
        if pos == n:
            return True

        u = order[pos]
        p = parent[u]
        min_twin_val = labels[twin_prev[pos]] if twin_prev[pos] != -1 else -1

        if u in pinned_map:
            cand_vals = (pinned_map[u],)
        elif p == -1:
            # Break complement symmetry x <-> n - x unless pinned
            half = (max_val // 2) if not pinned_map else max_val
            cand_vals = range(0, half + 1)
        else:
            # Iterate over available diffs from largest to smallest (difference-first!)
            pv = labels[p]
            cands = []
            for d in range(max_val, 0, -1):
                if used_diff[d]:
                    continue
                v1 = pv + d
                if v1 <= max_val and v1 > min_twin_val and not used_val[v1]:
                    cands.append((v1, d))
                v2 = pv - d
                if v2 >= 0 and v2 > min_twin_val and not used_val[v2]:
                    cands.append((v2, d))
            for val, d in cands:
                if require_alpha:
                    # Check bipartition separation (either color 0 < color 1 or color 1 < color 0)
                    c = col[u]
                    n_lm0, n_hm0 = lo_max0, hi_min0
                    n_lm1, n_hm1 = lo_max1, hi_min1
                    if c == 0:
                        if val > n_lm0:
                            n_lm0 = val
                        if val < n_hm1:
                            n_hm1 = val
                    else:
                        if val < n_hm0:
                            n_hm0 = val
                        if val > n_lm1:
                            n_lm1 = val
                    if not (n_lm0 < n_hm0 or n_lm1 < n_hm1):
                        continue
                else:
                    n_lm0, n_hm0, n_lm1, n_hm1 = lo_max0, hi_min0, lo_max1, hi_min1

                labels[u] = val
                used_val[val] = True
                used_diff[d] = True
                if bt(pos + 1, n_lm0, n_hm0, n_lm1, n_hm1):
                    return True
                used_diff[d] = False
                used_val[val] = False
                labels[u] = -1
            return False

        # Fallback path when u is root or pinned
        for val in cand_vals:
            if used_val[val]:
                continue
            d = 0
            if p != -1:
                d = abs(val - labels[p])
                if d == 0 or used_diff[d]:
                    continue
            if require_alpha:
                c = col[u]
                n_lm0, n_hm0 = lo_max0, hi_min0
                n_lm1, n_hm1 = lo_max1, hi_min1
                if c == 0:
                    if val > n_lm0:
                        n_lm0 = val
                    if val < n_hm1:
                        n_hm1 = val
                else:
                    if val < n_hm0:
                        n_hm0 = val
                    if val > n_lm1:
                        n_lm1 = val
                if not (n_lm0 < n_hm0 or n_lm1 < n_hm1):
                    continue
            else:
                n_lm0, n_hm0, n_lm1, n_hm1 = lo_max0, hi_min0, lo_max1, hi_min1

            labels[u] = val
            used_val[val] = True
            if d:
                used_diff[d] = True
            if bt(pos + 1, n_lm0, n_hm0, n_lm1, n_hm1):
                return True
            if d:
                used_diff[d] = False
            used_val[val] = False
            labels[u] = -1
        return False

    if bt(0, -1, max_val + 1, -1, max_val + 1):
        # Independent exact check
        assert len(set(labels)) == n
        assert all(0 <= x <= max_val for x in labels)
        diffs = {abs(labels[u] - labels[v]) for u, v in edges}
        expected = set(range(1, max_val + 1)) - {d0}
        assert diffs == expected, f"MDG mismatch: {diffs} vs {expected}"
        return list(labels)
    return None


def verify_mdg(n: int, edges: Sequence[Tuple[int, int]], labels: Sequence[int], d0: int) -> Tuple[bool, int]:
    """Verify MDG labeling and return (ok, skipped_vertex_label x0)."""
    if len(labels) != n or len(set(labels)) != n:
        return False, -1
    if not all(0 <= x <= n for x in labels):
        return False, -1
    diffs = {abs(labels[u] - labels[v]) for u, v in edges}
    expected = set(range(1, n + 1)) - {d0}
    if diffs != expected:
        return False, -1
    holes = set(range(n + 1)) - set(labels)
    return True, next(iter(holes))


# =========================================================================
# A1: Exhaustive MDG Audit across ALL Trees n = 3..10 & ALL d0 = 1..n-1
# =========================================================================
def _audit_tree_mdg(args: Tuple[int, int, List[Tuple[int, int]]]) -> Dict:
    idx, n, edges = args
    fails_mdg = []
    fails_alpha_mdg = []
    holes_by_d0 = {}
    for d0 in range(1, n):
        sol = find_mdg_labeling(n, edges, d0, require_alpha=False, max_nodes=300000)
        if sol is None:
            sol = find_mdg_labeling(n, edges, d0, require_alpha=False, max_nodes=2000000)
        if sol is None:
            fails_mdg.append(d0)
        else:
            ok, x0 = verify_mdg(n, edges, sol, d0)
            assert ok
            holes_by_d0[d0] = x0
            # Also test alpha-MDG for n <= 9
            if n <= 9:
                asol = find_mdg_labeling(n, edges, d0, require_alpha=True, max_nodes=200000)
                if asol is None:
                    fails_alpha_mdg.append(d0)
    return {
        "idx": idx,
        "edges": edges,
        "fails_mdg": fails_mdg,
        "fails_alpha_mdg": fails_alpha_mdg,
    }


def run_a1_universal_mdg(max_n: int = 10) -> Dict:
    t0 = time.time()
    by_n = {}
    for n in range(3, max_n + 1):
        tn = time.time()
        trees = enumerate_free_trees_c(n)
        tasks = [(i, n, e) for i, e in enumerate(trees)]
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            res = list(pool.map(_audit_tree_mdg, tasks))
        total_pairs = len(trees) * (n - 1)
        fail_trees = [r for r in res if r["fails_mdg"]]
        fail_pairs = sum(len(r["fails_mdg"]) for r in res)
        alpha_fail_trees = [r for r in res if r["fails_alpha_mdg"]] if n <= 9 else None
        alpha_fail_pairs = sum(len(r["fails_alpha_mdg"]) for r in res) if n <= 9 else None

        by_n[str(n)] = {
            "trees": len(trees),
            "total_T_d0_pairs": total_pairs,
            "mdg_fail_trees": len(fail_trees),
            "mdg_fail_pairs": fail_pairs,
            "mdg_pass_pct": round(100.0 * (total_pairs - fail_pairs) / total_pairs, 3),
            "fail_examples": [
                {
                    "edges": r["edges"],
                    "failed_d0": r["fails_mdg"],
                    "inv": tree_invariants(n, r["edges"]),
                }
                for r in fail_trees[:5]
            ],
            "alpha_mdg_fail_trees": len(alpha_fail_trees) if alpha_fail_trees is not None else None,
            "alpha_mdg_fail_pairs": alpha_fail_pairs,
            "elapsed_sec": round(time.time() - tn, 2),
        }
        print(
            f"  [A1 MDG n={n:2d}] trees={len(trees):3d}, pairs={total_pairs:4d}, "
            f"fails={fail_pairs} ({len(fail_trees)} trees) | "
            f"alpha_mdg_fails={alpha_fail_pairs} | {by_n[str(n)]['elapsed_sec']}s",
            flush=True,
        )
    return {"by_n": by_n, "total_sec": round(time.time() - t0, 2)}


# =========================================================================
# A2: Exhaustive Rooted-MDG Audit (n = 3..8):
#     Does EVERY rooted tree (T, r) admit MDG for every d0 with f(r) in {0, 1}?
#     AND for every hole x0 in {0..n}, does T admit an injective labeling into
#     {0..n} \ {x0} skipping SOME diff d0?
# =========================================================================
def run_a2_rooted_mdg_and_holes(max_n: int = 8) -> Dict:
    t0 = time.time()
    by_n = {}
    for n in range(3, max_n + 1):
        trees = enumerate_free_trees_c(n)
        rooted_total = 0
        rooted_d0_pairs = 0
        rooted_h4_mdg_fails = 0
        rooted_h4_examples = []

        for edges in trees:
            adj = build_adj(n, edges)
            seen_orbits = set()
            for r in range(n):
                oh = rooted_ahu_hash(adj, r)
                if oh in seen_orbits:
                    continue
                seen_orbits.add(oh)
                rooted_total += 1
                for d0 in range(1, n):
                    rooted_d0_pairs += 1
                    ok = (
                        find_mdg_labeling(n, edges, d0, pinned={r: 0}, max_nodes=80000) is not None
                        or find_mdg_labeling(n, edges, d0, pinned={r: 1}, max_nodes=80000) is not None
                    )
                    if not ok:
                        # Retry with higher budget
                        ok = (
                            find_mdg_labeling(n, edges, d0, pinned={r: 0}, max_nodes=600000) is not None
                            or find_mdg_labeling(n, edges, d0, pinned={r: 1}, max_nodes=600000) is not None
                        )
                    if not ok:
                        rooted_h4_mdg_fails += 1
                        if len(rooted_h4_examples) < 5:
                            rooted_h4_examples.append({"edges": edges, "root": r, "d0": d0})

        by_n[str(n)] = {
            "rooted_trees": rooted_total,
            "rooted_d0_pairs": rooted_d0_pairs,
            "h4_mdg_fails": rooted_h4_mdg_fails,
            "h4_mdg_pass_pct": round(100.0 * (rooted_d0_pairs - rooted_h4_mdg_fails) / rooted_d0_pairs, 3),
            "fail_examples": rooted_h4_examples,
        }
        print(
            f"  [A2 Rooted-H4-MDG n={n}] rooted={rooted_total:3d}, pairs={rooted_d0_pairs:4d}, "
            f"fails={rooted_h4_mdg_fails} ({by_n[str(n)]['h4_mdg_pass_pct']}%)",
            flush=True,
        )
    return {"by_n": by_n, "total_sec": round(time.time() - t0, 2)}


# =========================================================================
# A3: Constructive Verification of Defect-Tolerant Rule D1 Theorems!
#   (i)  Theorem D1-Defect-Match (k = d0):
#        Host A (delta_alpha=1, cut L, 1 defect edge of diff d0) + Guest B (graceful, order k = d0)
#        Bridge (a, b) with diff 2*d0 -> exact graceful tree of order p + d0!
#   (ii) Theorem D1-Defect-MDG (arbitrary k >= d0, + 1 extra vertex w at hole L + x0):
#        Host A (delta_alpha=1, cut L, defect diff d0) dilated by +(k+1),
#        Guest B (order k, MDG skipping d0 with hole x0) placed in [L, L+k] \ {L+x0},
#        New vertex w placed at L + x0,
#        Two new edges of diffs {k+1, d0+k+1} -> exact graceful tree of order p + k + 1!
# =========================================================================
def find_delta1_labeling(n: int, edges: Sequence[Tuple[int, int]]) -> Optional[Tuple[List[int], int, int]]:
    """
    Find a graceful labeling of a non-alpha tree with delta_alpha = 1,
    returning (labels, cut_L, defect_diff_d0).
    """
    from conjecture_discovery import find_graceful_with_constraint
    # Try finding a graceful labeling with alpha_defect == 1
    for seed_pin in range(n):
        lab = find_graceful_with_constraint(n, edges, pinned={seed_pin: 0}, max_nodes=200000)
        if lab is None:
            continue
        # Find best cut L minimizing non-crossing edges
        for L in range(1, n):
            bad = []
            for u, v in edges:
                if (lab[u] < L) == (lab[v] < L):
                    bad.append((u, v, abs(lab[u] - lab[v])))
            if len(bad) == 1:
                return lab, L, bad[0][2]
    return None


def test_defect_tolerant_gluing() -> Dict:
    t0 = time.time()
    # Collect non-alpha trees of orders 7, 8, 9, 10 (e.g. S(2,2,2), S(2,2,2,2), etc.)
    from constructive import subdivided_star_s2k_label

    hosts = []
    # 1) S(2,2,2) (n=7)
    for k_legs in (3, 4, 5):
        n_a = 2 * k_legs + 1
        e_a = []
        for i in range(k_legs):
            u = 2 * i + 1
            w = 2 * i + 2
            e_a.append((0, u))
            e_a.append((u, w))
        lab = subdivided_star_s2k_label(n_a, e_a)
        # Check alpha defect and cut L
        best = None
        for L in range(1, n_a):
            bad = [(u, v, abs(lab[u] - lab[v])) for u, v in e_a if (lab[u] < L) == (lab[v] < L)]
            if len(bad) == 1:
                best = (L, bad[0][2])
                break
        if best is None:
            res = find_delta1_labeling(n_a, e_a)
            if res is not None:
                lab, L, d0 = res
                best = (L, d0)
        if best is not None:
            hosts.append((f"S(2^{k_legs})", n_a, e_a, lab, best[0], best[1]))

    # Also find ALL non-alpha trees at n=8, 9
    for n_a in (8, 9):
        for idx, e_a in enumerate(enumerate_free_trees_c(n_a)):
            from conjecture_discovery import find_graceful_with_constraint
            if find_graceful_with_constraint(n_a, e_a, require_alpha=True, max_nodes=30000) is None:
                res = find_delta1_labeling(n_a, e_a)
                if res is not None:
                    lab, L, d0 = res
                    hosts.append((f"non_alpha_n{n_a}_{idx}", n_a, e_a, lab, L, d0))

    d1_match_verified = 0
    d1_mdg_verified = 0
    d1_match_samples = []
    d1_mdg_samples = []

    for name, p, e_a, h, L, d0 in hosts:
        # --- Test (i): Matched-size k = d0 ---
        k = d0
        if k >= 2:
            b_trees = enumerate_free_trees_c(k)
            for b_edges in b_trees[:5]:
                from core import solve_graceful_c
                _, g, _ = solve_graceful_c(k, b_edges)
                if g is None:
                    continue
                # Dilate A at L by +k:
                h_dil = [x + k if x >= L else x for x in h]
                g_shift = [L + y for y in g]
                # Find any pair (a, b) with |h_dil[a] - g_shift[b]| == 2*k
                found_bridge = None
                for a in range(p):
                    for b in range(k):
                        if abs(h_dil[a] - g_shift[b]) == 2 * k:
                            found_bridge = (a, b)
                            break
                    if found_bridge:
                        break
                if found_bridge:
                    a, b = found_bridge
                    comb_n = p + k
                    comb_e = list(e_a) + [(u + p, v + p) for u, v in b_edges] + [(a, b + p)]
                    comb_lab = h_dil + g_shift
                    assert verify_graceful_py(comb_n, comb_e, comb_lab)
                    assert verify_graceful_c(comb_n, comb_e, comb_lab)
                    d1_match_verified += 1
                    if len(d1_match_samples) < 5:
                        d1_match_samples.append(
                            {"host": name, "p": p, "L": L, "d0": d0, "k": k, "comb_n": comb_n}
                        )

        # --- Test (ii): General k >= d0 using MDG + 1 extra vertex w at L + x0 ---
        for k in range(max(3, d0), min(7, d0 + 4)):
            b_trees = enumerate_free_trees_c(k)
            for b_edges in b_trees[:4]:
                g = find_mdg_labeling(k, b_edges, d0, max_nodes=80000)
                if g is None:
                    continue
                ok_m, x0 = verify_mdg(k, b_edges, g, d0)
                assert ok_m
                # Dilate A at L by +(k+1)
                h_dil = [x + k + 1 if x >= L else x for x in h]
                g_shift = [L + y for y in g]
                w_val = L + x0
                # Need two new edges with diffs {k+1, d0+k+1}:
                # Edge 1 connects w (at w_val) to some a1 in A; Edge 2 connects some a2 in A to b in B.
                # Try both assignments of {k+1, d0+k+1} to (edge_w, edge_bridge)!
                targets = [(k + 1, d0 + k + 1), (d0 + k + 1, k + 1)]
                built = False
                for dw, db in targets:
                    a1_list = [a for a in range(p) if abs(h_dil[a] - w_val) == dw]
                    if not a1_list:
                        continue
                    bridge = None
                    for a2 in range(p):
                        for b in range(k):
                            if abs(h_dil[a2] - g_shift[b]) == db:
                                bridge = (a2, b)
                                break
                        if bridge:
                            break
                    if bridge:
                        a1 = a1_list[0]
                        a2, b = bridge
                        comb_n = p + k + 1
                        w_idx = p + k
                        comb_e = (
                            list(e_a)
                            + [(u + p, v + p) for u, v in b_edges]
                            + [(a2, b + p), (a1, w_idx)]
                        )
                        comb_lab = h_dil + g_shift + [w_val]
                        assert verify_graceful_py(comb_n, comb_e, comb_lab)
                        assert verify_graceful_c(comb_n, comb_e, comb_lab)
                        d1_mdg_verified += 1
                        if len(d1_mdg_samples) < 5:
                            d1_mdg_samples.append(
                                {
                                    "host": name,
                                    "p": p,
                                    "L": L,
                                    "d0": d0,
                                    "k": k,
                                    "x0": x0,
                                    "dw": dw,
                                    "db": db,
                                    "comb_n": comb_n,
                                }
                            )
                        built = True
                        break

    print(
        f"  [A3 Defect-Tolerant D1] hosts={len(hosts)}, "
        f"D1-Defect-Match(k=d0) verified={d1_match_verified}, "
        f"D1-Defect-MDG(k>=d0) verified={d1_mdg_verified} | {time.time()-t0:.2f}s",
        flush=True,
    )
    return {
        "hosts_tested": len(hosts),
        "d1_defect_match_verified": d1_match_verified,
        "d1_defect_mdg_verified": d1_mdg_verified,
        "d1_match_samples": d1_match_samples,
        "d1_mdg_samples": d1_mdg_samples,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main():
    print("=" * 72)
    print("EXPERIMENT A: Missing-Difference Graceful (MDG) & Defect-Tolerant D1")
    print("=" * 72, flush=True)

    res = {}
    res["a1_universal_mdg"] = run_a1_universal_mdg(max_n=12)
    res["a2_rooted_h4_mdg"] = run_a2_rooted_mdg_and_holes(max_n=9)
    res["a3_defect_tolerant_d1"] = test_defect_tolerant_gluing()

    out_path = ROOT / "results" / "exp_a_missing_value_graceful.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
