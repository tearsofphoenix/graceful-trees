"""
experiments/deep_unified_discovery.py — Deep Probe of Three Candidate Unified Proof Laws:
  A. Pure Bottom-Up Inductive Grammar D1 (alpha-Cut Bridge Dilation from K_1) with
     orbit-complete zero-label tracking: does D1 generate 100% of trees up to n=11,12?
  B. Matroid-Intersection Reconfiguration Graph G_n:
     - Exact full connectivity check at n=9
     - Single-seed Rosa P_n SER reachability at n=13 (1,301 trees)
     - Monotone potential test: does every graceful tree != P_n admit a leaf-reducing SER move?
  C. Exact alpha-Defect Frontier:
     - Targeted multi-obstruction test (2x S(2,2,2) joined by edge/path, S(2^k), etc.)
     - Full structural audit of all non-alpha trees for n = 7..13
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from conjecture_discovery import find_graceful_with_constraint
from core import (
    alpha_defect,
    bipartition,
    build_adj,
    enumerate_free_trees_c,
    gen_spider,
    is_alpha_c,
    is_caterpillar,
    is_lobster,
    tree_invariants,
    verify_graceful_c,
    verify_graceful_py,
)
from unified_laws import (
    alpha_cut_info,
    analyze_ser_from_rosa_path,
    apply_rule_d1_bridge,
    apply_rule_v1_adhesion,
    canonical_labeled_key,
    check_ser_graph_full_connectivity,
    enumerate_ser_neighbors,
    free_tree_hash,
    rooted_ahu_hash,
    rosa_path_labeled_edges,
)


# =========================================================================
# Experiment A: Orbit-Complete Bottom-Up D1 (+ V1) Induction from K_1
# =========================================================================
def vertex_orbits(n: int, edges: Sequence[Tuple[int, int]]) -> List[Tuple]:
    adj = build_adj(n, edges)
    return [rooted_ahu_hash(adj, u) for u in range(n)]


def run_orbit_complete_d1_induction(max_n: int = 11) -> Dict:
    """
    Pure bottom-up induction from K_1 using ONLY Rule D1 (alpha-Cut Bridge Dilation).
    To prevent false misses from pruning, for each canonical tree T of size n we keep:
      - Up to 1 alpha-labeling per distinct (cut_L, low_boundary_orbit, high_boundary_orbit)
      - Up to 1 graceful labeling per distinct zero-vertex orbit (orbit of g^{-1}(0) or g^{-1}(n-1))
      - Plus up to 4 diverse general labelings (cap total reps per tree at 24).
    """
    t0 = time.time()
    # Entry: (edges, labels, is_alpha, L, is_high, method)
    bank: Dict[int, Dict[Tuple, List[Tuple]]] = {
        1: {(): [([], [0], True, 1, [0], "K1")]}
    }
    seen_sigs: Dict[int, Dict[Tuple, Set[Tuple]]] = {1: {(): {("K1",)}}}

    by_n = {}
    first_missing = []

    for n in range(2, max_n + 1):
        t_n = time.time()
        all_trees = enumerate_free_trees_c(n)
        all_hashes = {free_tree_hash(n, e): e for e in all_trees}
        bank[n] = defaultdict(list)
        seen_sigs[n] = defaultdict(set)

        def _try_add(edges, labels, method):
            h = free_tree_hash(n, edges)
            if len(bank[n][h]) >= 28:
                return
            info = alpha_cut_info(n, edges, labels)
            orbs = vertex_orbits(n, edges)
            z0 = orbs[labels.index(0)]
            zm = orbs[labels.index(n - 1)]
            zpair = (z0, zm) if z0 <= zm else (zm, z0)
            if info is not None:
                L, is_high = info
                sig = ("A", L, zpair, orbs[labels.index(L - 1)], orbs[labels.index(L)])
                if sig not in seen_sigs[n][h]:
                    seen_sigs[n][h].add(sig)
                    bank[n][h].append((edges, labels, True, L, is_high, method))
            else:
                sig = ("G", zpair)
                if sig not in seen_sigs[n][h]:
                    seen_sigs[n][h].add(sig)
                    bank[n][h].append((edges, labels, False, -1, [], method))

        # Apply ONLY Rule D1: p + k = n
        for p in range(1, n):
            k = n - p
            for ah, a_list in bank[p].items():
                for a_edges, h_lab, a_is_alp, L, a_high, _ in a_list:
                    if not a_is_alp:
                        continue
                    for bh, b_list in bank[k].items():
                        for b_edges, g_lab, _, _, _, _ in b_list:
                            # Precompute inverse map of g_lab
                            g_inv = [0] * k
                            for v_idx, val in enumerate(g_lab):
                                g_inv[val] = v_idx
                            for a_v in range(p):
                                req = (h_lab[a_v] + k - L) if a_high[a_v] == 0 else (h_lab[a_v] - L)
                                if 0 <= req <= k - 1:
                                    b_v = g_inv[req]
                                    res = apply_rule_d1_bridge(p, a_edges, h_lab, L, a_high, k, b_edges, g_lab, a_v, b_v, False)
                                    if res is not None:
                                        _try_add(res[0], res[1], f"D1({p}+{k})")
                                    b_v2 = g_inv[k - 1 - req]
                                    res2 = apply_rule_d1_bridge(p, a_edges, h_lab, L, a_high, k, b_edges, g_lab, a_v, b_v2, True)
                                    if res2 is not None:
                                        _try_add(res2[0], res2[1], f"D1c({p}+{k})")

        # Verify every tree in bank[n]
        for h, lst in bank[n].items():
            assert verify_graceful_py(n, lst[0][0], lst[0][1])

        cov = len(bank[n])
        alp = sum(1 for h, lst in bank[n].items() if any(x[2] for x in lst))
        miss = [all_hashes[h] for h in all_hashes if h not in bank[n]]
        if miss and not first_missing:
            first_missing = [{"n": n, "edges": e, "invariants": tree_invariants(n, e)} for e in miss[:5]]

        by_n[str(n)] = {
            "total": len(all_hashes),
            "d1_covered": cov,
            "d1_pct": round(100.0 * cov / len(all_hashes), 2),
            "alpha_constructed": alp,
            "missing": len(miss),
            "time_sec": round(time.time() - t_n, 2),
        }
        print(
            f"  [Orbit-Complete D1 n={n:2d}] {cov:4d}/{len(all_hashes):4d} ({by_n[str(n)]['d1_pct']:6.2f}%) | "
            f"alpha={alp:4d} | miss={len(miss)} | {by_n[str(n)]['time_sec']}s",
            flush=True,
        )

    return {
        "by_n": by_n,
        "first_missing": first_missing,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# =========================================================================
# Experiment B: Targeted Multi-S(2,2,2) Obstructions for alpha-Defect >= 2?
# =========================================================================
def make_two_s222(bridge_len: int) -> Tuple[int, List[Tuple[int, int]]]:
    """Two copies of S(2,2,2) (7 vertices each) joined at their centers by a path of length `bridge_len`."""
    # Copy 1: center 0, legs (1,2), (3,4), (5,6)
    edges = [(0, 1), (1, 2), (0, 3), (3, 4), (0, 5), (5, 6)]
    # Copy 2: center 7, legs (8,9), (10,11), (12,13)
    edges += [(7, 8), (8, 9), (7, 10), (10, 11), (7, 12), (12, 13)]
    if bridge_len == 1:
        edges.append((0, 7))
        return 14, edges
    prev = 0
    nxt = 14
    for _ in range(bridge_len - 1):
        edges.append((prev, nxt))
        prev = nxt
        nxt += 1
    edges.append((prev, 7))
    return nxt, edges


def make_two_s222_leaf_joined() -> Tuple[int, List[Tuple[int, int]]]:
    """Two copies of S(2,2,2) joined by an edge between two leaves (vertex 2 and vertex 9)."""
    edges = [(0, 1), (1, 2), (0, 3), (3, 4), (0, 5), (5, 6)]
    edges += [(7, 8), (8, 9), (7, 10), (10, 11), (7, 12), (12, 13)]
    edges.append((2, 9))
    return 14, edges


def make_s222_subdivided_k13_twice() -> Tuple[int, List[Tuple[int, int]]]:
    """Subdivided K_{1,3} at each leaf: center 0 with 3 legs of length 2, each tip branching into 2 legs of len 2? No, smaller:
    3 copies of S(2,2,2)-style branches -> n=13..16."""
    # Tree on 16 vertices: central vertex 0 attached to 3 copies of S(2,2) at their centers? That's 1 + 3*5 = 16!
    edges = []
    nxt = 1
    for _ in range(3):
        c = nxt
        nxt += 1
        edges.append((0, c))
        for _ in range(2):
            a = nxt
            b = nxt + 1
            nxt += 2
            edges.append((c, a))
            edges.append((a, b))
    return nxt, edges


def probe_alpha_defect_obstructions() -> Dict:
    candidates = [
        ("S(2,2,2)_n7", *gen_spider([2, 2, 2])),
        ("S(2,2,2,2)_n9", *gen_spider([2, 2, 2, 2])),
        ("S(2,2,2,2,2)_n11", *gen_spider([2, 2, 2, 2, 2])),
        ("S(2,2,2,2,2,2)_n13", *gen_spider([2, 2, 2, 2, 2, 2])),
        ("S(3,3,3,3)_n13", *gen_spider([3, 3, 3, 3])),
        ("2xS(2,2,2)_center_edge_n14", *make_two_s222(1)),
        ("2xS(2,2,2)_leaf_edge_n14", *make_two_s222_leaf_joined()),
        ("2xS(2,2,2)_center_path2_n15", *make_two_s222(2)),
        ("S(2^7)_n15", *gen_spider([2, 2, 2, 2, 2, 2, 2])),
        ("Tree_3xS(2,2)_n16", *make_s222_subdivided_k13_twice()),
    ]
    out = {}
    for name, n, edges in candidates:
        t0 = time.time()
        # Check delta_alpha == 0
        lab0 = find_graceful_with_constraint(n, edges, require_alpha=True, max_nodes=400000)
        if lab0 is not None:
            status = "alpha (defect=0)"
            min_def = 0
        else:
            # Check delta_alpha <= 1
            lab1 = find_graceful_with_constraint(n, edges, max_defect=1, max_nodes=400000)
            if lab1 is not None:
                d_exact = alpha_defect(n, edges, lab1)
                status = f"defect={d_exact}"
                min_def = d_exact
            else:
                lab2 = find_graceful_with_constraint(n, edges, max_defect=2, max_nodes=400000)
                if lab2 is not None:
                    d_exact = alpha_defect(n, edges, lab2)
                    status = f"defect={d_exact} (NO defect<=1 within 400k nodes!)"
                    min_def = d_exact
                else:
                    status = "timeout(>400k)"
                    min_def = -1
        dt = round(time.time() - t0, 3)
        out[name] = {"n": n, "min_alpha_defect": min_def, "status": status, "time_sec": dt}
        print(f"  [alpha-Defect Probe] {name:30s} (n={n:2d}): {status} ({dt}s)", flush=True)
    return out


# =========================================================================
# Experiment C: Monotone Potential Test on G_n (Can every T != P_n reduce leaves or increase diam?)
# =========================================================================
def test_monotone_ser_potential(n: int) -> Dict:
    """
    On ALL labeled graceful trees in G_n (for n <= 8), check what fraction of non-P_n
    labeled graceful trees admit a 1-edge SER move that:
      1. Strictly decreases leaves(T), OR
      2. Strictly increases diameter(T), OR
      3. Strictly decreases non_cat_verts(T) (distance to caterpillar)!
    """
    m = n - 1
    p_edges = rosa_path_labeled_edges(n)
    p_key = canonical_labeled_key(n, p_edges)
    seen = {p_key: p_edges}
    q = deque([p_edges])
    while q:
        ce = q.popleft()
        for ne, _, _ in enumerate_ser_neighbors(n, ce):
            k = canonical_labeled_key(n, ne)
            if k not in seen:
                seen[k] = ne
                q.append(ne)

    total_non_path = 0
    can_dec_leaves = 0
    can_inc_diam = 0
    can_dec_leaves_or_inc_diam = 0
    total_non_cat = 0
    can_dec_noncat = 0
    can_become_cat_1step = 0
    stuck_examples = []

    for k, edges in seen.items():
        inv = tree_invariants(n, edges)
        if inv["leaves"] == 2:
            continue
        total_non_path += 1
        nbrs = enumerate_ser_neighbors(n, edges)
        nbr_invs = [tree_invariants(n, ne) for ne, _, _ in nbrs]

        dec_L = any(ni["leaves"] < inv["leaves"] for ni in nbr_invs)
        inc_D = any(ni["diameter"] > inv["diameter"] for ni in nbr_invs)
        if dec_L:
            can_dec_leaves += 1
        if inc_D:
            can_inc_diam += 1
        if dec_L or inc_D:
            can_dec_leaves_or_inc_diam += 1
        else:
            if len(stuck_examples) < 3:
                stuck_examples.append({"edges": edges, "leaves": inv["leaves"], "diam": inv["diameter"]})

        if inv["is_caterpillar"] == 0:
            total_non_cat += 1
            if any(ni["non_cat_verts"] < inv["non_cat_verts"] for ni in nbr_invs):
                can_dec_noncat += 1
            if any(ni["is_caterpillar"] == 1 for ni in nbr_invs):
                can_become_cat_1step += 1

    return {
        "n": n,
        "total_labeled_non_path": total_non_path,
        "can_dec_leaves_pct": round(100.0 * can_dec_leaves / max(1, total_non_path), 2),
        "can_inc_diam_pct": round(100.0 * can_inc_diam / max(1, total_non_path), 2),
        "can_dec_L_or_inc_D_pct": round(100.0 * can_dec_leaves_or_inc_diam / max(1, total_non_path), 2),
        "stuck_count": total_non_path - can_dec_leaves_or_inc_diam,
        "total_labeled_non_cat": total_non_cat,
        "can_dec_noncat_pct": round(100.0 * can_dec_noncat / max(1, total_non_cat), 2),
        "can_become_cat_1step_pct": round(100.0 * can_become_cat_1step / max(1, total_non_cat), 2),
        "stuck_examples": stuck_examples,
    }


if __name__ == "__main__":
    res = {}

    print("=== [A] Orbit-Complete Bottom-Up Induction from K_1 (PURE Rule D1: alpha-Cut Bridge Dilation!) ===", flush=True)
    res["orbit_complete_d1"] = run_orbit_complete_d1_induction(max_n=10)
    print("  First missing trees (if any):", res["orbit_complete_d1"]["first_missing"][:3], flush=True)

    print("\n=== [B] Targeted Multi-Obstruction alpha-Defect Probe (Does delta_alpha >= 2 exist?) ===", flush=True)
    res["alpha_defect_obstructions"] = probe_alpha_defect_obstructions()

    print("\n=== [C] Monotone SER Potential Check on ALL Labeled Graceful Trees G_n (n = 5..8) ===", flush=True)
    mon = {}
    for n in range(5, 9):
        m_r = test_monotone_ser_potential(n)
        mon[str(n)] = m_r
        print(
            f"  n={n}: non-path={m_r['total_labeled_non_path']:3d} | dec_leaves={m_r['can_dec_leaves_pct']:6.2f}% | "
            f"inc_diam={m_r['can_inc_diam_pct']:6.2f}% | dec_L_or_inc_D={m_r['can_dec_L_or_inc_D_pct']:6.2f}% "
            f"(stuck={m_r['stuck_count']}) | non-cat->dec_noncat={m_r['can_dec_noncat_pct']:6.2f}%",
            flush=True,
        )
    res["monotone_ser_potential"] = mon

    print("\n=== [D] Single-Seed Rosa P_n SER Reachability at n = 13 (1,301 trees!) ===", flush=True)
    r13 = analyze_ser_from_rosa_path(13, max_reps_per_unlabeled=4, max_states=150000, exact_full_component=False)
    res["ser_from_Pn_n13"] = r13
    print(
        f"  n=13: reached={r13['reached_from_single_Pn']}/{r13['total_unlabeled_trees']} "
        f"({r13['coverage_pct']}%) | max_dist={r13['max_ser_dist_from_Pn']} | "
        f"dist<=L-2: {r13['dist_le_leaves_minus_2_pct']}% | {r13['elapsed_sec']}s",
        flush=True,
    )

    print("\n=== [E] Full Connectivity Check of G_9 (ALL Labeled Graceful Trees on n=9!) ===", flush=True)
    t9 = time.time()
    r9 = check_ser_graph_full_connectivity(9)
    r9["elapsed_sec"] = round(time.time() - t9, 2)
    res["ser_full_connectivity_n9"] = r9
    print(
        f"  n=9: total_labeled(mod comp)={r9['total_labeled_graceful_trees_mod_comp']} | "
        f"Pn_comp={r9['rosa_Pn_component_size']} | connected={r9['is_G_n_connected']} "
        f"(comps={r9['num_components']}) | {r9['elapsed_sec']}s",
        flush=True,
    )

    out_path = ROOT / "results" / "deep_unified_discovery.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved deep unified discovery results to {out_path}", flush=True)
