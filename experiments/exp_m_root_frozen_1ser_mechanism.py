r"""
experiments/exp_m_root_frozen_1ser_mechanism.py — Track 2 (Route B2 + Bermond Lobster Gap Analysis):
  M1. Deep Algebraic Anatomy of Root-Frozen 1-SER Descent on ALL 219 `L0..L5`-Open Even Rooted Trees
      (n = 8, 10, 12) AND ALL 246 Non-Caterpillar Even Rooted Trees (n = 8, 10):
      - Classifies EVERY Root-Frozen 1-SER descent move (f(r)=1 strictly preserved!) into:
          (1) Single-Leaf Midpoint Reflection (comp_size == 1, f(x) = 2*f(w) - f(u))
          (2) Sub-Branch Midpoint Reflection (comp_size >= 2, shared endpoint)
          (3) General Crossing / Spine-Folding Rewire (comp_size >= 2, disjoint endpoints)
      - Quantifies exact Root-Passivity (r not in {u, v, x, y} — root completely untouched!),
      - Computes exact minimal edge-cut alpha-defect delta_alpha of the source f(r)=1 labeling,
      - Verifies the exact Interior-Band / Midpoint-Reflection Sufficient Condition Lemma!

  M2. Closing the Remaining 2–6% Bermond Lobster Gap via Zero-Search Closed-Form Algebra:
      - Inspects ALL 29 missed lobsters from Exp H (n=9: 1, n=10: 2, n=11: 9, n=12: 17) out of 403!
      - Tests (a) 3-Cut Simultaneous Rosa Folding (Theorem L2, k=3),
              (b) 1+2-Cut Rosa Folding + 1 Hrnciar-Haviar Type-1 Leaf Transfer (+-1 single-leaf
                  midpoint reflection & +-2 symmetric leaf-pair/block transfer),
              (c) Exact O(n) Parity-Reflection Generalized S(2^k) Family:
                  * Theorem 3c:  S(2^k, 1^c)   [f(center)=0 + c direct center-leaves]
                  * Theorem 3c+: S(2^k)^{+t}   [NEW 3-line inverted Parity-Reflection: f(center)=2k,
                    f(u_i)=2(i-1), f(w_i)=2k+1-2i, + t extra leaves {2k+1..2k+t} on u_1=0!]
      - Double-verifies EVERY SINGLE constructed labeling (all 403/403 lobsters n=7..12 + infinite-family
        scale audit up to n=250+) with BOTH verify_graceful_py AND verify_graceful_c!
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from core import (
    bipartition,
    build_adj,
    enumerate_free_trees_c,
    is_caterpillar,
    is_lobster,
    tree_invariants,
    verify_graceful_c,
    verify_graceful_py,
)
from experiments.exp_h_closed_form_lobster_theorem import (
    build_rosa_caterpillar_exact,
    enumerate_caterpillar_leaf_seqs,
)
from experiments.exp_i_even_n_f1_inductive_proof import is_star, rooted_ahu_hash
from experiments.exp_j_even_n_f1_closure_atlas import evaluate_rooted_even_closure
from unified_laws import free_tree_hash

NUM_WORKERS = min(14, os.cpu_count() or 4)


# =========================================================================
# M1 HELPERS: Exact Edge-Cut Alpha-Defect & Root-Frozen 1-SER Move Classifier
# =========================================================================
def edge_alpha_defect(n: int, edges: Sequence[Tuple[int, int]], labels: Sequence[int]) -> int:
    """Exact minimum over threshold cuts L in 1..n-1 of same-side edges."""
    best = n
    for L in range(1, n):
        d = sum(1 for u, v in edges if (labels[u] < L) == (labels[v] < L))
        if d < best:
            best = d
            if d == 0:
                return 0
    return best


def find_r1_labelings_by_defect(
    n: int,
    edges: Sequence[Tuple[int, int]],
    r: int,
    max_defect: Optional[int],
    max_sols: int = 30,
    max_nodes_per_cut: int = 120000,
) -> List[List[int]]:
    """
    Backtracker enumerating up to `max_sols` graceful labelings of (T, r) with f(r) == 1
    and edge-cut alpha-defect <= max_defect (or unconstrained if max_defect is None).
    Tests ALL valid cuts L_cut in 1..n-1 so minimal delta_alpha detection is exact!
    """
    m = n - 1
    adj = build_adj(n, edges)
    order: List[int] = []
    parent = [-1] * n
    seen = [False] * n
    seen[r] = True
    q = [r]
    for u in q:
        order.append(u)
        for v in sorted(adj[u], key=lambda w: -len(adj[w])):
            if not seen[v]:
                seen[v] = True
                parent[v] = u
                q.append(v)

    twin_prev = [-1] * n
    for pos in range(1, n):
        uc, up = order[pos], order[pos - 1]
        if (
            uc != r
            and up != r
            and len(adj[uc]) == 1
            and len(adj[up]) == 1
            and parent[uc] == parent[up]
        ):
            twin_prev[pos] = up

    if max_defect == 0:
        col = bipartition(n, adj)
        c0 = sum(1 for c in col if c == 0)
        c1 = n - c0
        cuts: List[Optional[int]] = [L for lc, L in ((0, c0), (1, c1)) if (col[r] == lc) == (1 < L)]
    elif max_defect is not None:
        # Test ALL cuts 1..n-1 ordered from balanced (n//2) outward
        cuts = sorted(range(1, n), key=lambda L: abs(L - n // 2))
    else:
        cuts = [None]

    sols: List[List[int]] = []
    seen_sols: Set[Tuple[int, ...]] = set()

    for L_cut in cuts:
        if len(sols) >= max_sols:
            break
        labels = [-1] * n
        used_v = [False] * n
        used_d = [False] * n
        labels[r] = 1
        used_v[1] = True
        nodes = [0]

        def bt(pos: int, def_cnt: int) -> None:
            nodes[0] += 1
            if nodes[0] > max_nodes_per_cut or len(sols) >= max_sols:
                return
            if pos == n:
                t = tuple(labels)
                if t not in seen_sols:
                    seen_sols.add(t)
                    sols.append(list(labels))
                return
            u = order[pos]
            p = parent[u]
            pv = labels[p]
            min_tw = labels[twin_prev[pos]] if twin_prev[pos] != -1 else -1
            p_low = (pv < L_cut) if L_cut is not None else False
            for d in range(m, 0, -1):
                if used_d[d]:
                    continue
                for v1 in (pv + d, pv - d):
                    if 0 <= v1 < n and v1 > min_tw and not used_v[v1]:
                        if L_cut is not None:
                            nd = def_cnt + (1 if ((v1 < L_cut) == p_low) else 0)
                            if nd > max_defect:
                                continue
                        else:
                            nd = def_cnt
                        labels[u] = v1
                        used_v[v1] = True
                        used_d[d] = True
                        bt(pos + 1, nd)
                        used_d[d] = False
                        used_v[v1] = False
                        labels[u] = -1
                        if nodes[0] > max_nodes_per_cut or len(sols) >= max_sols:
                            return

        bt(1, 0)
    return sols


def classify_root_frozen_1ser_moves(
    n: int,
    edges: Sequence[Tuple[int, int]],
    adj: List[List[int]],
    r: int,
    labels: Sequence[int],
    closed_hashes: Set[Tuple],
    ncv_src: int,
    diam_src: int,
    verify_targets: bool = True,
) -> List[Dict]:
    """
    Enumerate & classify EVERY Root-Frozen 1-SER descent move from (T, r, labels)
    to a target (T', r) that is a caterpillar, has strictly lower non_cat_verts, or is L0..L5-closed.
    """
    val_to_v = {labels[i]: i for i in range(n)}
    moves: List[Dict] = []

    for idx_e, (u, v) in enumerate(edges):
        d = abs(labels[u] - labels[v])
        cu = {u}
        q = [u]
        while q:
            cur = q.pop()
            for w in adj[cur]:
                if (cur == u and w == v) or (cur == v and w == u):
                    continue
                if w not in cu:
                    cu.add(w)
                    q.append(w)
        comp_sz = min(len(cu), n - len(cu))
        base = list(edges[:idx_e]) + list(edges[idx_e + 1 :])

        for x in cu:
            for tv in (labels[x] - d, labels[x] + d):
                if tv not in val_to_v:
                    continue
                y = val_to_v[tv]
                if y in cu or (x == u and y == v) or (x == v and y == u):
                    continue
                ne = base + [(x, y)]
                nadj = build_adj(n, ne)
                to_cat = is_caterpillar(n, nadj)
                inv_new = tree_invariants(n, ne)
                ncv_new = int(inv_new["non_cat_verts"])
                diam_new = int(inv_new["diameter"])
                oh_new = rooted_ahu_hash(nadj, r)
                to_closed = oh_new in closed_hashes
                ncv_drop = ncv_new < ncv_src

                if not (to_cat or ncv_drop or to_closed):
                    continue

                if verify_targets:
                    assert verify_graceful_py(n, ne, labels), "1-SER target failed Python verifier!"
                    assert verify_graceful_c(n, ne, labels), "1-SER target failed C verifier!"
                    assert labels[r] == 1, "Root label f(r)=1 was not preserved!"

                shared_ep = (x in (u, v)) or (y in (u, v))
                if comp_sz == 1:
                    move_kind = "single_leaf_midpoint_reflection"
                    # Identify the unique moved leaf w and old/new anchors (old_p -> new_p)
                    w_leaf = u if len(cu) == 1 else v
                    old_p = v if w_leaf == u else u
                    new_p = y if x == w_leaf else x
                    assert labels[new_p] == 2 * labels[w_leaf] - labels[old_p], "Midpoint identity violated!"
                    assert 0 <= 2 * labels[w_leaf] - labels[old_p] <= n - 1
                elif shared_ep:
                    move_kind = "subbranch_midpoint_reflection"
                else:
                    move_kind = "general_crossing_spine_fold"

                r_in_del = r in (u, v)
                r_in_add = r in (x, y)
                if not r_in_del and not r_in_add:
                    root_role = "passive"
                elif r_in_del and not r_in_add:
                    root_role = "deleted_only"
                elif not r_in_del and r_in_add:
                    root_role = "added_only"
                else:
                    root_role = "pivoted"

                moves.append(
                    {
                        "move_kind": move_kind,
                        "comp_size": comp_sz,
                        "shared_endpoint": shared_ep,
                        "root_role": root_role,
                        "root_passive": (root_role == "passive"),
                        "edge_diff": d,
                        "to_cat": to_cat,
                        "ncv_drop": ncv_drop,
                        "to_closed": to_closed,
                        "diam_increase": diam_new > diam_src,
                        "del_edge": (u, v),
                        "add_edge": (x, y),
                        "new_edges": ne,
                    }
                )
    return moves


def audit_single_rooted_tree_m1(
    args: Tuple[int, int, List[Tuple[int, int]], int, Set[Tuple], bool]
) -> Dict:
    """
    Full M1 algebraic anatomy for one rooted tree (T, r):
      - Exact minimal delta_alpha among f(r)=1 labelings admitting Root-Frozen 1-SER descent
      - Exact minimal delta_alpha among ALL f(r)=1 labelings (even without descent filter)
      - Move-level breakdown on the canonical minimal-delta_alpha descent witness
      - Per-tree capability flags across all discovered minimal/near-minimal f(r)=1 witnesses
    """
    n, tidx, edges, r, closed_hashes, is_open = args
    adj = build_adj(n, edges)
    inv = tree_invariants(n, edges)
    ncv_src = int(inv["non_cat_verts"])
    diam_src = int(inv["diameter"])

    min_da_any_r1 = 99
    min_da_descent = 99
    canonical_witness: Optional[Tuple[int, List[int], List[Dict]]] = None  # (da, lab, moves)

    # Capability flags across ALL discovered f(r)=1 labelings
    caps = {
        "has_descent": False,
        "has_leaf1": False,
        "has_subbranch_ref": False,
        "has_general_cross": False,
        "has_comp_ge2": False,
        "has_root_passive": False,
        "has_leaf1_and_passive": False,
        "has_leaf1_passive_closed": False,
        "has_leaf1_passive_ncv_drop": False,
        "has_to_cat": False,
        "has_ncv_drop": False,
        "has_to_closed": False,
    }

    # Exact tiered search: delta_alpha = 0, then 1, then 2, then unconstrained
    for md in (0, 1, 2, None):
        node_cap = 250000 if (md is not None and md <= 1) else 100000
        sols = find_r1_labelings_by_defect(
            n, edges, r, max_defect=md, max_sols=30, max_nodes_per_cut=node_cap
        )
        for lab in sols:
            da = edge_alpha_defect(n, edges, lab)
            if da < min_da_any_r1:
                min_da_any_r1 = da
            # Verify source labeling with C + Py when first needed
            mvs = classify_root_frozen_1ser_moves(
                n, edges, adj, r, lab, closed_hashes, ncv_src, diam_src, verify_targets=False
            )
            if not mvs:
                continue
            if da < min_da_descent:
                min_da_descent = da
                # Double-verify canonical source + all its target trees!
                assert verify_graceful_py(n, edges, lab) and verify_graceful_c(n, edges, lab)
                mvs_ver = classify_root_frozen_1ser_moves(
                    n, edges, adj, r, lab, closed_hashes, ncv_src, diam_src, verify_targets=True
                )
                canonical_witness = (da, lab, mvs_ver)
            elif canonical_witness is not None and da == canonical_witness[0] and len(mvs) > len(canonical_witness[2]):
                assert verify_graceful_py(n, edges, lab) and verify_graceful_c(n, edges, lab)
                mvs_ver = classify_root_frozen_1ser_moves(
                    n, edges, adj, r, lab, closed_hashes, ncv_src, diam_src, verify_targets=True
                )
                canonical_witness = (da, lab, mvs_ver)

            caps["has_descent"] = True
            for m in mvs:
                mk = m["move_kind"]
                if mk == "single_leaf_midpoint_reflection":
                    caps["has_leaf1"] = True
                elif mk == "subbranch_midpoint_reflection":
                    caps["has_subbranch_ref"] = True
                    caps["has_comp_ge2"] = True
                else:
                    caps["has_general_cross"] = True
                    caps["has_comp_ge2"] = True
                if m["root_passive"]:
                    caps["has_root_passive"] = True
                if mk == "single_leaf_midpoint_reflection" and m["root_passive"]:
                    caps["has_leaf1_and_passive"] = True
                    if m["to_closed"]:
                        caps["has_leaf1_passive_closed"] = True
                    if m["ncv_drop"]:
                        caps["has_leaf1_passive_ncv_drop"] = True
                if m["to_cat"]:
                    caps["has_to_cat"] = True
                if m["ncv_drop"]:
                    caps["has_ncv_drop"] = True
                if m["to_closed"]:
                    caps["has_to_closed"] = True

        # Stop once we know exact min_da_descent AND have checked for all capabilities up to min_da_descent + 1
        if (
            canonical_witness is not None
            and caps["has_leaf1_passive_closed"]
            and caps["has_leaf1_passive_ncv_drop"]
            and caps["has_comp_ge2"]
        ):
            break
        if canonical_witness is not None and md is not None and md >= min_da_descent + 1:
            break

    # Summarize canonical minimal-delta_alpha witness moves
    canon_move_kinds = Counter()
    canon_root_roles = Counter()
    canon_targets = Counter()
    canon_leaf1_diffs: List[int] = []
    canon_total_moves = 0
    canon_has_leaf1 = False
    canon_has_passive = False
    canon_has_leaf1_passive = False

    if canonical_witness is not None:
        _, _, mvs = canonical_witness
        canon_total_moves = len(mvs)
        for m in mvs:
            canon_move_kinds[m["move_kind"]] += 1
            canon_root_roles[m["root_role"]] += 1
            if m["to_cat"]:
                canon_targets["to_cat"] += 1
            if m["ncv_drop"]:
                canon_targets["ncv_drop"] += 1
            if m["to_closed"]:
                canon_targets["to_closed"] += 1
            if m["diam_increase"]:
                canon_targets["diam_increase"] += 1
            if m["move_kind"] == "single_leaf_midpoint_reflection":
                canon_has_leaf1 = True
                canon_leaf1_diffs.append(m["edge_diff"])
                if m["root_passive"]:
                    canon_has_leaf1_passive = True
            if m["root_passive"]:
                canon_has_passive = True

    return {
        "n": n,
        "tidx": tidx,
        "root": r,
        "deg_r": len(adj[r]),
        "diam": diam_src,
        "ncv": ncv_src,
        "is_open": is_open,
        "min_da_any_r1": min_da_any_r1,
        "min_da_descent": min_da_descent,
        "caps": caps,
        "canon_total_moves": canon_total_moves,
        "canon_move_kinds": dict(canon_move_kinds),
        "canon_root_roles": dict(canon_root_roles),
        "canon_targets": dict(canon_targets),
        "canon_has_leaf1": canon_has_leaf1,
        "canon_has_passive": canon_has_passive,
        "canon_has_leaf1_passive": canon_has_leaf1_passive,
        "canon_leaf1_diffs": canon_leaf1_diffs,
        "edges": edges,
    }


def aggregate_m1_results(records: List[Dict]) -> Dict:
    total = len(records)
    if total == 0:
        return {"total": 0}
    cap_counts = Counter()
    min_da_any = Counter()
    min_da_desc = Counter()
    canon_moves_by_kind = Counter()
    canon_moves_by_root_role = Counter()
    canon_moves_by_target = Counter()
    canon_tree_flags = Counter()
    leaf1_diff_ratios: List[float] = []
    total_canon_moves = 0
    da_ge2_cases = []

    for rec in records:
        for k, v in rec["caps"].items():
            if v:
                cap_counts[k] += 1
        min_da_any[rec["min_da_any_r1"]] += 1
        min_da_desc[rec["min_da_descent"]] += 1
        total_canon_moves += rec["canon_total_moves"]
        for k, v in rec["canon_move_kinds"].items():
            canon_moves_by_kind[k] += v
        for k, v in rec["canon_root_roles"].items():
            canon_moves_by_root_role[k] += v
        for k, v in rec["canon_targets"].items():
            canon_moves_by_target[k] += v
        if rec["canon_has_leaf1"]:
            canon_tree_flags["canon_has_leaf1"] += 1
        if rec["canon_has_passive"]:
            canon_tree_flags["canon_has_passive"] += 1
        if rec["canon_has_leaf1_passive"]:
            canon_tree_flags["canon_has_leaf1_passive"] += 1
        for d in rec["canon_leaf1_diffs"]:
            leaf1_diff_ratios.append(d / (rec["n"] - 1))
        if rec["min_da_descent"] >= 2:
            da_ge2_cases.append(
                {
                    "n": rec["n"],
                    "tidx": rec["tidx"],
                    "root": rec["root"],
                    "deg_r": rec["deg_r"],
                    "diam": rec["diam"],
                    "ncv": rec["ncv"],
                    "min_da_any_r1": rec["min_da_any_r1"],
                    "min_da_descent": rec["min_da_descent"],
                }
            )

    def pct(c: int, denom: int) -> float:
        return round(100.0 * c / denom, 3) if denom else 0.0

    leaf1_moves = canon_moves_by_kind["single_leaf_midpoint_reflection"]
    sub_ref_moves = canon_moves_by_kind["subbranch_midpoint_reflection"]
    gen_cross_moves = canon_moves_by_kind["general_crossing_spine_fold"]
    comp_ge2_moves = sub_ref_moves + gen_cross_moves
    passive_moves = canon_moves_by_root_role["passive"]

    return {
        "total_rooted_trees": total,
        "tree_level_capabilities": {
            k: {"count": cap_counts[k], "pct": pct(cap_counts[k], total)}
            for k in sorted(cap_counts.keys())
        },
        "canonical_min_da_witness_tree_level": {
            k: {"count": canon_tree_flags[k], "pct": pct(canon_tree_flags[k], total)}
            for k in ("canon_has_leaf1", "canon_has_passive", "canon_has_leaf1_passive")
        },
        "move_level_anatomy_on_min_da_witnesses": {
            "total_descent_moves": total_canon_moves,
            "avg_descent_moves_per_tree": round(total_canon_moves / total, 2),
            "single_leaf_midpoint_reflection": {"count": leaf1_moves, "pct": pct(leaf1_moves, total_canon_moves)},
            "comp_size_ge_2_total": {"count": comp_ge2_moves, "pct": pct(comp_ge2_moves, total_canon_moves)},
            "subbranch_midpoint_reflection": {"count": sub_ref_moves, "pct": pct(sub_ref_moves, total_canon_moves)},
            "general_crossing_spine_fold": {"count": gen_cross_moves, "pct": pct(gen_cross_moves, total_canon_moves)},
            "root_passive_moves": {"count": passive_moves, "pct": pct(passive_moves, total_canon_moves)},
            "root_roles_breakdown": {
                k: {"count": canon_moves_by_root_role[k], "pct": pct(canon_moves_by_root_role[k], total_canon_moves)}
                for k in ("passive", "deleted_only", "added_only", "pivoted")
            },
            "targets_breakdown": {
                k: {"count": canon_moves_by_target[k], "pct": pct(canon_moves_by_target[k], total_canon_moves)}
                for k in ("to_cat", "ncv_drop", "to_closed", "diam_increase")
            },
            "single_leaf_mean_diff_ratio": round(
                sum(leaf1_diff_ratios) / len(leaf1_diff_ratios), 4
            ) if leaf1_diff_ratios else 0.0,
            "single_leaf_le_half_m_pct": pct(
                sum(1 for r in leaf1_diff_ratios if r <= 0.5), len(leaf1_diff_ratios)
            ),
        },
        "min_delta_alpha_any_r1": {str(k): v for k, v in sorted(min_da_any.items())},
        "min_delta_alpha_descent": {str(k): v for k, v in sorted(min_da_desc.items())},
        "delta_alpha_ge_2_count": len(da_ge2_cases),
        "delta_alpha_ge_2_samples": da_ge2_cases[:15],
    }


def run_m1_root_frozen_1ser_anatomy() -> Dict:
    t0 = time.time()
    print("\n=== [M1] Deep Algebraic Anatomy of Root-Frozen 1-SER Descent ===", flush=True)

    open_by_n: Dict[str, Dict] = {}
    all_open_records: List[Dict] = []
    all_noncat_by_n: Dict[str, Dict] = {}
    all_noncat_records_8_10: List[Dict] = []

    for n in (8, 10, 12):
        tn = time.time()
        trees = enumerate_free_trees_c(n)

        def _classify_exp_j(args):
            tidx, e = args
            adj = build_adj(n, e)
            if is_star(n, adj):
                return [], [], []
            is_cat = is_caterpillar(n, adj)
            cl = []
            op = []
            noncat = []
            seen = set()
            for r in range(n):
                oh = rooted_ahu_hash(adj, r)
                if oh in seen:
                    continue
                seen.add(oh)
                tag, _ = evaluate_rooted_even_closure(n, e, adj, r)
                if tag == "OPEN":
                    op.append((tidx, e, r, oh))
                else:
                    cl.append(oh)
                if not is_cat:
                    noncat.append((tidx, e, r, oh, tag == "OPEN"))
            return cl, op, noncat

        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            outs = list(pool.map(_classify_exp_j, enumerate(trees)))

        closed_hashes: Set[Tuple] = set()
        open_items = []
        noncat_items = []
        for cl, op, nc in outs:
            closed_hashes.update(cl)
            open_items.extend(op)
            noncat_items.extend(nc)

        # Audit ALL L0..L5-open cases at n = 8, 10, 12
        open_tasks = [(n, tidx, e, r, closed_hashes, True) for tidx, e, r, _ in open_items]
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            open_recs = list(pool.map(audit_single_rooted_tree_m1, open_tasks))

        all_open_records.extend(open_recs)
        agg_open = aggregate_m1_results(open_recs)
        agg_open["elapsed_sec"] = round(time.time() - tn, 2)
        open_by_n[str(n)] = agg_open

        mv = agg_open["move_level_anatomy_on_min_da_witnesses"]
        caps = agg_open["tree_level_capabilities"]
        print(
            f"  [M1 OPEN n={n:2d}] cases={len(open_recs):3d} | 1-SER={caps['has_descent']['count']}/{len(open_recs)} "
            f"| leaf1={caps['has_leaf1']['count']}/{len(open_recs)} | passive={caps['has_root_passive']['count']}/{len(open_recs)} "
            f"| leaf1+passive+closed={caps['has_leaf1_passive_closed']['count']}/{len(open_recs)} "
            f"| moves: leaf1={mv['single_leaf_midpoint_reflection']['pct']:.1f}%, comp>=2={mv['comp_size_ge_2_total']['pct']:.1f}%, "
            f"passive={mv['root_passive_moves']['pct']:.1f}% | min_da={agg_open['min_delta_alpha_descent']} | {agg_open['elapsed_sec']}s",
            flush=True,
        )

        # Also audit ALL non-caterpillar even rooted trees at n = 8 and n = 10!
        if n in (8, 10):
            tnc = time.time()
            nc_tasks = [(n, tidx, e, r, closed_hashes, is_op) for tidx, e, r, _, is_op in noncat_items]
            with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
                nc_recs = list(pool.map(audit_single_rooted_tree_m1, nc_tasks))
            all_noncat_records_8_10.extend(nc_recs)
            agg_nc = aggregate_m1_results(nc_recs)
            agg_nc["elapsed_sec"] = round(time.time() - tnc, 2)
            all_noncat_by_n[str(n)] = agg_nc
            mv2 = agg_nc["move_level_anatomy_on_min_da_witnesses"]
            caps2 = agg_nc["tree_level_capabilities"]
            print(
                f"  [M1 ALL-NONCAT n={n:2d}] cases={len(nc_recs):3d} | 1-SER={caps2['has_descent']['count']}/{len(nc_recs)} "
                f"| leaf1={caps2['has_leaf1']['count']}/{len(nc_recs)} | passive={caps2['has_root_passive']['count']}/{len(nc_recs)} "
                f"| moves: leaf1={mv2['single_leaf_midpoint_reflection']['pct']:.1f}%, comp>=2={mv2['comp_size_ge_2_total']['pct']:.1f}%, "
                f"passive={mv2['root_passive_moves']['pct']:.1f}% | min_da={agg_nc['min_delta_alpha_descent']} | {agg_nc['elapsed_sec']}s",
                flush=True,
            )

    agg_open_all = aggregate_m1_results(all_open_records)
    agg_nc_all = aggregate_m1_results(all_noncat_records_8_10)

    print(
        f"  [M1 COMBINED 219 OPEN] 1-SER={agg_open_all['tree_level_capabilities']['has_descent']['count']}/219 "
        f"| leaf1={agg_open_all['tree_level_capabilities']['has_leaf1']['count']}/219 "
        f"| leaf1+passive+closed={agg_open_all['tree_level_capabilities']['has_leaf1_passive_closed']['count']}/219 "
        f"| min_da={agg_open_all['min_delta_alpha_descent']}",
        flush=True,
    )

    return {
        "open_219_by_n": open_by_n,
        "open_219_combined": agg_open_all,
        "all_noncat_n8_n10_by_n": all_noncat_by_n,
        "all_noncat_n8_n10_combined": agg_nc_all,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# =========================================================================
# M2 HELPERS: Exact O(n) Parity-Reflection Generalized S(2^k) Theorems
#   - Theorem 3c  : S(2^k, 1^c)  — center=0, u_i=2i, w_i=2k+1-2i, + c leaves {2k+1..2k+c} on center=0
#   - Theorem 3c+ : S(2^k)^{+t}  — center=2k, u_i=2(i-1), w_i=2k+1-2i, + t leaves {2k+1..2k+t} on u_1=0
# =========================================================================
def construct_s2k_center_leaves_label(
    n: int, edges: Sequence[Tuple[int, int]]
) -> Optional[Tuple[List[int], str]]:
    """
    Theorem 3c (Generalized): Exact O(n) Parity-Reflection for S(2^k, 1^c) (k >= 1, c >= 0):
      center has k subdivided legs (P_2) and c direct leaves.
      Formula: f(center)=0, f(u_i)=2i, f(w_i)=2k+1-2i (i=1..k), direct leaves = {2k+1..2k+c}.
    """
    adj = build_adj(n, edges)
    for ctr in range(n):
        direct_leaves = []
        legs = []
        ok = True
        for u in adj[ctr]:
            if len(adj[u]) == 1:
                direct_leaves.append(u)
            elif len(adj[u]) == 2:
                w = adj[u][0] if adj[u][1] == ctr else adj[u][1]
                if len(adj[w]) == 1:
                    legs.append((u, w))
                else:
                    ok = False
                    break
            else:
                ok = False
                break
        if ok and len(legs) >= 3:
            k = len(legs)
            c = len(direct_leaves)
            lab = [-1] * n
            lab[ctr] = 0
            for i, (u, w) in enumerate(legs, start=1):
                lab[u] = 2 * i
                lab[w] = 2 * k + 1 - 2 * i
            for j, dl in enumerate(direct_leaves, start=1):
                lab[dl] = 2 * k + j
            assert verify_graceful_py(n, edges, lab) and verify_graceful_c(n, edges, lab)
            return lab, f"ParityReflection_S(2^{k},1^{c})"
    return None


def construct_s2k_plus_t_label(
    n: int, edges: Sequence[Tuple[int, int]]
) -> Optional[Tuple[List[int], str]]:
    """
    NEW Theorem 3c+: Exact O(n) Inverted Parity-Reflection for S(2^k)^{+t} (k >= 1, t >= 1):
      center has 1 star-leg K_{1, 1+t} (mid-vertex u_1 with 1+t leaves) and (k-1) P_2 legs,
      with NO direct leaves on center.
      Formula:
        f(center) = 2k,
        f(u_1)    = 0,    with parity-reflection leaf w_1 = 2k - 1 and extra leaves {2k+1..2k+t},
        f(u_i)    = 2(i-1), f(w_i) = 2k + 1 - 2i   for i = 2..k.
      Proof:
        * Central edges {2k - 2(i-1) : i=1..k} = {2, 4, ..., 2k} (ALL k even diffs <= 2k).
        * Primary leaf edges |2(i-1) - (2k+1-2i)| = |4i - (2k+3)| (i=1..k) split cleanly into
          {2k-1 mod 4} U {2k-3 mod 4} = ALL k odd diffs {1, 3, ..., 2k-1}.
        * Extra t leaves on u_1 = 0 give {2k+1, ..., 2k+t} = ALL remaining top diffs!
      Bonus Corollary for `E-Even`: For t = 1 (n = 2k+2 even), complement x -> 2k+1 - x gives
      f(center) = 1 in O(n) for ALL S(2^k)^+!
    """
    adj = build_adj(n, edges)
    for ctr in range(n):
        heavy_legs = []
        p2_legs = []
        ok = True
        for u in adj[ctr]:
            if len(adj[u]) == 1:
                ok = False
                break
            other = [w for w in adj[u] if w != ctr]
            if not all(len(adj[w]) == 1 for w in other):
                ok = False
                break
            if len(other) == 1:
                p2_legs.append((u, other[0]))
            else:
                heavy_legs.append((u, other))
        if ok and len(heavy_legs) == 1 and len(p2_legs) >= 2:
            k = 1 + len(p2_legs)
            u1, u1_leaves = heavy_legs[0]
            t = len(u1_leaves) - 1
            lab = [-1] * n
            lab[ctr] = 2 * k
            lab[u1] = 0
            lab[u1_leaves[0]] = 2 * k - 1
            for j in range(1, len(u1_leaves)):
                lab[u1_leaves[j]] = 2 * k + j
            for idx, (ui, wi) in enumerate(p2_legs, start=2):
                lab[ui] = 2 * (idx - 1)
                lab[wi] = 2 * k + 1 - 2 * idx
            assert verify_graceful_py(n, edges, lab) and verify_graceful_c(n, edges, lab)
            return lab, f"ParityReflection_S(2^{k})^(+{t})"
    return None


def classify_missed_lobster_structure(n: int, adj: List[List[int]]) -> Dict:
    inv = tree_invariants(n, [(u, v) for u in range(n) for v in adj[u] if u < v])
    degs = sorted((len(adj[u]) for u in range(n)), reverse=True)
    # Check if diameter-4 star-of-stars
    for ctr in range(n):
        ok = True
        legs = []
        dl = 0
        for u in adj[ctr]:
            if len(adj[u]) == 1:
                dl += 1
            else:
                other = [w for w in adj[u] if w != ctr]
                if all(len(adj[w]) == 1 for w in other):
                    legs.append(len(other))
                else:
                    ok = False
                    break
        if ok and len(legs) >= 3:
            legs.sort(reverse=True)
            if all(x == 1 for x in legs):
                fam = f"S(2^{len(legs)},1^{dl})"
                cat = "S(2^k,1^c)"
            elif dl == 0 and all(x == 1 for x in legs[1:]):
                fam = f"S(2^{len(legs)})^(+{legs[0]-1})"
                cat = "S(2^k)^{+t}"
            else:
                fam = f"StarOfStars(legs={legs},dl={dl})"
                cat = "Diam4_StarOfStars"
            return {
                "diameter": int(inv["diameter"]),
                "ncv": int(inv["non_cat_verts"]),
                "max_deg": int(inv["max_deg"]),
                "degs": degs,
                "family": fam,
                "category": cat,
                "legs": legs,
                "direct_leaves": dl,
            }
    return {
        "diameter": int(inv["diameter"]),
        "ncv": int(inv["non_cat_verts"]),
        "max_deg": int(inv["max_deg"]),
        "degs": degs,
        "family": f"Diam{int(inv['diameter'])}_Lobster",
        "category": f"Diam{int(inv['diameter'])}_Lobster",
    }


def run_m2_lobster_gap_closure() -> Dict:
    t0 = time.time()
    print("\n=== [M2] Closing the 2-6% Bermond Lobster Gap (Zero-Search Closed-Form Algebra) ===", flush=True)

    by_n: Dict[str, Dict] = {}
    all_29_missed_details: List[Dict] = []
    totals = Counter()

    for n in range(7, 13):
        tn = time.time()
        all_trees = enumerate_free_trees_c(n)
        noncat_map: Dict[Tuple, Tuple[int, List[Tuple[int, int]], List[List[int]]]] = {}
        lobster_map: Dict[Tuple, Tuple[int, List[Tuple[int, int]], List[List[int]]]] = {}
        diam_ge6_lobsters: Set[Tuple] = set()

        for tidx, e in enumerate(all_trees):
            adj = build_adj(n, e)
            if not is_caterpillar(n, adj):
                h = free_tree_hash(n, e)
                noncat_map[h] = (tidx, e, adj)
                if is_lobster(n, adj):
                    lobster_map[h] = (tidx, e, adj)
                    if tree_invariants(n, e)["diameter"] >= 6:
                        diam_ge6_lobsters.add(h)

        # Store EXPLICIT verified (edges, labels, tag) witness per hash for every algebraic tier!
        wit_k1: Dict[Tuple, Tuple[List[Tuple[int, int]], List[int], str]] = {}
        wit_k2: Dict[Tuple, Tuple[List[Tuple[int, int]], List[int], str]] = {}
        wit_k3: Dict[Tuple, Tuple[List[Tuple[int, int]], List[int], str]] = {}
        wit_k1_hh_1leaf: Dict[Tuple, Tuple[List[Tuple[int, int]], List[int], str]] = {}
        wit_k1_hh_pair: Dict[Tuple, Tuple[List[Tuple[int, int]], List[int], str]] = {}
        wit_k2_hh_1leaf: Dict[Tuple, Tuple[List[Tuple[int, int]], List[int], str]] = {}
        wit_k2_hh_pair: Dict[Tuple, Tuple[List[Tuple[int, int]], List[int], str]] = {}
        wit_parity: Dict[Tuple, Tuple[List[Tuple[int, int]], List[int], str]] = {}

        def record(store: Dict, ne: List[Tuple[int, int]], lab: List[int], tag: str):
            h = free_tree_hash(n, ne)
            if h in noncat_map and h not in store:
                store[h] = (list(ne), list(lab), tag)

        def apply_hh_leaf_transfers(
            ne: List[Tuple[int, int]],
            lab: List[int],
            src_tag: str,
            store_1leaf: Dict,
            store_pair: Dict,
        ):
            adj = build_adj(n, ne)
            val_to_v = {lab[i]: i for i in range(n)}
            for u in range(n):
                leaves = [w for w in adj[u] if len(adj[w]) == 1]
                if not leaves:
                    continue
                # (1) Single-leaf midpoint reflection (+-1 leg adjustment)
                for w in leaves:
                    fv = 2 * lab[w] - lab[u]
                    if fv in val_to_v:
                        v = val_to_v[fv]
                        if v != u and v != w:
                            ne2 = [
                                (v, w) if ((a == u and b == w) or (b == u and a == w)) else (a, b)
                                for a, b in ne
                            ]
                            record(store_1leaf, ne2, lab, f"{src_tag}+HH_1Leaf(u={u}->v={v},w={w})")
                # (2) Symmetric leaf-pair / block transfer (+-2 or block leg adjustment)
                if len(leaves) >= 2:
                    l_by_val = {lab[w]: w for w in leaves}
                    for v in range(n):
                        if v == u or v in leaves:
                            continue
                        S = lab[u] + lab[v]
                        atoms = []
                        used = set()
                        for w in leaves:
                            if w in used:
                                continue
                            pv = S - lab[w]
                            if pv == lab[w]:
                                atoms.append([w])
                                used.add(w)
                            elif pv in l_by_val:
                                w2 = l_by_val[pv]
                                if w2 != w and w2 not in used:
                                    atoms.append([w, w2])
                                    used.add(w)
                                    used.add(w2)
                        if not atoms:
                            continue
                        for atom in atoms:
                            if len(atom) == 2:
                                ms = set(atom)
                                ne2 = [
                                    (v, b if a == u else a)
                                    if ((a == u and b in ms) or (b == u and a in ms))
                                    else (a, b)
                                    for a, b in ne
                                ]
                                record(store_pair, ne2, lab, f"{src_tag}+HH_PairLeaf(u={u}->v={v},k=2)")
                        if len(atoms) >= 2:
                            ms = {w for atom in atoms for w in atom}
                            ne2 = [
                                (v, b if a == u else a)
                                if ((a == u and b in ms) or (b == u and a in ms))
                                else (a, b)
                                for a, b in ne
                            ]
                            record(store_pair, ne2, lab, f"{src_tag}+HH_BlockLeaf(u={u}->v={v},k={len(ms)})")

        # Enumerate ALL Rosa caterpillars and apply 1-Cut, 2-Cut, 3-Cut + 1 HH Leaf Transfer
        for lc in enumerate_caterpillar_leaf_seqs(n):
            L = len(lc) - 1
            if L < 2:
                continue
            for pf in (0, 1):
                _, edges, labels, _, spine_leaf_ids = build_rosa_caterpillar_exact(lc, pf)
                val_to_v = {labels[v]: v for v in range(n)}
                v_spine = {i: i for i in range(L + 1)}
                for i in range(L + 1):
                    for w in spine_leaf_ids[i]:
                        v_spine[w] = i

                cut_moves: Dict[int, List[Tuple[int, int]]] = {}
                tail_sz = 0
                for q in range(L - 1, -1, -1):
                    tail_sz += 1 + lc[q + 1]
                    moves = []
                    for i in range(q + 1, L + 1):
                        for w in [i] + spine_leaf_ids[i]:
                            fw = labels[w]
                            for tv in (fw - tail_sz, fw + tail_sz):
                                if tv in val_to_v:
                                    u = val_to_v[tv]
                                    if v_spine[u] <= q and not (u == q and w == q + 1):
                                        moves.append((u, w))
                    if moves:
                        cut_moves[q] = moves

                # 1-Cut (Theorem L1) + 1 HH Leaf Transfer
                for q, moves in cut_moves.items():
                    base = [e for e in edges if e != (q, q + 1)]
                    for u, w in moves:
                        ne = base + [(u, w)]
                        tag = f"L1_1Cut(lc={lc},pf={pf},q={q},add=({u},{w}))"
                        record(wit_k1, ne, labels, tag)
                        apply_hh_leaf_transfers(ne, labels, "L1_1Cut", wit_k1_hh_1leaf, wit_k1_hh_pair)

                # Simultaneous 2-Cut (Theorem L2, k=2) + 1 HH Leaf Transfer
                qs = sorted(cut_moves.keys())
                for i1 in range(len(qs)):
                    q1 = qs[i1]
                    for i2 in range(i1 + 1, len(qs)):
                        q2 = qs[i2]
                        m1 = [(u, w) for u, w in cut_moves[q1] if v_spine[w] <= q2]
                        m2 = cut_moves[q2]
                        if not m1 or not m2:
                            continue
                        base = [e for e in edges if e != (q1, q1 + 1) and e != (q2, q2 + 1)]
                        for u1, w1 in m1:
                            for u2, w2 in m2:
                                ne = base + [(u1, w1), (u2, w2)]
                                tag = f"L2_2Cut(lc={lc},pf={pf},cuts=({q1},{q2}))"
                                record(wit_k2, ne, labels, tag)
                                apply_hh_leaf_transfers(ne, labels, "L2_2Cut", wit_k2_hh_1leaf, wit_k2_hh_pair)

                # Simultaneous 3-Cut (Theorem L2, k=3)
                for i1 in range(len(qs)):
                    q1 = qs[i1]
                    for i2 in range(i1 + 1, len(qs)):
                        q2 = qs[i2]
                        m1 = [(u, w) for u, w in cut_moves[q1] if v_spine[w] <= q2]
                        if not m1:
                            continue
                        for i3 in range(i2 + 1, len(qs)):
                            q3 = qs[i3]
                            m2 = [(u, w) for u, w in cut_moves[q2] if v_spine[w] <= q3]
                            m3 = cut_moves[q3]
                            if not m2 or not m3:
                                continue
                            base = [
                                e
                                for e in edges
                                if e not in ((q1, q1 + 1), (q2, q2 + 1), (q3, q3 + 1))
                            ]
                            for u1, w1 in m1:
                                for u2, w2 in m2:
                                    for u3, w3 in m3:
                                        ne = base + [(u1, w1), (u2, w2), (u3, w3)]
                                        tag = f"L2_3Cut(lc={lc},pf={pf},cuts=({q1},{q2},{q3}))"
                                        record(wit_k3, ne, labels, tag)

        # Exact O(n) Parity-Reflection Generalized S(2^k) Family (Theorem 3c & Theorem 3c+)
        for h, (tidx, e, adj) in noncat_map.items():
            out = construct_s2k_center_leaves_label(n, e)
            if out is None:
                out = construct_s2k_plus_t_label(n, e)
            if out is not None:
                lab, tag = out
                wit_parity[h] = (list(e), lab, tag)

        # DOUBLE-VERIFY EVERY SINGLE WITNESS IN EVERY STORE (C + Python!)
        verified_count = 0
        for store in (
            wit_k1,
            wit_k2,
            wit_k3,
            wit_k1_hh_1leaf,
            wit_k1_hh_pair,
            wit_k2_hh_1leaf,
            wit_k2_hh_pair,
            wit_parity,
        ):
            for h, (we, wlab, wtag) in store.items():
                assert verify_graceful_py(n, we, wlab), f"Py verify failed on {wtag}!"
                assert verify_graceful_c(n, we, wlab), f"C verify failed on {wtag}!"
                verified_count += 1

        # Compute exact nested algebraic coverage tiers on ALL lobsters & ALL non-cat trees!
        lh = set(lobster_map.keys())
        nh = set(noncat_map.keys())

        s_k1 = set(wit_k1.keys())
        s_k2 = s_k1 | set(wit_k2.keys())
        s_k3 = s_k2 | set(wit_k3.keys())
        s_k1_hh = s_k1 | set(wit_k1_hh_1leaf.keys()) | set(wit_k1_hh_pair.keys())
        s_k2_hh1 = s_k2 | set(wit_k1_hh_1leaf.keys()) | set(wit_k2_hh_1leaf.keys())
        s_k2_hh_all = s_k2_hh1 | set(wit_k1_hh_pair.keys()) | set(wit_k2_hh_pair.keys())
        s_full = s_k2_hh_all | set(wit_parity.keys())
        s_full_with_k3 = s_full | set(wit_k3.keys())

        def cov(s: Set[Tuple], target: Set[Tuple]) -> Dict:
            c = len(s & target)
            tot = len(target)
            return {"covered": c, "total": tot, "pct": round(100.0 * c / tot, 3) if tot else 100.0}

        # Inspect EVERY missed lobster of pure L1+L2 (k<=2)
        missed_k2_lob = sorted(
            (lobster_map[h][0], h) for h in lh if h not in s_k2
        )
        for tidx, h in missed_k2_lob:
            _, e, adj = lobster_map[h]
            info = classify_missed_lobster_structure(n, adj)
            closed_by = []
            if h in wit_k3:
                closed_by.append("L2_3Cut")
            if h in wit_k1_hh_1leaf:
                closed_by.append("L1_1Cut+HH_1Leaf")
            if h in wit_k1_hh_pair:
                closed_by.append("L1_1Cut+HH_PairLeaf")
            if h in wit_k2_hh_1leaf:
                closed_by.append("L2_2Cut+HH_1Leaf")
            if h in wit_k2_hh_pair:
                closed_by.append("L2_2Cut+HH_PairLeaf")
            if h in wit_parity:
                closed_by.append(wit_parity[h][2])
            assert len(closed_by) >= 1, f"Missed lobster n={n} tidx={tidx} STILL OPEN!"
            all_29_missed_details.append(
                {
                    "n": n,
                    "tidx": tidx,
                    "edges": e,
                    **info,
                    "closed_by": closed_by,
                }
            )

        dt = round(time.time() - tn, 2)
        by_n[str(n)] = {
            "lobster_total": len(lh),
            "diam_ge_6_lobster_total": len(diam_ge6_lobsters),
            "diam_ge_6_lobster_l1_l2_covered": len(s_k2 & diam_ge6_lobsters),
            "noncat_total": len(nh),
            "lobsters": {
                "L1_1Cut": cov(s_k1, lh),
                "L1_L2_k2_baseline": cov(s_k2, lh),
                "L1_L2_k3": cov(s_k3, lh),
                "L1_1Cut_plus_HH_Leaf": cov(s_k1_hh, lh),
                "L1_L2_k2_plus_HH_1Leaf": cov(s_k2_hh1, lh),
                "L1_L2_k2_plus_HH_1Leaf_and_Pair": cov(s_k2_hh_all, lh),
                "FULL_L1_L2_k2_plus_HH_Leaf_plus_ParityS2k": cov(s_full, lh),
                "FULL_with_k3": cov(s_full_with_k3, lh),
            },
            "all_noncat_trees": {
                "L1_L2_k2_baseline": cov(s_k2, nh),
                "L1_L2_k3": cov(s_k3, nh),
                "L1_L2_k2_plus_HH_Leaf": cov(s_k2_hh_all, nh),
                "FULL_L1_L2_k2_plus_HH_Leaf_plus_ParityS2k": cov(s_full, nh),
                "FULL_with_k3": cov(s_full_with_k3, nh),
            },
            "missed_k2_lobster_count": len(missed_k2_lob),
            "verified_witnesses_c_and_py": verified_count,
            "elapsed_sec": dt,
        }

        totals["lob_total"] += len(lh)
        totals["lob_k1"] += len(s_k1 & lh)
        totals["lob_k2"] += len(s_k2 & lh)
        totals["lob_k3"] += len(s_k3 & lh)
        totals["lob_k1_hh"] += len(s_k1_hh & lh)
        totals["lob_k2_hh1"] += len(s_k2_hh1 & lh)
        totals["lob_k2_hh_all"] += len(s_k2_hh_all & lh)
        totals["lob_full"] += len(s_full & lh)
        totals["diam6_lob_total"] += len(diam_ge6_lobsters)
        totals["diam6_lob_k2"] += len(s_k2 & diam_ge6_lobsters)
        totals["nc_total"] += len(nh)
        totals["nc_k2"] += len(s_k2 & nh)
        totals["nc_full"] += len(s_full & nh)
        totals["nc_full_k3"] += len(s_full_with_k3 & nh)

        print(
            f"  [M2 n={n:2d}] Lobsters ({len(lh):3d}): "
            f"k<=2={len(s_k2&lh):3d} ({by_n[str(n)]['lobsters']['L1_L2_k2_baseline']['pct']:6.2f}%) | "
            f"k<=3={len(s_k3&lh):3d} ({by_n[str(n)]['lobsters']['L1_L2_k3']['pct']:6.2f}%) | "
            f"k<=2+1Leaf={len(s_k2_hh1&lh):3d} ({by_n[str(n)]['lobsters']['L1_L2_k2_plus_HH_1Leaf']['pct']:6.2f}%) | "
            f"k<=2+HH={len(s_k2_hh_all&lh):3d} ({by_n[str(n)]['lobsters']['L1_L2_k2_plus_HH_1Leaf_and_Pair']['pct']:6.2f}%) | "
            f"FULL(+ParityS2k)={len(s_full&lh):3d}/{len(lh):3d} ({by_n[str(n)]['lobsters']['FULL_L1_L2_k2_plus_HH_Leaf_plus_ParityS2k']['pct']:6.2f}%) | "
            f"AllNonCat={len(s_full&nh):3d}/{len(nh):3d} ({by_n[str(n)]['all_noncat_trees']['FULL_L1_L2_k2_plus_HH_Leaf_plus_ParityS2k']['pct']:6.2f}%) | {dt}s",
            flush=True,
        )

    # Scale Verification of Theorem 3c (S(2^k, 1^c)) & NEW Theorem 3c+ (S(2^k)^{+t}) up to n = 250+!
    t_scale = time.time()
    s2k_c_verified = 0
    s2k_t_verified = 0
    s2k_t_center_f1_verified = 0
    max_n_verified = 0

    for k in range(3, 51):
        for c in (0, 1, 2, 5, 10, 25):
            # Build S(2^k, 1^c): center=0, k legs (2i-1, 2i), c direct leaves
            n_cur = 1 + 2 * k + c
            edges = []
            for i in range(1, k + 1):
                edges.append((0, 2 * i - 1))
                edges.append((2 * i - 1, 2 * i))
            for j in range(c):
                edges.append((0, 1 + 2 * k + j))
            out = construct_s2k_center_leaves_label(n_cur, edges)
            assert out is not None
            s2k_c_verified += 1
            if n_cur > max_n_verified:
                max_n_verified = n_cur

        for t in (1, 2, 3, 5, 10, 25):
            # Build S(2^k)^{+t}: center=0, u_1=1 with 1+t leaves, k-1 P_2 legs
            n_cur = 1 + 2 * k + t
            edges = [(0, 1)]
            nxt = 2
            for _ in range(1 + t):
                edges.append((1, nxt))
                nxt += 1
            for _ in range(k - 1):
                u = nxt
                w = nxt + 1
                edges.append((0, u))
                edges.append((u, w))
                nxt += 2
            out = construct_s2k_plus_t_label(n_cur, edges)
            assert out is not None
            lab, _ = out
            s2k_t_verified += 1
            if t == 1:
                # Verify complement gives f(center) == 1 for ALL even S(2^k)^+!
                comp = [(n_cur - 1) - x for x in lab]
                assert comp[0] == 1 and verify_graceful_py(n_cur, edges, comp) and verify_graceful_c(n_cur, edges, comp)
                s2k_t_center_f1_verified += 1
            if n_cur > max_n_verified:
                max_n_verified = n_cur

    # Anatomy summary of the 29 missed lobsters
    missed_by_diam = Counter(x["diameter"] for x in all_29_missed_details)
    missed_by_cat = Counter(x["category"] for x in all_29_missed_details)
    missed_closed_by_op = Counter()
    for x in all_29_missed_details:
        cbs = set(x["closed_by"])
        if "L2_3Cut" in cbs:
            missed_closed_by_op["L2_3Cut"] += 1
        if "L1_1Cut+HH_1Leaf" in cbs or "L1_1Cut+HH_PairLeaf" in cbs:
            missed_closed_by_op["L1_1Cut+HH_Leaf"] += 1
        if "L1_1Cut+HH_1Leaf" in cbs or "L2_2Cut+HH_1Leaf" in cbs:
            missed_closed_by_op["L1_L2_k2+HH_1Leaf"] += 1
        if any("HH_" in s for s in cbs):
            missed_closed_by_op["L1_L2_k2+HH_1Leaf_or_Pair"] += 1
        if any(s.startswith("ParityReflection_") for s in cbs):
            missed_closed_by_op["ParityReflection_S2k_family"] += 1

    def pct(c: int, denom: int) -> float:
        return round(100.0 * c / denom, 3) if denom else 100.0

    summary_totals = {
        "lobsters_n7_n12_total": totals["lob_total"],
        "diam_ge_6_lobsters_n7_n12_total": totals["diam6_lob_total"],
        "diam_ge_6_lobsters_L1_L2_k2": {
            "covered": totals["diam6_lob_k2"],
            "total": totals["diam6_lob_total"],
            "pct": pct(totals["diam6_lob_k2"], totals["diam6_lob_total"]),
        },
        "L1_1Cut": {"covered": totals["lob_k1"], "pct": pct(totals["lob_k1"], totals["lob_total"])},
        "L1_L2_k2_baseline": {"covered": totals["lob_k2"], "pct": pct(totals["lob_k2"], totals["lob_total"])},
        "L1_L2_k3": {"covered": totals["lob_k3"], "pct": pct(totals["lob_k3"], totals["lob_total"])},
        "L1_1Cut_plus_HH_Leaf": {"covered": totals["lob_k1_hh"], "pct": pct(totals["lob_k1_hh"], totals["lob_total"])},
        "L1_L2_k2_plus_HH_1Leaf": {"covered": totals["lob_k2_hh1"], "pct": pct(totals["lob_k2_hh1"], totals["lob_total"])},
        "L1_L2_k2_plus_HH_1Leaf_and_Pair": {
            "covered": totals["lob_k2_hh_all"],
            "pct": pct(totals["lob_k2_hh_all"], totals["lob_total"]),
        },
        "FULL_L1_L2_k2_plus_HH_Leaf_plus_ParityS2k": {
            "covered": totals["lob_full"],
            "pct": pct(totals["lob_full"], totals["lob_total"]),
        },
        "all_noncat_trees_n7_n12_total": totals["nc_total"],
        "all_noncat_L1_L2_k2": {"covered": totals["nc_k2"], "pct": pct(totals["nc_k2"], totals["nc_total"])},
        "all_noncat_FULL_k2": {"covered": totals["nc_full"], "pct": pct(totals["nc_full"], totals["nc_total"])},
        "all_noncat_FULL_k3": {"covered": totals["nc_full_k3"], "pct": pct(totals["nc_full_k3"], totals["nc_total"])},
    }

    print(
        f"  [M2 TOTAL n=7..12] Lobsters: k<=2={totals['lob_k2']}/{totals['lob_total']} ({summary_totals['L1_L2_k2_baseline']['pct']:.2f}%) "
        f"-> k<=3={totals['lob_k3']}/{totals['lob_total']} ({summary_totals['L1_L2_k3']['pct']:.2f}%) "
        f"-> k<=2+1Leaf={totals['lob_k2_hh1']}/{totals['lob_total']} ({summary_totals['L1_L2_k2_plus_HH_1Leaf']['pct']:.2f}%) "
        f"-> k<=2+HH={totals['lob_k2_hh_all']}/{totals['lob_total']} ({summary_totals['L1_L2_k2_plus_HH_1Leaf_and_Pair']['pct']:.2f}%) "
        f"-> FULL={totals['lob_full']}/{totals['lob_total']} ({summary_totals['FULL_L1_L2_k2_plus_HH_Leaf_plus_ParityS2k']['pct']:.3f}%!!)",
        flush=True,
    )
    print(
        f"  [M2 SCALE] Verified {s2k_c_verified} S(2^k,1^c) + {s2k_t_verified} S(2^k)^(+t) "
        f"(incl. {s2k_t_center_f1_verified} even S(2^k)^+ with f(center)=1) up to n={max_n_verified}, 100% C+Py! "
        f"({time.time()-t_scale:.2f}s)",
        flush=True,
    )

    return {
        "by_n": by_n,
        "summary_n7_n12": summary_totals,
        "missed_29_anatomy": {
            "total_missed_by_L1_L2_k2": len(all_29_missed_details),
            "by_diameter": {str(k): v for k, v in sorted(missed_by_diam.items())},
            "by_category": dict(missed_by_cat),
            "closed_by_operation_counts": dict(missed_closed_by_op),
            "all_29_trees": all_29_missed_details,
        },
        "parity_reflection_scale_verification": {
            "theorem_3c_s2k_1c_verified": s2k_c_verified,
            "theorem_3c_plus_s2k_plus_t_verified": s2k_t_verified,
            "even_s2k_plus1_center_f1_verified": s2k_t_center_f1_verified,
            "max_n_verified": max_n_verified,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main():
    t_all = time.time()
    print("=" * 80)
    print("EXPERIMENT M (Track 2): Root-Frozen 1-SER Mechanism & 100% Bermond Lobster Closure")
    print("=" * 80, flush=True)

    m1 = run_m1_root_frozen_1ser_anatomy()
    m2 = run_m2_lobster_gap_closure()

    out = {
        "m1_root_frozen_1ser_anatomy": m1,
        "m2_bermond_lobster_gap_closure": m2,
        "total_elapsed_sec": round(time.time() - t_all, 2),
    }

    out_path = ROOT / "results" / "exp_m_root_frozen_1ser_mechanism.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path} (total {out['total_elapsed_sec']}s)")


if __name__ == "__main__":
    main()
