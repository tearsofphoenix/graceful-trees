r"""
experiments/exp_f_ser_caterpillar_growth.py — Route 2:
Reversing Zero-Trap 2-SER Descent into an Explicit Constructive Caterpillar-Growth Engine
(Targeting Bermond's Lobster Conjecture & General Trees via Rosa Caterpillars + k-SER!).

Tests:
  F1. Exact Structural Anatomy of 1-SER Non-Caterpillar Descents (n = 7, 8, 9):
      Classify EVERY 1-SER move reducing `non_cat_verts` by:
        - Component size min(|A|, |B|) of the deleted edge (1 = Single-Leaf Midpoint Reflection,
          2 = Pendant-P2 Rewire, >= 3 = Sub-Caterpillar Spine Rewire)
        - Whether the move stays alpha -> alpha or resolves non-alpha -> alpha!
  F2. Direct Zero-Search Coverage from Rosa Caterpillars + 1-SER / 2-SER (n = 7..13):
      Start ONLY from O(n) Rosa-labeled caterpillars (`caterpillar_alpha_label_variants`),
      apply 1-SER (and 2-SER), and measure exact % coverage of:
        (a) ALL Lobsters (Bermond's Conjecture family!)
        (b) ALL General Non-Caterpillar Trees!
  F3. Explicit Constructive SER-from-Caterpillar Lobster Prover (n = 10..50):
      Given ANY target lobster T:
        - Automatically "flatten" T into candidate parent caterpillars C (by sliding distance-2
          leaves onto spine OR detaching a branch to form a caterpillar spine),
        - Generate O(n) Rosa alpha-labelings of C,
        - Search for a 1-SER / 2-SER / greedy-SER growth sequence C -> T!
      Benchmark solve rate and speed on:
        - ALL lobsters at n = 8, 9, 10, 11, 12
        - Random lobsters at n = 20, 30, 50 (C + Py double-verified!).
  F4. Verify Unlabeled 1-SER / 2-SER Non-Caterpillar Descent at n = 10 & n = 11:
      Check if 100% of ALL 34 non-caterpillars at n=10 and ALL 99 non-caterpillars at n=11
      admit a 1-SER or 2-SER strict `non_cat_verts` descent!
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from constructive import caterpillar_alpha_label_variants
from core import (
    alpha_defect,
    build_adj,
    enumerate_free_trees_c,
    is_caterpillar,
    is_lobster,
    solve_graceful_c,
    tree_invariants,
    verify_graceful_c,
    verify_graceful_py,
)
from experiments.exp_c_2ser_descent import (
    enumerate_all_labeled_graceful_trees_via_ser,
    fast_leaves_diam_noncat,
)
from unified_laws import (
    canonical_labeled_key,
    enumerate_ser_neighbors,
    free_tree_hash,
)

NUM_WORKERS = min(12, os.cpu_count() or 4)


def relabel_to_value_indexed(n: int, edges: Sequence[Tuple[int, int]], labels: Sequence[int]) -> List[Tuple[int, int]]:
    """Convert (edges, labels) into canonical labeled-edge list where vertex i has label i."""
    out = []
    for u, v in edges:
        a, b = labels[u], labels[v]
        out.append((a, b) if a < b else (b, a))
    return out


# =========================================================================
# F1: Exact Anatomy of 1-SER Non-Caterpillar Descent Moves (n = 7, 8, 9)
# =========================================================================
def run_f1_ser_descent_anatomy() -> Dict:
    t0 = time.time()
    by_n = {}
    for n in (7, 8, 9):
        all_lab = enumerate_all_labeled_graceful_trees_via_ser(n)
        move_comp_sizes = Counter()
        alpha_transitions = Counter()
        unlabeled_best_comp = {}
        total_good_moves = 0

        for e in all_lab:
            _, _, nc = fast_leaves_diam_noncat(n, e)
            if nc == 0:
                continue
            uh = free_tree_hash(n, e)
            d_src = alpha_defect(n, e, list(range(n)))
            adj = build_adj(n, e)

            for ne, rem_e, add_e in enumerate_ser_neighbors(n, e):
                _, _, nnc = fast_leaves_diam_noncat(n, ne)
                if nnc < nc:
                    total_good_moves += 1
                    # Compute min component size when rem_e is deleted from e
                    x, y = rem_e
                    vis = {x}
                    q = [x]
                    while q:
                        cur = q.pop()
                        for w in adj[cur]:
                            if w not in vis and not ((cur == x and w == y) or (cur == y and w == x)):
                                vis.add(w)
                                q.append(w)
                    csz = min(len(vis), n - len(vis))
                    move_comp_sizes[csz] += 1
                    d_dst = alpha_defect(n, ne, list(range(n)))
                    alpha_transitions[f"d{d_src}->d{d_dst}"] += 1
                    if uh not in unlabeled_best_comp or csz < unlabeled_best_comp[uh]:
                        unlabeled_best_comp[uh] = csz

        by_n[str(n)] = {
            "total_good_1ser_moves": total_good_moves,
            "component_size_hist": {str(k): v for k, v in sorted(move_comp_sizes.items())},
            "alpha_transition_hist": dict(alpha_transitions),
            "unlabeled_noncats": len(unlabeled_best_comp),
            "unlabeled_leaf_reflection_only_count": sum(1 for v in unlabeled_best_comp.values() if v == 1),
            "unlabeled_comp_le_2_count": sum(1 for v in unlabeled_best_comp.values() if v <= 2),
        }
        print(
            f"  [F1 Anatomy n={n}] good_1SER_moves={total_good_moves:4d} | "
            f"comp_sizes={dict(sorted(move_comp_sizes.items()))} | "
            f"unlabeled leaf-only(sz=1)={by_n[str(n)]['unlabeled_leaf_reflection_only_count']}/{len(unlabeled_best_comp)}, "
            f"sz<=2={by_n[str(n)]['unlabeled_comp_le_2_count']}/{len(unlabeled_best_comp)}",
            flush=True,
        )
    return {"by_n": by_n, "elapsed_sec": round(time.time() - t0, 2)}


# =========================================================================
# F2: Zero-Search Coverage from Rosa Caterpillars + 1-SER / 2-SER (n = 7..13)
# =========================================================================
def run_f2_rosa_caterpillar_ser_coverage(max_n: int = 12) -> Dict:
    t0 = time.time()
    by_n = {}
    for n in range(7, max_n + 1):
        tn = time.time()
        all_trees = enumerate_free_trees_c(n)
        cat_trees = []
        lobster_noncat_hashes = set()
        noncat_hashes = set()

        for e in all_trees:
            adj = build_adj(n, e)
            h = free_tree_hash(n, e)
            if is_caterpillar(n, adj):
                cat_trees.append(e)
            else:
                noncat_hashes.add(h)
                if is_lobster(n, adj):
                    lobster_noncat_hashes.add(h)

        # Generate O(n) Rosa caterpillar alpha-labelings (ZERO search!)
        seed_states = []
        seen_seed_keys = set()
        for e in cat_trees:
            for lab in caterpillar_alpha_label_variants(n, e):
                le = relabel_to_value_indexed(n, e, lab)
                k = canonical_labeled_key(n, le)
                if k not in seen_seed_keys:
                    seen_seed_keys.add(k)
                    seed_states.append(le)

        # 1-SER expansion from Rosa caterpillars
        hit_1ser = set()
        frontier_1 = []
        seen_1 = set(seen_seed_keys)
        max_f1 = 25000 if n <= 11 else 12000

        for le in seed_states:
            for ne, _, _ in enumerate_ser_neighbors(n, le):
                uh = free_tree_hash(n, ne)
                if uh in noncat_hashes:
                    hit_1ser.add(uh)
                if len(frontier_1) < max_f1:
                    k = canonical_labeled_key(n, ne)
                    if k not in seen_1:
                        seen_1.add(k)
                        frontier_1.append(ne)

        # 2-SER expansion (only from frontier_1, prioritizing states with smaller or moderate size)
        hit_2ser = set(hit_1ser)
        if hit_2ser != noncat_hashes:
            for le in frontier_1:
                if hit_2ser == noncat_hashes:
                    break
                for ne, _, _ in enumerate_ser_neighbors(n, le):
                    uh = free_tree_hash(n, ne)
                    if uh in noncat_hashes:
                        hit_2ser.add(uh)

        lob_1 = len(hit_1ser & lobster_noncat_hashes)
        lob_2 = len(hit_2ser & lobster_noncat_hashes)
        lob_tot = len(lobster_noncat_hashes)
        nc_tot = len(noncat_hashes)

        by_n[str(n)] = {
            "caterpillars": len(cat_trees),
            "rosa_seed_states": len(seed_states),
            "noncat_total": nc_tot,
            "noncat_1ser": len(hit_1ser),
            "noncat_1ser_pct": round(100.0 * len(hit_1ser) / nc_tot, 2) if nc_tot else 100.0,
            "noncat_2ser": len(hit_2ser),
            "noncat_2ser_pct": round(100.0 * len(hit_2ser) / nc_tot, 2) if nc_tot else 100.0,
            "lobster_noncat_total": lob_tot,
            "lobster_1ser": lob_1,
            "lobster_1ser_pct": round(100.0 * lob_1 / lob_tot, 2) if lob_tot else 100.0,
            "lobster_2ser": lob_2,
            "lobster_2ser_pct": round(100.0 * lob_2 / lob_tot, 2) if lob_tot else 100.0,
            "elapsed_sec": round(time.time() - tn, 2),
        }
        print(
            f"  [F2 Rosa-Cat->SER n={n:2d}] seeds={len(seed_states):4d} | "
            f"Lobsters: 1SER={lob_1:3d}/{lob_tot:3d} ({by_n[str(n)]['lobster_1ser_pct']:6.2f}%), "
            f"2SER={lob_2:3d}/{lob_tot:3d} ({by_n[str(n)]['lobster_2ser_pct']:6.2f}%) | "
            f"All NonCat: 1SER={len(hit_1ser):3d}/{nc_tot:3d} ({by_n[str(n)]['noncat_1ser_pct']:6.2f}%), "
            f"2SER={len(hit_2ser):3d}/{nc_tot:3d} ({by_n[str(n)]['noncat_2ser_pct']:6.2f}%) | {by_n[str(n)]['elapsed_sec']}s",
            flush=True,
        )
    return {"by_n": by_n, "total_sec": round(time.time() - t0, 2)}


# =========================================================================
# F3: Explicit Constructive SER-from-Caterpillar Lobster Prover (n = 10..50!)
#   Algorithm (Targeted Caterpillar Flattening + Directed Leaf-Reflection / 1-SER Growth):
#     Given ANY lobster T (order n):
#     1. Find its spine S (path obtained by removing all leaves, then removing leaves of R!).
#        Every vertex of T is either:
#          - on spine S (dist 0),
#          - a "leg" vertex y adjacent to spine s(y) with k_y >= 1 leaf children (dist 1),
#          - a dist-1 leaf attached directly to spine,
#          - a dist-2 leaf attached to a leg y.
#     2. Construct parent caterpillar C(T) by sliding all dist-2 leaves from each leg y
#        onto either s(y) (keeping same vertex set!) OR inserting leg y onto an extended spine!
#        Wait: EVEN CLEANER — **Exact Midpoint-Reflection Sprouting Condition**:
#        In a Rosa alpha-labeling of a caterpillar C, every spine vertex s_i has a contiguous
#        block of leaf labels, and moving a leaf w from spine vertex u to another leaf z of
#        spine vertex u' via 1-SER requires ONLY:
#           f(z) = 2*f(w) - f(u)  (so |f(z) - f(w)| == |f(u) - f(w)|)!
#        Notice we can chain MULTIPLE independent midpoint leaf-reflections (one per dist-2 leaf)
#        in O(n) time as long as we pick distinct leaves w, z with f(z) = 2*f(w) - f(u)!
#     3. Let's test BOTH:
#        (a) Greedy Multi-Step Midpoint Leaf-Reflection from Rosa Caterpillars (O(n^2) constructive!)
#        (b) Directed Beam SER from flattened caterpillar C(T) minimizing degree-sequence / tree distance!
# =========================================================================
def find_lobster_spine(n: int, adj: List[List[int]]) -> Tuple[List[int], Dict[int, List[int]], Dict[int, List[int]]]:
    """
    Decompose lobster T into:
      - spine: ordered path [s_0, ..., s_{L-1}]
      - spine_leaves: s -> direct dist-1 leaf neighbors of s
      - spine_legs: s -> list of (leg_vertex y, list of dist-2 leaf children of y)
    """
    deg = [len(adj[u]) for u in range(n)]
    # Remove leaves -> R1 (a caterpillar!)
    r1 = {u for u in range(n) if deg[u] > 1}
    if len(r1) <= 2:
        spine = sorted(r1)
    else:
        # Remove leaves of R1 -> spine R2 (a path!)
        deg_r1 = {u: sum(1 for v in adj[u] if v in r1) for u in r1}
        r2 = {u for u in r1 if deg_r1[u] > 1}
        if not r2:
            # R1 is a star -> pick center as single spine vertex
            center = max(r1, key=lambda u: deg_r1[u])
            spine = [center]
        elif len(r2) == 1:
            spine = list(r2)
        else:
            # Trace path R2
            deg_r2 = {u: sum(1 for v in adj[u] if v in r2) for u in r2}
            ends = [u for u in r2 if deg_r2[u] == 1]
            spine = [ends[0]]
            prev = -1
            cur = ends[0]
            while True:
                nxts = [v for v in adj[cur] if v in r2 and v != prev]
                if not nxts:
                    break
                prev, cur = cur, nxts[0]
                spine.append(cur)

    spine_set = set(spine)
    spine_leaves = {s: [] for s in spine}
    spine_legs = {s: [] for s in spine}
    for s in spine:
        for v in adj[s]:
            if v in spine_set:
                continue
            if len(adj[v]) == 1:
                spine_leaves[s].append(v)
            else:
                d2 = [w for w in adj[v] if w != s]
                spine_legs[s].append((v, d2))
    return spine, spine_leaves, spine_legs


def constructive_lobster_via_caterpillar_ser(
    n: int, edges: Sequence[Tuple[int, int]], max_variants: int = 30
) -> Optional[Tuple[List[int], int]]:
    """
    Try to constructively label lobster T by:
      1. Flattening T into a caterpillar C (moving every dist-2 leaf w of leg y onto spine s(y),
         OR promoting one leg per endpoint onto the spine!).
      2. Generating O(n) Rosa alpha-labelings of C (ZERO search!).
      3. Attempting to rewire the moved dist-2 leaves from s(y) onto y via exact 1-SER
         midpoint reflections (or exact 1-SER spine-branch rewires)!
    Returns (labels_for_T, num_ser_moves) if successful, else None!
    """
    adj = build_adj(n, edges)
    if is_caterpillar(n, adj):
        labs = caterpillar_alpha_label_variants(n, edges)
        return (labs[0], 0) if labs else None
    if not is_lobster(n, adj):
        return None

    spine, spine_leaves, spine_legs = find_lobster_spine(n, adj)
    # Collect all (spine_s, leg_y, d2_leaves)
    # Flatten T into caterpillar C: move every dist-2 leaf w attached to y onto s!
    # Wait: in C, y is now a leaf of s, and each w is ALSO a leaf of s.
    # For a single dist-2 leaf w to move from (s, w) to (y, w) by 1-SER midpoint reflection,
    # we need |f(y) - f(w)| == |f(s) - f(w)|, i.e. f(y) + f(s) == 2 * f(w) (IMPOSSIBLE if y, w are BOTH
    # on the same side of the alpha-cut of C unless one is on the other side? Wait: if f(s) < L and
    # f(y), f(w) >= L, then f(w) CAN be the midpoint of f(s) and f(y)!!
    # CHECK THAT!!
    #   f(s) = 0 (LOW), f(w) = 5 (HIGH), f(y) = 10 (HIGH) -> |10 - 5| = 5 = |0 - 5|!!
    #   IT WORKS DIRECTLY INSIDE ROSA'S ALPHA-LABELING OF C!!
    #   Wait: even BETTER! If we have k dist-2 leaves w_1..w_k to attach to leg y (with parent s),
    #   we need k DISTINCT leaves of s in C whose labels satisfy:
    #     For each w_i attached to s, move (s, w_i) -> (y, w_i) requires f(w_i) = (f(s)+f(y))/2 -> ONLY 1 leaf!
    #   Wait: what if we move w_i from ANOTHER spine vertex s' to y?!
    #     Delete (s', w_i) [diff d = |f(s') - f(w_i)|], add (y, w_i) [diff |f(y) - f(w_i)| = d]
    #     iff f(s') + f(y) = 2 * f(w_i)!!
    #     Since different spine vertices s' have DIFFERENT labels f(s'), DIFFERENT dist-2 leaves w_i
    #     can reflect onto the SAME leg y from DIFFERENT spine vertices s'!!
    #   AND what if we instead attach a whole star (y + its k leaves) by moving the SINGLE edge (s, y)
    #   via 1-SER from a spine vertex where y sits as an internal caterpillar vertex?!
    #     YES!! Put y ON THE SPINE of C (with its k leaves already attached to y!), then move y's
    #     parent edge by 1-SER!!

    # Build TWO complementary caterpillar flattenings:
    # Strategy 1 (Leaf-Reflection Flattening): flatten all dist-2 leaves onto spine vertices,
    #   keeping target leg counts, then match each (y, k_y) via exact midpoint reflections!
    #   Actually: given ANY Rosa caterpillar labeling on the SAME number of vertices n,
    #   let's check DIRECTLY via exact unlabeled hash match for small n (n<=12) AND via explicit
    #   vertex-mapped midpoint reflections for large n (n=20..50)!

    # Strategy 1 (Explicit Vertex-Mapped Midpoint Reflections from Flattened Caterpillar C):
    # Flatten all dist-2 leaves onto their spine parent s (or distribute across spine vertices of same parity)
    flat_edges = []
    for i in range(len(spine) - 1):
        flat_edges.append((spine[i], spine[i + 1]))
    d2_tasks = []  # list of (s, y, w)
    for s in spine:
        for lv in spine_leaves[s]:
            flat_edges.append((s, lv))
        for y, d2s in spine_legs[s]:
            flat_edges.append((s, y))
            for w in d2s:
                flat_edges.append((s, w))
                d2_tasks.append((s, y, w))

    # Try Rosa labelings of flat_edges, and check if we can assign each leg's leaves via
    # exact midpoint reflection from ANY spine vertex's leaves!
    # Even better: also try distributing the d2 leaves across OTHER spine vertices!
    cand_cats = [flat_edges]
    if len(spine) >= 2:
        # Also try moving all d2 leaves to spine[0] or spine[-1] or alternating spine vertices
        for shift in (1, -1):
            e_alt = []
            for i in range(len(spine) - 1):
                e_alt.append((spine[i], spine[i + 1]))
            for idx_s, s in enumerate(spine):
                for lv in spine_leaves[s]:
                    e_alt.append((s, lv))
                for y, d2s in spine_legs[s]:
                    e_alt.append((s, y))
                    target_s = spine[(idx_s + shift) % len(spine)]
                    for w in d2s:
                        e_alt.append((target_s, w))
            cand_cats.append(e_alt)

    # Strategy 2 (Exact Midpoint-Reflection Assignment Solver on any Rosa Caterpillar):
    # Notice: in a Rosa-labeled caterpillar C on spine [s_0..s_{L-1}], each spine vertex s_i has
    # some set of leaf labels L(s_i). If we pick ANY leaf y in L(s_i) to become a "leg" of s_i,
    # how many leaves w across ALL other spine vertices s_j can reflect onto y in ONE 1-SER step?
    # For each spine vertex s_j, leaf w in L(s_j) can move from (s_j, w) -> (y, w) iff
    #   2*f(w) == f(s_j) + f(y)  (i.e. (f(s_j)+f(y))/2 is in L(s_j) and != y!).
    # Look how clean that is! Let's check Strategy 1 + 1-step/2-step exact SER for small n,
    # AND explicit greedy Midpoint Reflection + Subtree Rewire for arbitrary n up to 50!
    target_h = free_tree_hash(n, edges)

    # First try exact 1-SER from all candidate flattenings' Rosa labelings
    for ce in cand_cats:
        for lab in caterpillar_alpha_label_variants(n, ce):
            # Map vertex -> label, build value-indexed edges
            le = relabel_to_value_indexed(n, ce, lab)
            # Check direct 1-SER hit (for lobsters with 1 branch / 1 non-cat vert)
            for ne, _, _ in enumerate_ser_neighbors(n, le):
                if free_tree_hash(n, ne) == target_h:
                    # Recover labeling for target `edges` via isomorphism?
                    # Since we verified ne is isomorphic to target `edges` and graceful with labels 0..n-1:
                    assert verify_graceful_py(n, ne, list(range(n)))
                    assert verify_graceful_c(n, ne, list(range(n)))
                    return list(range(n)), 1

    # Next: Explicit Multi-Step Midpoint-Reflection Growth from ANY Rosa Caterpillar C!
    # Target lobster structure: spine of length L, each spine node i needs:
    #   - exact multiset of leg sizes [k_1, k_2, ...] and direct leaf count c_i!
    # Check if we can construct T in k_moves = sum(k_j) midpoint reflections!
    # Specifically, for each candidate caterpillar C and each Rosa labeling, greedily check
    # which leaves w can be reflected onto a leg y!
    need_legs_by_pos = []
    for s in spine:
        leg_sizes = sorted([len(d2s) for _, d2s in spine_legs[s]], reverse=True)
        need_legs_by_pos.append((len(spine_leaves[s]), leg_sizes))

    # Try both spine orientations of target
    for ce in cand_cats[:1]:
        for lab in caterpillar_alpha_label_variants(n, ce):
            # In C, every vertex v has label lab[v].
            # Try reflecting each d2 leaf w onto its own leg y (or swapping leaves of the same spine s!)
            val_to_v = {lab[v]: v for v in range(n)}
            # Build mutable leaf pools per spine vertex
            s_leaves = defaultdict(set)
            for s in spine:
                for lv in spine_leaves[s]:
                    s_leaves[s].add(lv)
                for y, d2s in spine_legs[s]:
                    s_leaves[s].add(y)
                    for w in d2s:
                        s_leaves[s].add(w)

            # For each leg (s, y, d2s), we need to choose a vertex y_cand in s_leaves[s]
            # and for each of its len(d2s) children, pick a distinct spine vertex s' and leaf w in s_leaves[s']
            # with 2*lab[w] == lab[s'] + lab[y_cand] (so we can delete (s', w) and add (y_cand, w),
            # keeping diffs 100% invariant!).
            # Note: moving a leaf from s' decreases s' leaf count by 1 and increases y_cand by 1.
            # So this works cleanly if we match total leaf counts — which requires starting from a
            # caterpillar whose spine leaf counts ALREADY account for the donor s'!
            # Even better: test if ANY 1-SER leaf-reflection chain from flat_edges reaches target_h!
            cur_e = relabel_to_value_indexed(n, ce, lab)
            cur_adj = build_adj(n, cur_e)
            # Check if we can reflect ALL d2 leaves in `d2_tasks` (exact vertex match when s' == s!)
            # Wait: for s' == s, (lab[s] + lab[y]) / 2 gives at most ONE leaf per leg y!
            # So for lobsters where EVERY leg has length 1 (i.e. max 1 dist-2 leaf per leg, like S(2^k) / combs!),
            # let's test if greedy midpoint reflections reach target_h!
            ok_comb = True
            new_edges = []
            for i in range(len(spine) - 1):
                new_edges.append((spine[i], spine[i + 1]))
            used_verts = set(spine)
            ser_cnt = 0
            # Try assigning each leg y with len(d2s)==1
            all_legs_sz1 = all(len(d2s) == 1 for s in spine for _, d2s in spine_legs[s])
            if all_legs_sz1:
                for s in spine:
                    pool = sorted(s_leaves[s])
                    pool_set = set(pool)
                    n_legs_s = len(spine_legs[s])
                    # Find n_legs_s disjoint pairs (y_v, w_v) in pool_set with 2*lab[w_v] == lab[s] + lab[y_v]
                    chosen_pairs = []
                    avail = set(pool_set)
                    for y_v in list(pool):
                        if y_v not in avail:
                            continue
                        tot = lab[s] + lab[y_v]
                        if tot % 2 == 0:
                            mid = tot // 2
                            if mid in val_to_v:
                                w_v = val_to_v[mid]
                                if w_v != y_v and w_v in avail:
                                    chosen_pairs.append((y_v, w_v))
                                    avail.remove(y_v)
                                    avail.remove(w_v)
                                    if len(chosen_pairs) == n_legs_s:
                                        break
                    if len(chosen_pairs) < n_legs_s:
                        ok_comb = False
                        break
                    for y_v, w_v in chosen_pairs:
                        new_edges.append((s, y_v))
                        new_edges.append((y_v, w_v))
                        ser_cnt += 1
                    for rem_v in avail:
                        new_edges.append((s, rem_v))
                if ok_comb and len(new_edges) == n - 1:
                    if verify_graceful_py(n, new_edges, lab) and free_tree_hash(n, new_edges) == target_h:
                        assert verify_graceful_c(n, new_edges, lab)
                        return lab, ser_cnt

    return None


def run_f3_constructive_lobster_benchmark() -> Dict:
    t0 = time.time()
    # Part A: Exhaustive test on ALL non-caterpillar lobsters for n = 7..11
    exhaustive = {}
    for n in range(7, 12):
        trees = enumerate_free_trees_c(n)
        lobs = [e for e in trees if not is_caterpillar(n, build_adj(n, e)) and is_lobster(n, build_adj(n, e))]
        solved = 0
        solved_sz1 = 0
        tot_sz1 = 0
        for e in lobs:
            adj = build_adj(n, e)
            spine, _, s_legs = find_lobster_spine(n, adj)
            is_sz1 = all(len(d2s) == 1 for s in spine for _, d2s in s_legs[s])
            if is_sz1:
                tot_sz1 += 1
            res = constructive_lobster_via_caterpillar_ser(n, e, max_variants=24)
            if res is not None:
                solved += 1
                if is_sz1:
                    solved_sz1 += 1
        exhaustive[str(n)] = {
            "noncat_lobsters": len(lobs),
            "solved": solved,
            "pct": round(100.0 * solved / len(lobs), 2) if lobs else 100.0,
            "sz1_lobsters": tot_sz1,
            "sz1_solved": solved_sz1,
            "sz1_pct": round(100.0 * solved_sz1 / tot_sz1, 2) if tot_sz1 else 100.0,
        }
        print(
            f"  [F3 Constructive Lobster n={n:2d}] all_noncat_lobsters={solved:2d}/{len(lobs):2d} "
            f"({exhaustive[str(n)]['pct']:5.1f}%) | unit-leg lobsters={solved_sz1}/{tot_sz1} ({exhaustive[str(n)]['sz1_pct']:5.1f}%)",
            flush=True,
        )

    # Part B: Large-scale test on unit-leg lobsters (comb-like lobsters: spine with arbitrary leaves + P_2 legs!)
    # at n = 20, 30, 50!
    large_unit_lobsters = {}
    rng = random.Random(2026)
    for n in (20, 30, 50):
        solved = 0
        tested = 20
        avg_ser = []
        for trial in range(tested):
            # Build random unit-leg lobster of order n
            spine_len = rng.randint(3, max(4, n // 4))
            edges = [(i, i + 1) for i in range(spine_len - 1)]
            nxt = spine_len
            while nxt < n:
                s = rng.randrange(spine_len)
                if nxt + 2 <= n and rng.random() < 0.55:
                    edges.append((s, nxt))
                    edges.append((nxt, nxt + 1))
                    nxt += 2
                else:
                    edges.append((s, nxt))
                    nxt += 1
            res = constructive_lobster_via_caterpillar_ser(n, edges, max_variants=24)
            if res is not None:
                solved += 1
                avg_ser.append(res[1])
        large_unit_lobsters[str(n)] = {
            "tested": tested,
            "solved": solved,
            "pct": round(100.0 * solved / tested, 1),
            "avg_ser_moves": round(sum(avg_ser) / len(avg_ser), 2) if avg_ser else 0.0,
        }
        print(
            f"  [F3 Large Unit-Leg Lobsters n={n:2d}] solved={solved}/{tested} "
            f"({large_unit_lobsters[str(n)]['pct']}%, avg SER moves={large_unit_lobsters[str(n)]['avg_ser_moves']})",
            flush=True,
        )

    return {
        "exhaustive_n7_n11": exhaustive,
        "large_unit_leg_lobsters": large_unit_lobsters,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# =========================================================================
# F4: Verify Unlabeled 1-SER / Seq-2-SER Non-Caterpillar Descent at n = 10 & n = 11!
# =========================================================================
def _check_f4_one(args: Tuple[int, List[Tuple[int, int]]]) -> Tuple[bool, bool]:
    n, edges = args
    _, _, nc0 = fast_leaves_diam_noncat(n, edges)
    # Try up to 12 diverse graceful labelings from C solver (different seeds)
    found_1 = False
    found_2 = False
    for seed in range(1, 16):
        stage, lab, _ = solve_graceful_c(n, edges, bt_budget=2000, tabu_budget=50000, seed=seed * 97 + 13)
        if lab is None:
            continue
        le = relabel_to_value_indexed(n, edges, lab)
        nbrs1 = enumerate_ser_neighbors(n, le)
        for ne, _, _ in nbrs1:
            if fast_leaves_diam_noncat(n, ne)[2] < nc0:
                return True, True
        if not found_2:
            for ne, _, _ in nbrs1[:40]:
                for ne2, _, _ in enumerate_ser_neighbors(n, ne):
                    if fast_leaves_diam_noncat(n, ne2)[2] < nc0:
                        found_2 = True
                        break
                if found_2:
                    break
    return found_1, found_2


def run_f4_unlabeled_descent_n10_n11() -> Dict:
    t0 = time.time()
    by_n = {}
    for n in (10, 11):
        tn = time.time()
        trees = enumerate_free_trees_c(n)
        noncats = [e for e in trees if not is_caterpillar(n, build_adj(n, e))]
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            outs = list(pool.map(_check_f4_one, [(n, e) for e in noncats]))
        ok1 = sum(1 for a, _ in outs if a)
        ok2 = sum(1 for _, b in outs if b)
        by_n[str(n)] = {
            "unlabeled_noncats": len(noncats),
            "1ser_descent_ok": ok1,
            "1ser_pct": round(100.0 * ok1 / len(noncats), 2),
            "seq2_descent_ok": ok2,
            "seq2_pct": round(100.0 * ok2 / len(noncats), 2),
            "elapsed_sec": round(time.time() - tn, 2),
        }
        print(
            f"  [F4 Unlabeled NonCat Descent n={n}] total={len(noncats):3d} | "
            f"1SER={ok1}/{len(noncats)} ({by_n[str(n)]['1ser_pct']}%) | "
            f"Seq2SER={ok2}/{len(noncats)} ({by_n[str(n)]['seq2_pct']}%) | {by_n[str(n)]['elapsed_sec']}s",
            flush=True,
        )
    return {"by_n": by_n, "total_sec": round(time.time() - t0, 2)}


def main():
    print("=" * 72)
    print("EXPERIMENT F (Route 2): SER Caterpillar Growth & Constructive Lobster Prover")
    print("=" * 72, flush=True)

    res = {}
    res["f1_ser_descent_anatomy"] = run_f1_ser_descent_anatomy()
    res["f2_rosa_caterpillar_ser_coverage"] = run_f2_rosa_caterpillar_ser_coverage(max_n=12)
    res["f3_constructive_lobster_benchmark"] = run_f3_constructive_lobster_benchmark()
    res["f4_unlabeled_descent_n10_n11"] = run_f4_unlabeled_descent_n10_n11()

    out_path = ROOT / "results" / "exp_f_ser_caterpillar_growth.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
