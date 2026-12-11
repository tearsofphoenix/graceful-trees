r"""
experiments/exp_e_h4_onesided_mdg_closure.py — Route 1:
Closing H4 Inductively via Dual-Host (Frozen-Zero) Dilation, H4-MDG Leaf Attachment,
Anchor-Transport in G_n, and Even-n f(r)=1 Strengthening!

Tests:
  E1. Dual-Host Frozen-Anchor Closure (n = 3..9):
      When B (the recursive tree with root r) acts as the DILATED HOST at cut L_B
      (instead of being shifted into the middle of A!), any g(r) in {0, 1, k-2, k-1}
      AUTOMATICALLY stays in {0, 1} (up to complement) after dilating B by +p!
      Check across ALL (B, r, b) triples (n = 3..9) what % admit an alpha-labeling
      (or delta_alpha <= 1 labeling) with g(r) in {0, 1, k-2, k-1} AND b at:
        - cut-dist 0 (allows attaching a single leaf p=1!)
        - cut-dist <= 1 (allows attaching a pendant P_2!)
        - cut-dist <= 2 (allows attaching a pendant P_3 or K_{1,2}!)
  E2. Exact Frozen-Anchor MDG Leaf-Attachment Closure (n = 3..8):
      Attaching a single leaf w to b in B while strictly preserving f(r) = g(r) in {0, 1}
      is 100% EQUIVALENT to B admitting an MDG labeling (skipping vertex label x0 and
      edge diff d0) with g(r) in {0, 1} AND |g(b) - x0| == d0!
      Test what % of ALL rooted trees + attachment vertices (B, r, b) satisfy this!
  E3. Anchor-Transport in G_n (n = 5..9):
      Given ANY graceful tree (T, f) with f(u) in {0, 1} and ANY neighbor v of u,
      can we reach a graceful labeling of T (isomorphic!) with f'(v) in {0, 1}?
      Even stronger: inside the SER graph G_n, how many SER steps from a labeling of T
      with 0 at u to a labeling of T with {0, 1} at v?
  E4. Even-n Universal f(r)=1 vs Symmetric Double-Broom K_{1,s} - r - K_{1,s}:
      Check K_{1,s} - r - K_{1,s} (order 2s+3) for s = 2, 3, 4, 5 to see if the sole
      non-parity f(r)=1 exception at n=9 (s=3) is an infinite family or isolated to s=3!
      Also test Even-n Rooted-MDG with f(r)=1 (strictly 1, not {0,1}!) for n = 4, 6, 8!
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from conjecture_discovery import find_graceful_with_constraint
from core import (
    alpha_defect,
    bipartition,
    build_adj,
    enumerate_free_trees_c,
    tree_invariants,
    verify_graceful_py,
)
from experiments.exp_a_missing_value_graceful import find_mdg_labeling, verify_mdg
from unified_laws import (
    canonical_labeled_key,
    enumerate_ser_neighbors,
    free_tree_hash,
    rooted_ahu_hash,
    rosa_path_labeled_edges,
)

NUM_WORKERS = min(12, os.cpu_count() or 4)


def is_star(n: int, adj: List[List[int]]) -> bool:
    return any(len(adj[u]) == n - 1 for u in range(n))


# =========================================================================
# E1: Dual-Host Frozen-Anchor Closure (n = 3..9)
#   Given (B, r, b) (r != b), check if B admits an alpha-labeling with:
#     g(r) in {0, 1, k-2, k-1}  (frozen at boundary under dilation of B!)
#     AND cut_dist(b) <= d      (for d = 0, 1, 2)
#   Note: If g(r) in {0, 1} and L_B >= 2, g(r) < L_B so g(r) is UNCHANGED after +p!
#   If g(r) in {k-2, k-1} and k - L_B >= 2, g(r) >= L_B so g'(r) = g(r)+p in {m-1, m},
#   which complements to {0, 1}!
#   If L_B == 1 (only possible for stars!), g(r)=0 still stays 0!
# =========================================================================
def _check_e1_tree(args: Tuple[int, int, List[Tuple[int, int]]]) -> Dict:
    idx, k, edges = args
    adj = build_adj(k, edges)
    col = bipartition(k, adj)
    c0 = sum(1 for c in col if c == 0)
    c1 = k - c0

    # Enumerate alpha-labelings (up to 400 diverse ones, or all for k<=8!) to measure exact coverage
    # Actually for k <= 8, we can find ALL alpha-labelings quickly via targeted pins!
    # Better: directly query per (r, b) orbit!
    # Even faster: enumerate ALL alpha-labelings of B (for k <= 9, alpha-labelings are super sparse & fast!).
    alpha_labs: List[Tuple[List[int], int]] = []
    # Collect alpha-labelings by running a dedicated alpha enumerator (cap 2000)
    order = []
    parent = [-1] * k
    seen = [False] * k
    seen[0] = True
    q = [0]
    for u in q:
        order.append(u)
        for v in sorted(adj[u], key=lambda w: -len(adj[w])):
            if not seen[v]:
                seen[v] = True
                parent[v] = u
                q.append(v)

    # Try both bipartition orientations: color 0 = LOW (L = c0) and color 1 = LOW (L = c1)
    for low_color, L in ((0, c0), (1, c1)):
        labels = [-1] * k
        used_v = [False] * k
        used_d = [False] * k
        cap_hit = [0]

        def bt(pos: int):
            if len(alpha_labs) >= 4000 or cap_hit[0] > 150000:
                return
            cap_hit[0] += 1
            if pos == k:
                alpha_labs.append((list(labels), L))
                return
            u = order[pos]
            p = parent[u]
            in_low = (col[u] == low_color)
            lo_rng = range(0, L) if in_low else range(L, k)
            if p == -1:
                for val in lo_rng:
                    labels[u] = val
                    used_v[val] = True
                    bt(pos + 1)
                    used_v[val] = False
                    labels[u] = -1
            else:
                pv = labels[p]
                for val in lo_rng:
                    if used_v[val]:
                        continue
                    d = abs(val - pv)
                    if used_d[d]:
                        continue
                    labels[u] = val
                    used_v[val] = True
                    used_d[d] = True
                    bt(pos + 1)
                    used_d[d] = False
                    used_v[val] = False
                    labels[u] = -1

        bt(0)

    is_alpha = len(alpha_labs) > 0
    total_pairs = 0
    ok_d0 = 0
    ok_d1 = 0
    ok_d2 = 0
    ok_d0_strict01 = 0

    # Check every ordered pair (r, b) with r != b
    # Precompute for each lab: which r are boundary-safe, and cut_dist of every b
    if is_alpha:
        # Build bitsets or direct lookup
        best_dist = {}
        best_dist_strict = {}
        for lab, L in alpha_labs:
            hi_sz = k - L
            # r is boundary-safe if:
            #   (lab[r] == 0) OR (lab[r] == 1 and L >= 2)
            #   OR (lab[r] == k - 1) OR (lab[r] == k - 2 and hi_sz >= 2)
            safe_r = []
            strict_r = []
            for r in range(k):
                vr = lab[r]
                if vr == 0 or (vr == 1 and L >= 2):
                    safe_r.append(r)
                    strict_r.append(r)
                elif vr == k - 1 or (vr == k - 2 and hi_sz >= 2):
                    safe_r.append(r)
            cd = [L - 1 - lab[b] if lab[b] < L else lab[b] - L for b in range(k)]
            for r in safe_r:
                for b in range(k):
                    if b == r:
                        continue
                    key = (r, b)
                    d = cd[b]
                    if key not in best_dist or d < best_dist[key]:
                        best_dist[key] = d
            for r in strict_r:
                for b in range(k):
                    if b == r:
                        continue
                    key = (r, b)
                    d = cd[b]
                    if key not in best_dist_strict or d < best_dist_strict[key]:
                        best_dist_strict[key] = d

        for r in range(k):
            for b in range(k):
                if r == b:
                    continue
                total_pairs += 1
                d = best_dist.get((r, b), 999)
                if d <= 0:
                    ok_d0 += 1
                if d <= 1:
                    ok_d1 += 1
                if d <= 2:
                    ok_d2 += 1
                if best_dist_strict.get((r, b), 999) <= 0:
                    ok_d0_strict01 += 1
    else:
        total_pairs = k * (k - 1)

    return {
        "is_alpha": is_alpha,
        "total_pairs": total_pairs,
        "ok_d0": ok_d0,
        "ok_d1": ok_d1,
        "ok_d2": ok_d2,
        "ok_d0_strict01": ok_d0_strict01,
    }


def run_e1_dual_host_closure(max_n: int = 9) -> Dict:
    t0 = time.time()
    by_n = {}
    for k in range(3, max_n + 1):
        tk = time.time()
        trees = enumerate_free_trees_c(k)
        tasks = [(i, k, e) for i, e in enumerate(trees)]
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            outs = list(pool.map(_check_e1_tree, tasks))
        alpha_outs = [o for o in outs if o["is_alpha"]]
        tot_all = sum(o["total_pairs"] for o in outs)
        tot_alpha = sum(o["total_pairs"] for o in alpha_outs)
        d0 = sum(o["ok_d0"] for o in alpha_outs)
        d1 = sum(o["ok_d1"] for o in alpha_outs)
        d2 = sum(o["ok_d2"] for o in alpha_outs)

        by_n[str(k)] = {
            "trees": len(trees),
            "alpha_trees": len(alpha_outs),
            "pairs_all": tot_all,
            "pairs_alpha": tot_alpha,
            "d0_of_alpha_pct": round(100.0 * d0 / tot_alpha, 2) if tot_alpha else 0.0,
            "d1_of_alpha_pct": round(100.0 * d1 / tot_alpha, 2) if tot_alpha else 0.0,
            "d2_of_alpha_pct": round(100.0 * d2 / tot_alpha, 2) if tot_alpha else 0.0,
            "d2_of_all_pct": round(100.0 * d2 / tot_all, 2) if tot_all else 0.0,
            "elapsed_sec": round(time.time() - tk, 2),
        }
        print(
            f"  [E1 Dual-Host Frozen-Anchor k={k}] alpha_trees={len(alpha_outs)}/{len(trees)} | "
            f"of alpha pairs: d0={by_n[str(k)]['d0_of_alpha_pct']:5.1f}%, "
            f"d<=1={by_n[str(k)]['d1_of_alpha_pct']:5.1f}%, "
            f"d<=2={by_n[str(k)]['d2_of_alpha_pct']:6.2f}% | {by_n[str(k)]['elapsed_sec']}s",
            flush=True,
        )
    return {"by_n": by_n, "total_sec": round(time.time() - t0, 2)}


# =========================================================================
# E2: Exact Frozen-Anchor MDG Leaf-Attachment Closure (n = 3..9)
#   Given ANY rooted tree (B, r) of order k and ANY attachment vertex b in B:
#   Can we attach a single leaf w to b (forming B' = B + (b, w)) with f(r) in {0, 1}
#   AND f(v) in {0..k} matching an MDG labeling of B (which is AUTOMATICALLY equivalent
#   to B' having f(r) in {0, 1}, of course — wait: the NON-TRIVIAL inductive question is:
#   Does B's EXISTING H4-MDG labeling allow STRICTLY FREEZING f(r)=0 (no switch to 1),
#   OR EVEN STRONGER: given ANY SPECIFIC graceful labeling g of B, does attaching a leaf
#   only work via MDG? Let's test TWO sharp things:
#     (i)  Strict-0 Leaf Closure: given (B, r, b), does B + (b, w) admit f(r) = 0?
#          (Wait: we know f(r)=0 fails on only 5/1842 trees at n=11!)
#     (ii) Strict-H4-MDG-Matched-Hole: given (B, r, b) AND a SPECIFIC target diff d0
#          (needed for Defect-Tolerant D1!), does B admit an MDG labeling with
#          f(r) in {0, 1} AND |f(b) - x0| == d0?!
#          If YES, then attaching leaf w at x0 gives a graceful tree with f(r) in {0, 1}
#          AND edge (b, w) having ANY chosen diff d0!!
# =========================================================================
def _check_e2_tree(args: Tuple[int, int, List[Tuple[int, int]]]) -> Dict:
    idx, k, edges = args
    # Test (ii): for each (r, b) and each d0 in {1..k}, does B' = B + (b, w) admit
    # a graceful labeling with f(r) in {0, 1} AND |f(b) - f(w)| == d0?
    # Note: that is 100% EQUIVALENT to B having an H4-MDG labeling skipping d0 where
    # the hole x0 satisfies |g(b) - x0| == d0!
    n_ext = k + 1
    w = k
    adj = build_adj(k, edges)

    # Deduplicate (r, b) pairs up to small work? For k <= 7, k*k <= 49 is fast!
    total_rb = 0
    rb_exists_some_d0 = 0
    total_rb_d0 = 0
    ok_rb_d0 = 0

    for r in range(k):
        for b in range(k):
            total_rb += 1
            ext_e = list(edges) + [(b, w)]
            # Check if ANY d0 works (equivalent to H4 on B + (b, w))
            # Check how many d0 in {1..k} work!
            any_ok = False
            for d0 in range(1, k + 1):
                total_rb_d0 += 1
                # Pin r in {0, 1} and enforce |f(b) - f(w)| == d0 by checking MDG of B
                # Wait: direct check via MDG of B skipping d0 with hole x0 = g(b) +/- d0!
                # Even faster: pin r in {0, 1}, and in ext_e force edge (b, w) to have diff d0
                # by just solving B' with pinned r and checking? No, write tiny 15-line BT!
                ok = _solve_ext_fixed_leaf_diff(n_ext, ext_e, r, b, w, d0, max_nodes=40000)
                if ok:
                    ok_rb_d0 += 1
                    any_ok = True
            if any_ok:
                rb_exists_some_d0 += 1

    return {
        "total_rb": total_rb,
        "rb_exists_some_d0": rb_exists_some_d0,
        "total_rb_d0": total_rb_d0,
        "ok_rb_d0": ok_rb_d0,
    }


def _solve_ext_fixed_leaf_diff(
    n: int, edges: Sequence[Tuple[int, int]], r: int, b: int, w: int, d0: int, max_nodes: int = 40000
) -> bool:
    """Check if tree (n, edges) admits a graceful labeling with f(r) in {0, 1} AND |f(b) - f(w)| == d0."""
    m = n - 1
    adj = build_adj(n, edges)
    # Order starting at b, then w immediately, then BFS!
    order = [b, w]
    parent = [-1] * n
    parent[w] = b
    seen = [False] * n
    seen[b] = True
    seen[w] = True
    q = [b]
    for u in q:
        for v in sorted(adj[u], key=lambda x: -len(adj[x])):
            if not seen[v]:
                seen[v] = True
                parent[v] = u
                order.append(v)
                q.append(v)

    for r_val in (0, 1):
        labels = [-1] * n
        used_v = [False] * n
        used_d = [False] * n
        nodes = [0]

        def bt(pos: int) -> bool:
            nodes[0] += 1
            if nodes[0] > max_nodes:
                return False
            if pos == n:
                return True
            u = order[pos]
            if pos == 0:
                # u == b
                cands = (r_val,) if b == r else range(n)
                for val in cands:
                    if b != r and val == r_val:
                        continue
                    labels[b] = val
                    used_v[val] = True
                    if bt(1):
                        return True
                    used_v[val] = False
                    labels[b] = -1
                return False
            if pos == 1:
                # u == w, must have |val - labels[b]| == d0!
                bv = labels[b]
                for val in (bv + d0, bv - d0):
                    if 0 <= val < n and not used_v[val]:
                        if (w == r and val != r_val) or (w != r and val == r_val):
                            continue
                        labels[w] = val
                        used_v[val] = True
                        used_d[d0] = True
                        if bt(2):
                            return True
                        used_d[d0] = False
                        used_v[val] = False
                        labels[w] = -1
                return False

            p = parent[u]
            pv = labels[p]
            if u == r:
                d = abs(r_val - pv)
                if d == 0 or used_d[d] or used_v[r_val]:
                    return False
                labels[u] = r_val
                used_v[r_val] = True
                used_d[d] = True
                if bt(pos + 1):
                    return True
                used_d[d] = False
                used_v[r_val] = False
                labels[u] = -1
                return False

            for d in range(m, 0, -1):
                if used_d[d]:
                    continue
                for val in (pv + d, pv - d):
                    if 0 <= val < n and not used_v[val] and val != r_val:
                        labels[u] = val
                        used_v[val] = True
                        used_d[d] = True
                        if bt(pos + 1):
                            return True
                        used_d[d] = False
                        used_v[val] = False
                        labels[u] = -1
            return False

        if bt(0):
            return True
    return False


def run_e2_mdg_leaf_diff_freedom(max_n: int = 7) -> Dict:
    t0 = time.time()
    by_n = {}
    for k in range(3, max_n + 1):
        tk = time.time()
        trees = enumerate_free_trees_c(k)
        tasks = [(i, k, e) for i, e in enumerate(trees)]
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            outs = list(pool.map(_check_e2_tree, tasks))
        tot_rb = sum(o["total_rb"] for o in outs)
        ex_rb = sum(o["rb_exists_some_d0"] for o in outs)
        tot_d0 = sum(o["total_rb_d0"] for o in outs)
        ok_d0 = sum(o["ok_rb_d0"] for o in outs)
        by_n[str(k)] = {
            "trees": len(trees),
            "rb_pairs": tot_rb,
            "rb_exists_pct": round(100.0 * ex_rb / tot_rb, 2),
            "rb_d0_triples": tot_d0,
            "rb_d0_pass_pct": round(100.0 * ok_d0 / tot_d0, 2),
            "elapsed_sec": round(time.time() - tk, 2),
        }
        print(
            f"  [E2 H4-MDG Hole-Match k={k}] (r,b) exists={by_n[str(k)]['rb_exists_pct']}% | "
            f"arbitrary d0 freedom={by_n[str(k)]['rb_d0_pass_pct']:5.1f}% ({ok_d0}/{tot_d0}) | "
            f"{by_n[str(k)]['elapsed_sec']}s",
            flush=True,
        )
    return {"by_n": by_n, "total_sec": round(time.time() - t0, 2)}


# =========================================================================
# E3: Anchor-Transport Distance Inside G_n (n = 5..9)
#   Given ANY unlabeled tree T and two rooted orbits (T, u) and (T, v) where u ~ v (adjacent!),
#   what is the minimum SER distance in G_n between:
#     S(T, u) = {labeled trees isomorphic to (T, u) with label(u) in {0, 1}}
#     S(T, v) = {labeled trees isomorphic to (T, v) with label(v) in {0, 1}}?
#   If max distance across ALL adjacent root pairs is tiny (e.g. 0, 1, or 2!),
#   then H4 anchor transport along edges is a LOCAL O(1)-SER operation!!
# =========================================================================
def run_e3_anchor_transport_in_gn(max_n: int = 9) -> Dict:
    t0 = time.time()
    by_n = {}
    for n in range(5, max_n + 1):
        tn = time.time()
        # Enumerate full G_n (connected for n <= 9!)
        p_edges = rosa_path_labeled_edges(n)
        p_key = canonical_labeled_key(n, p_edges)
        seen = {p_key}
        labeled_trees = [p_edges]
        q = deque([p_edges])
        while q:
            cur = q.popleft()
            for ne, _, _ in enumerate_ser_neighbors(n, cur):
                k = canonical_labeled_key(n, ne)
                if k not in seen:
                    seen.add(k)
                    labeled_trees.append(ne)
                    q.append(ne)

        key_to_idx = {canonical_labeled_key(n, e): i for i, e in enumerate(labeled_trees)}
        N = len(labeled_trees)
        adj_g = [[] for _ in range(N)]
        for i, e in enumerate(labeled_trees):
            nbrs = set()
            for ne, _, _ in enumerate_ser_neighbors(n, e):
                j = key_to_idx[canonical_labeled_key(n, ne)]
                if j != i:
                    nbrs.add(j)
            adj_g[i] = list(nbrs)

        # Group labeled trees by (unlabeled_hash, rooted_hash_of_anchor)
        # Note: a labeled tree has vertex 0, 1, n-2, n-1 as its {0, 1}-anchors (mod complement)!
        m = n - 1
        by_tree = defaultdict(list)
        orbit_states = defaultdict(set)  # (uh, rooted_orbit_hash) -> set of G_n node indices
        for i, e in enumerate(labeled_trees):
            uh = free_tree_hash(n, e)
            by_tree[uh].append(i)
            adj_t = build_adj(n, e)
            for a_v in (0, 1, m - 1, m):
                rh = rooted_ahu_hash(adj_t, a_v)
                orbit_states[(uh, rh)].add(i)

        # For every unlabeled tree and every edge (u, v) in T, compute min SER dist between
        # orbit_states[(uh, rh_u)] and orbit_states[(uh, rh_v)]!
        dist_hist = Counter()
        max_transport_dist = 0
        # Use BFS from each (uh, rh) set!
        for uh, idxs in by_tree.items():
            rep_e = labeled_trees[idxs[0]]
            adj_t = build_adj(n, rep_e)
            # Collect distinct adjacent orbit pairs
            adj_orbits = set()
            for u, v in rep_e:
                ru = rooted_ahu_hash(adj_t, u)
                rv = rooted_ahu_hash(adj_t, v)
                if ru != rv:
                    pair = (ru, rv) if ru < rv else (rv, ru)
                    adj_orbits.add(pair)
            for ru, rv in adj_orbits:
                src = orbit_states[(uh, ru)]
                dst = orbit_states[(uh, rv)]
                if src & dst:
                    d = 0
                else:
                    # Multi-source BFS in G_n
                    vis = {x: 0 for x in src}
                    qq = deque(src)
                    d = -1
                    while qq:
                        cur = qq.popleft()
                        cd = vis[cur]
                        if cur in dst:
                            d = cd
                            break
                        for nxt in adj_g[cur]:
                            if nxt not in vis:
                                vis[nxt] = cd + 1
                                qq.append(nxt)
                dist_hist[d] += 1
                if d > max_transport_dist:
                    max_transport_dist = d

        by_n[str(n)] = {
            "labeled_states": N,
            "adj_orbit_pairs": sum(dist_hist.values()),
            "max_ser_transport_dist": max_transport_dist,
            "dist_histogram": {str(k): v for k, v in sorted(dist_hist.items())},
            "elapsed_sec": round(time.time() - tn, 2),
        }
        print(
            f"  [E3 Anchor-Transport G_{n}] adj_orbit_pairs={by_n[str(n)]['adj_orbit_pairs']:3d} | "
            f"max_SER_dist={max_transport_dist} | hist={dict(sorted(dist_hist.items()))} | "
            f"{by_n[str(n)]['elapsed_sec']}s",
            flush=True,
        )
    return {"by_n": by_n, "total_sec": round(time.time() - t0, 2)}


# =========================================================================
# E4: Double-Broom K_{1,s} - r - K_{1,s} Test & Even-n Strict f(r)=1 MDG!
# =========================================================================
def run_e4_even_f1_mdg_and_double_broom() -> Dict:
    t0 = time.time()
    # 1) Test K_{1,s} - r - K_{1,s} (order n = 2s + 3, center r = 0, neighbors 1 and 2 each with s leaves)
    broom_res = {}
    for s in range(2, 7):
        n = 2 * s + 3
        edges = [(0, 1), (0, 2)]
        nxt = 3
        for _ in range(s):
            edges.append((1, nxt))
            nxt += 1
        for _ in range(s):
            edges.append((2, nxt))
            nxt += 1
        ok1 = find_graceful_with_constraint(n, edges, pinned={0: 1}, max_nodes=800000) is not None
        ok0 = find_graceful_with_constraint(n, edges, pinned={0: 0}, max_nodes=400000) is not None
        broom_res[f"s={s}_n={n}"] = {"f_r_eq_1": ok1, "f_r_eq_0": ok0}
        print(f"  [E4 Double-Broom K_{{1,{s}}}-r-K_{{1,{s}}} (n={n:2d})] f(r)=1: {ok1} | f(r)=0: {ok0}", flush=True)

    # 2) Test Even-n Strict f(r)=1 MDG (n = 4, 6, 8) across ALL non-star rooted trees & ALL d0!
    even_mdg_f1 = {}
    for n in (4, 6, 8):
        trees = enumerate_free_trees_c(n)
        tot = 0
        fails = 0
        fail_ex = []
        for e in trees:
            adj = build_adj(n, e)
            if is_star(n, adj):
                continue
            seen = set()
            for r in range(n):
                oh = rooted_ahu_hash(adj, r)
                if oh in seen:
                    continue
                seen.add(oh)
                for d0 in range(1, n):
                    tot += 1
                    ok = find_mdg_labeling(n, e, d0, pinned={r: 1}, max_nodes=120000) is not None
                    if not ok:
                        ok = find_mdg_labeling(n, e, d0, pinned={r: 1}, max_nodes=600000) is not None
                    if not ok:
                        fails += 1
                        if len(fail_ex) < 3:
                            fail_ex.append({"root": r, "d0": d0, "edges": e})
        even_mdg_f1[str(n)] = {
            "nonstar_rd0_triples": tot,
            "fails": fails,
            "pass_pct": round(100.0 * (tot - fails) / tot, 2) if tot else 100.0,
            "fail_examples": fail_ex,
        }
        print(
            f"  [E4 Even-n Strict f(r)=1 MDG n={n}] triples={tot:4d} | fails={fails} ({even_mdg_f1[str(n)]['pass_pct']}%)",
            flush=True,
        )

    return {
        "double_broom_f1": broom_res,
        "even_n_strict_f1_mdg": even_mdg_f1,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main():
    print("=" * 72)
    print("EXPERIMENT E (Route 1): H4 Frozen-Anchor Closure, MDG Freedom & Anchor Transport")
    print("=" * 72, flush=True)

    res = {}
    res["e1_dual_host_frozen_anchor"] = run_e1_dual_host_closure(max_n=9)
    res["e2_mdg_leaf_diff_freedom"] = run_e2_mdg_leaf_diff_freedom(max_n=7)
    res["e3_anchor_transport_gn"] = run_e3_anchor_transport_in_gn(max_n=9)
    res["e4_even_f1_mdg_and_double_broom"] = run_e4_even_f1_mdg_and_double_broom()

    out_path = ROOT / "results" / "exp_e_h4_onesided_mdg_closure.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
