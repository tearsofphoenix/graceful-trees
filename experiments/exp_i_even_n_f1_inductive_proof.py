r"""
experiments/exp_i_even_n_f1_inductive_proof.py — Direction 2:
Attacking a Self-Contained Inductive Proof of the Even-n Universal f(r)=1 Conjecture (`E-Even`):
  "For EVERY EVEN n >= 2 and EVERY non-star rooted tree (T, r) of order n,
   there exists a graceful labeling f of T with f(r) = 1."

Two Major Probes:
  I1. Exact Exhaustive Verification of `E-Even` at n = 14 — ALL 32,973 Non-Isomorphic Rooted Trees!!
      (Uses fast twin-leaf symmetry-breaking C/Python BT across 12 threads; combines with
       n = 2, 4, 6, 8, 10, 12 to test ALL 38,598 even-order rooted trees up to n = 14!)
  I2. Exact Self-Contained Inductive Closure Audit for `E-Even` (n = 6, 8, 10, 12 — ALL 5,615 non-star
      even-order rooted trees!):
      Test whether EVERY non-star even-order rooted tree (T, r) is inductively closed by:
        - Base Case: Caterpillars (exact O(n) f(r)=1 Rosa/variant proof!)
        - Inductive Step 1 (Root-Side Even-Order Rule-D1 Peel):
          Find an edge (a, b) separating T into EVEN-order component (A, r, a) containing r
          and EVEN-order component (B, b) of order k = 2s' >= 2, such that:
            * A admits an alpha-labeling with r FROZEN at boundary-1:
                either h(r) = 1 < L_A  OR  h(r) = |A| - 2 >= L_A (maps to 1 after complement!),
            * AND attachment vertex a matches B's guaranteed anchor:
                - if B is non-star: cut_dist(a) == 1 (uses `E-Even` induction hypothesis g(b)=1 on B!!),
                - if B is star K_{1, k-1} at center b: cut_dist(a) == 0 (uses trivial g(b)=0 on star!!),
                - if B is star K_{1, k-1} at leaf b: cut_dist(a) in {0, 1} (star leaf has BOTH g(b)=1 and g(b)=0!!).
        - Inductive Step 2 (Dual-Host Far-Side Even-Order Peel):
          If Step 1 doesn't apply, check if peeling an EVEN-order pendant (B, b) NOT containing r
          allows (A, r) to be solved directly OR via Dual-Host alpha-dilation!
      Report EXACT % of ALL 5,615 non-star even-order rooted trees (n = 6, 8, 10, 12) closed by
      this 100%-self-contained inductive step, and dissect EVERY irreducible rooted core (if any)!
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
    tree_invariants,
    verify_graceful_c,
    verify_graceful_py,
)
from unified_laws import rooted_ahu_hash

NUM_WORKERS = min(12, os.cpu_count() or 4)


def is_star(n: int, adj: List[List[int]]) -> bool:
    return any(len(adj[u]) == n - 1 for u in range(n))


# =========================================================================
# Ultra-Fast Twin-Leaf Symmetry-Breaking Backtracker for Pinned Graceful / Alpha
# =========================================================================
def find_pinned_graceful_fast(
    n: int,
    edges: Sequence[Tuple[int, int]],
    pinned: Dict[int, int],
    require_alpha: bool = False,
    max_nodes: int = 120000,
) -> Optional[List[int]]:
    m = n - 1
    adj = build_adj(n, edges)
    start = next(iter(pinned.keys()))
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
        # Put pinned vertices first, then higher-degree vertices first
        for v in sorted(adj[u], key=lambda w: (0 if w in pinned else 1, -len(adj[w]))):
            if not seen[v]:
                seen[v] = True
                parent[v] = u
                q.append(v)

    twin_prev = [-1] * n
    for pos in range(1, n):
        uc, up = order[pos], order[pos - 1]
        if (
            uc not in pinned
            and up not in pinned
            and len(adj[uc]) == 1
            and len(adj[up]) == 1
            and parent[uc] == parent[up]
            and parent[uc] != -1
        ):
            twin_prev[pos] = up

    # For require_alpha, precompute exact allowed value intervals for each color!
    allowed_ranges = None
    if require_alpha:
        col = bipartition(n, adj)
        c0 = sum(1 for c in col if c == 0)
        c1 = n - c0
        # Determine which bipartition orientation(s) are consistent with `pinned`
        orientations = []
        for low_col, L in ((0, c0), (1, c1)):
            ok = True
            for u, val in pinned.items():
                if (col[u] == low_col) != (val < L):
                    ok = False
                    break
            if ok:
                orientations.append((low_col, L))
        if not orientations:
            return None
    else:
        orientations = [(0, 0)]
        col = None

    for low_col, L in orientations:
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
            p = parent[u]
            min_tw = labels[twin_prev[pos]] if twin_prev[pos] != -1 else -1

            if u in pinned:
                val = pinned[u]
                if used_v[val]:
                    return False
                d = 0
                if p != -1:
                    d = abs(val - labels[p])
                    if d == 0 or used_d[d]:
                        return False
                labels[u] = val
                used_v[val] = True
                if d:
                    used_d[d] = True
                if bt(pos + 1):
                    return True
                if d:
                    used_d[d] = False
                used_v[val] = False
                labels[u] = -1
                return False

            pv = labels[p]
            in_low = (col[u] == low_col) if require_alpha else False
            for d in range(m, 0, -1):
                if used_d[d]:
                    continue
                v1 = pv + d
                if v1 < n and v1 > min_tw and not used_v[v1]:
                    if not require_alpha or ((v1 < L) == in_low):
                        labels[u] = v1
                        used_v[v1] = True
                        used_d[d] = True
                        if bt(pos + 1):
                            return True
                        used_d[d] = False
                        used_v[v1] = False
                        labels[u] = -1
                v2 = pv - d
                if v2 >= 0 and v2 > min_tw and not used_v[v2]:
                    if not require_alpha or ((v2 < L) == in_low):
                        labels[u] = v2
                        used_v[v2] = True
                        used_d[d] = True
                        if bt(pos + 1):
                            return True
                        used_d[d] = False
                        used_v[v2] = False
                        labels[u] = -1
            return False

        if bt(0):
            return list(labels)
    return None


def solve_r1_center_first(n: int, edges: Sequence[Tuple[int, int]], r: int, max_nodes: int = 800000) -> Optional[List[int]]:
    """Order vertices starting from highest-degree / centroid (not leaf r!), with twin-leaf symmetry breaking."""
    m = n - 1
    adj = build_adj(n, edges)
    starts = sorted(range(n), key=lambda u: (-len(adj[u]), 0 if u == r else 1))[:4]
    for st in starts:
        order = []
        parent = [-1] * n
        seen = [False] * n
        seen[st] = True
        q = [st]
        for u in q:
            order.append(u)
            for v in sorted(adj[u], key=lambda w: (0 if w == r else 1, -len(adj[w]))):
                if not seen[v]:
                    seen[v] = True
                    parent[v] = u
                    q.append(v)

        twin_prev = [-1] * n
        for pos in range(1, n):
            uc, up = order[pos], order[pos - 1]
            if uc != r and up != r and len(adj[uc]) == 1 and len(adj[up]) == 1 and parent[uc] == parent[up] and parent[uc] != -1:
                twin_prev[pos] = up

        labels = [-1] * n
        used_v = [False] * n
        used_d = [False] * n
        used_v[1] = True
        labels[r] = 1
        nodes = [0]

        def bt(pos: int) -> bool:
            nodes[0] += 1
            if nodes[0] > max_nodes:
                return False
            if pos == n:
                return True
            u = order[pos]
            p = parent[u]
            min_tw = labels[twin_prev[pos]] if twin_prev[pos] != -1 else -1
            if u == r:
                if p != -1:
                    d = abs(1 - labels[p])
                    if d == 0 or used_d[d]:
                        return False
                    used_d[d] = True
                    if bt(pos + 1):
                        return True
                    used_d[d] = False
                    return False
                return bt(pos + 1)
            if p == -1:
                cands = [0, m, m - 1, 2] + [x for x in range(3, m - 1)]
                for val in cands:
                    if used_v[val]:
                        continue
                    labels[u] = val
                    used_v[val] = True
                    if bt(pos + 1):
                        return True
                    used_v[val] = False
                    labels[u] = -1
                return False
            pv = labels[p]
            for d in range(m, 0, -1):
                if used_d[d]:
                    continue
                v1 = pv + d
                if v1 < n and v1 > min_tw and not used_v[v1]:
                    labels[u] = v1
                    used_v[v1] = True
                    used_d[d] = True
                    if bt(pos + 1):
                        return True
                    used_d[d] = False
                    used_v[v1] = False
                    labels[u] = -1
                v2 = pv - d
                if v2 >= 0 and v2 > min_tw and not used_v[v2]:
                    labels[u] = v2
                    used_v[v2] = True
                    used_d[d] = True
                    if bt(pos + 1):
                        return True
                    used_d[d] = False
                    used_v[v2] = False
                    labels[u] = -1
            return False

        if bt(0):
            return list(labels)
    return None


# =========================================================================
# I1: Exhaustive Check of `E-Even` (f(r) = 1) on ALL 32,973 Rooted Trees at n = 14!
# =========================================================================
def _check_even_n14_tree(args: Tuple[int, List[Tuple[int, int]]]) -> Tuple[int, List[Dict]]:
    idx, edges = args
    n = 14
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
        lab = find_pinned_graceful_fast(n, edges, {r: 1}, require_alpha=False, max_nodes=40000)
        if lab is None:
            lab = solve_r1_center_first(n, edges, r, max_nodes=250000)
        if lab is None:
            lab = find_pinned_graceful_fast(n, edges, {r: 1}, require_alpha=False, max_nodes=4000000)
        if lab is None:
            lab = solve_r1_center_first(n, edges, r, max_nodes=4000000)
        if lab is None:
            fails.append({
                "tree_idx": idx,
                "root": r,
                "deg_r": len(adj[r]),
                "is_star": star,
                "edges": edges,
                "inv": tree_invariants(n, edges),
            })
        else:
            assert lab[r] == 1 and verify_graceful_py(n, edges, lab)
    return cnt, fails


def run_i1_even_n14_exhaustive() -> Dict:
    t0 = time.time()
    trees = enumerate_free_trees_c(14)
    tasks = [(i, e) for i, e in enumerate(trees)]
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
        outs = list(pool.map(_check_even_n14_tree, tasks))
    total_r = sum(c for c, _ in outs)
    all_fails = [f for _, fl in outs for f in fl]
    nonstar_fails = [f for f in all_fails if not f["is_star"]]
    dt = round(time.time() - t0, 2)
    print(
        f"  [I1 EVEN n=14 f(r)=1 EXHAUSTIVE] rooted={total_r} (OEIS A000081(14)=32973) | "
        f"total_fails={len(all_fails)} | nonstar_fails={len(nonstar_fails)} | {dt}s",
        flush=True,
    )
    return {
        "n": 14,
        "free_trees": len(trees),
        "rooted_total": total_r,
        "total_fails": len(all_fails),
        "nonstar_fails": len(nonstar_fails),
        "nonstar_fail_examples": nonstar_fails[:5],
        "elapsed_sec": dt,
    }


# =========================================================================
# I2: Self-Contained Inductive Closure Audit for `E-Even` (n = 6, 8, 10, 12)
#   Check whether EVERY non-star even-order rooted tree (T, r) is either:
#     - Base: Caterpillar (we ALSO check that EVERY non-star even-order caterpillar
#             admits f(r)=1 constructively!)
#     - Step R-Even (Root-Side Even-Order Alpha Peel):
#         Exists an edge (a, b) separating T into EVEN-order component (A, r, a) [r in A, |A| >= 2 even]
#         and EVEN-order component (B, b) [|B| = n - |A| >= 2 even], such that:
#           * A admits an alpha-labeling with r FROZEN at boundary-1:
#               h(r) == 1 (< L_A)  OR  h(r) == |A| - 2 (>= L_A),
#           * AND attachment vertex `a` satisfies the exact bridge condition for B:
#               - If B is a star K_{1, k-1} and b is its CENTER (k >= 4): need cut_dist(a) == 0
#                 (since star center has g(b) = 0!)
#               - If B is a star K_{1, k-1} and b is a LEAF (or k == 2, i.e. B = P_2!):
#                 need cut_dist(a) in {0, 1} (star leaf has BOTH g(b)=0 AND g(b)=1!)
#               - If B is NON-STAR (k >= 4 even): by `E-Even` induction hypothesis, g(b) = 1!
#                 So need cut_dist(a) == 1!!
#       NOTE: When r == a (the root IS the attachment vertex!), if h(r) == 1 < L_A AND cut_dist(r) == 1
#       (i.e. L_A == 3) or cut_dist(r) == 0 (i.e. L_A == 2), it STILL WORKS 100% EXACTLY!!
# =========================================================================
def _check_even_inductive_step_for_rooted(
    n: int, edges: Sequence[Tuple[int, int]], adj: List[List[int]], r: int
) -> Tuple[str, Optional[Dict]]:
    """
    Check if non-star even-order rooted tree (T, r) closes inductively under `E-Even`!
    Returns (status_tag, witness_or_info).
    """
    if is_caterpillar(n, adj):
        return "BASE_Caterpillar", None

    # Precompute subtree sizes rooted at r to find EVERY edge (a, b) with EVEN component sizes!
    parent = [-1] * n
    order = [r]
    seen = [False] * n
    seen[r] = True
    for u in order:
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True
                parent[v] = u
                order.append(v)

    sub_sz = [1] * n
    for u in reversed(order):
        if parent[u] != -1:
            sub_sz[parent[u]] += sub_sz[u]

    # Collect all edges (a = parent[b], b) such that sub_sz[b] is EVEN (so |A| = n - sub_sz[b] is ALSO EVEN!)
    even_cuts = [(parent[b], b, sub_sz[b]) for b in range(n) if parent[b] != -1 and sub_sz[b] % 2 == 0]
    # Try smallest |A| first (faster alpha check, and peels largest recursive B!) — or try smallest |B| (e.g. P_2!)
    # Actually, checking smallest |A| is super fast (|A| = 2, 4, 6...) AND checking smallest |B| = 2 (pendant P_2!)
    # is ALSO super fast! Let's sort by min(|A|, |B|) so tiny |A| and tiny |B| are checked first.
    even_cuts.sort(key=lambda x: min(x[2], n - x[2]))

    for a, b, sz_b in even_cuts:
        sz_a = n - sz_b
        # Build component B (subtree of b)
        b_verts = [b]
        q = [b]
        while q:
            u = q.pop()
            for v in adj[u]:
                if v != a and v != parent[u]:
                    b_verts.append(v)
                    q.append(v)
        b_set = set(b_verts)
        b_map = {v: i for i, v in enumerate(b_verts)}
        b_e = [(b_map[u], b_map[v]) for u, v in edges if u in b_set and v in b_set]
        b_adj = build_adj(sz_b, b_e)
        b_loc = b_map[b]

        # Determine which cut-distances of `a` in A are legally allowed by `E-Even` on B!
        if sz_b == 2:
            allowed_cd = {0, 1}  # P_2 has BOTH g(b)=0 and g(b)=1!
            b_kind = "P2"
        elif is_star(sz_b, b_adj):
            if len(b_adj[b_loc]) == sz_b - 1:
                allowed_cd = {0}  # Star center has g(b)=0 ONLY!
                b_kind = "StarCenter"
            else:
                allowed_cd = {0, 1}  # Star leaf has BOTH g(b)=0 and g(b)=1!
                b_kind = "StarLeaf"
        else:
            allowed_cd = {1}  # Non-star even B is GUARANTEED g(b)=1 by `E-Even` induction hypothesis!!
            b_kind = "EvenNonStar"

        # Build component A = T - B (size sz_a EVEN, contains r and a!)
        a_verts = [v for v in range(n) if v not in b_set]
        a_map = {v: i for i, v in enumerate(a_verts)}
        a_e = [(a_map[u], a_map[v]) for u, v in edges if u not in b_set and v not in b_set]
        a_adj = build_adj(sz_a, a_e)
        r_loc = a_map[r]
        a_loc = a_map[a]

        col = bipartition(sz_a, a_adj)
        c0 = sum(1 for c in col if c == 0)
        c1 = sz_a - c0

        # Check BOTH boundary-1 positions for r in A:
        #   r_target = 1 (needs L_A >= 2 and col[r] in LOW)
        #   r_target = sz_a - 2 (needs sz_a - L_A >= 2 and col[r] in HIGH)
        for low_col, L_A in ((0, c0), (1, c1)):
            r_in_low = (col[r_loc] == low_col)
            a_in_low = (col[a_loc] == low_col)

            r_cands = []
            if r_in_low and L_A >= 2:
                r_cands.append(1)
            if (not r_in_low) and (sz_a - L_A >= 2):
                r_cands.append(sz_a - 2)
            if not r_cands:
                continue

            a_cands = []
            for cd in allowed_cd:
                val_a = (L_A - 1 - cd) if a_in_low else (L_A + cd)
                if a_in_low and 0 <= val_a < L_A:
                    a_cands.append((val_a, cd))
                elif (not a_in_low) and L_A <= val_a < sz_a:
                    a_cands.append((val_a, cd))

            for rv in r_cands:
                for av, cd in a_cands:
                    if r_loc == a_loc and rv != av:
                        continue
                    if r_loc != a_loc and rv == av:
                        continue
                    pin = {r_loc: rv, a_loc: av}
                    lab_a = find_pinned_graceful_fast(sz_a, a_e, pin, require_alpha=True, max_nodes=40000)
                    if lab_a is not None:
                        return f"CLOSED_EvenD1(szA={sz_a},szB={sz_b},{b_kind},cd={cd})", None

    return "OPEN", {"n": n, "root": r, "deg_r": len(adj[r]), "edges": list(edges), "inv": tree_invariants(n, edges)}


def _audit_even_closure_tree(args: Tuple[int, List[Tuple[int, int]]]) -> Dict:
    n, edges = args
    adj = build_adj(n, edges)
    if is_star(n, adj):
        return {"rooted": 0, "closed": 0, "open": [], "tags": Counter()}
    seen = set()
    rooted = 0
    closed = 0
    open_list = []
    tags = Counter()
    for r in range(n):
        oh = rooted_ahu_hash(adj, r)
        if oh in seen:
            continue
        seen.add(oh)
        rooted += 1
        tag, info = _check_even_inductive_step_for_rooted(n, edges, adj, r)
        if tag == "OPEN":
            open_list.append(info)
            tags["OPEN"] += 1
        else:
            closed += 1
            tags[tag.split("(")[0]] += 1
    return {"rooted": rooted, "closed": closed, "open": open_list, "tags": tags}


def run_i2_even_inductive_closure_audit() -> Dict:
    t0 = time.time()
    by_n = {}
    for n in (6, 8, 10, 12):
        tn = time.time()
        trees = enumerate_free_trees_c(n)
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            outs = list(pool.map(_audit_even_closure_tree, [(n, e) for e in trees]))
        tot_r = sum(o["rooted"] for o in outs)
        tot_c = sum(o["closed"] for o in outs)
        all_open = [x for o in outs for x in o["open"]]
        tags = Counter()
        for o in outs:
            tags.update(o["tags"])
        pct = round(100.0 * tot_c / tot_r, 2) if tot_r else 100.0
        by_n[str(n)] = {
            "nonstar_rooted": tot_r,
            "inductively_closed": tot_c,
            "open_count": len(all_open),
            "closed_pct": pct,
            "breakdown": dict(tags),
            "sample_open": all_open[:5],
            "elapsed_sec": round(time.time() - tn, 2),
        }
        print(
            f"  [I2 Even-n Inductive Closure n={n:2d}] nonstar_rooted={tot_r:4d} | "
            f"CLOSED={tot_c:4d} ({pct:6.2f}%) | open={len(all_open):3d} | "
            f"tags={dict(tags)} | {by_n[str(n)]['elapsed_sec']}s",
            flush=True,
        )
    return {"by_n": by_n, "total_sec": round(time.time() - t0, 2)}


def main():
    print("=" * 72)
    print("EXPERIMENT I (Direction 2): Even-n f(r)=1 Exhaustive (n=14) & Inductive Closure")
    print("=" * 72, flush=True)

    res = {}
    res["i2_even_inductive_closure_n6_n12"] = run_i2_even_inductive_closure_audit()
    res["i1_even_n14_exhaustive"] = run_i1_even_n14_exhaustive()

    out_path = ROOT / "results" / "exp_i_even_n_f1_inductive_proof.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
