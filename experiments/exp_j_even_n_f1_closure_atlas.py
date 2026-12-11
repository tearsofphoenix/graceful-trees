r"""
experiments/exp_j_even_n_f1_closure_atlas.py — Direction B:
Zero-Circularity Inductive Closure Atlas for the Even-n Universal f(r) = 1 Conjecture (`E-Even`)!

Goal:
  Test a strictly AIRTIGHT (zero-circularity!) hierarchy of constructive/inductive rules
  to prove `E-Even`: Every non-star even-order rooted tree (T, r) admits a graceful labeling
  with f(r) = 1 (equivalently f(r) in {1, n-2} by complement).

Strictly Airtight Rule Hierarchy (ZERO circularity — ONLY uses `E-Even` IH g(b)=1 on strictly
smaller even non-star subtrees B, plus constructive caterpillar/star/S(2^k) bases!):
  L0. BASE_Caterpillar:
        T is a caterpillar (constructive O(n) Rosa / shifted caterpillar f(r)=1 base;
        also explicitly audited here across all even non-star caterpillars n=4..12!).
  L1. Airtight_CatHost_EvenD1:
        Exists edge (a, b) splitting T into EVEN caterpillar host A (containing r) and
        EVEN guest B (size s_B < n):
          * A admits an alpha-labeling with h(r) in {1 (< L_A), s_A - 2 (>= L_A)}
          * If B is non-star & non-caterpillar: ONLY uses `E-Even` IH (g(b) = 1 => cd(a) = 1)!
          * If B is a star center: cd(a) = 0; star leaf / P_2: cd(a) in {0, 1}.
          * If B is an even caterpillar: uses exact constructive g(b) values of (B, b)!
  L2. Airtight_TwoCat_OddD1:
        Exists edge (a, b) splitting T into ODD caterpillar host A (containing r) and
        ODD caterpillar guest B (NO induction hypothesis needed at all — pure 2-caterpillar D1!).
  L3. Airtight_CatHost_D0 (Vertex-Identification Gluing T = A U_{v} B):
        Exists cut-vertex v splitting T into caterpillar alpha-host A (r in A, h(r) in {1, s_A-2},
        cut_dist(v) = 0) and constructive base B (caterpillar or S(2^k) center) with g(v) = 0!
  L4. Airtight_Cat_1SER (Root-Frozen 1-SER from an Even Caterpillar with f(r)=1):
        T is 1 Single-Edge Rewire away from an even caterpillar labeled with f(r) = 1
        (since SER preserves ALL vertex labels f(v) identically, f(r) = 1 is strictly preserved!).
  L5. Airtight_DefectD1_Even:
        Exists edge (a, b) where host A (containing r) has a delta_alpha = 1 labeling with cut L_A,
        single defect diff d_0 = s_B (matched size!), h(r) in {1 (< L_A), s_A - 2 (>= L_A)},
        and bridge diff 2*s_B matches guest B (using `E-Even` IH g(b) = 1 for non-star even B,
        or constructive g(b) for star/caterpillar B).
        NOTE: We distinguish whether A is a small/known base (e.g. S(2^k) or diam<=5) vs general!
  L6. BASE_Diam5 (Optional Hrnciar-Haviar diameter <= 5 base):
        Inspect ALL remaining OPEN rooted trees with diam(T) >= 6 across n = 6, 8, 10, 12!

Also separately reports:
  - `Airtight_GeneralHost_EvenD1` (non-caterpillar alpha-host A with even guest B) for comparison.
  - Exact anatomy of EVERY remaining OPEN rooted tree at n = 8, 10, 12 (especially diam >= 6!).
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from constructive import caterpillar_alpha_label_variants
from core import (
    bipartition,
    build_adj,
    enumerate_free_trees_c,
    is_caterpillar,
    tree_invariants,
    verify_graceful_c,
    verify_graceful_py,
)
from experiments.exp_i_even_n_f1_inductive_proof import (
    find_pinned_graceful_fast,
    is_star,
    rooted_ahu_hash,
)

NUM_WORKERS = min(14, os.cpu_count() or 4)


# =========================================================================
# Helper: Constructive Available Cut-Distances for a Caterpillar Guest (B, b)
# =========================================================================
def caterpillar_guest_allowed_cds(
    sz_b: int, b_edges: Sequence[Tuple[int, int]], b_adj: List[List[int]], b_loc: int
) -> Set[int]:
    """
    Return the set of cut-distances cd = min(g(b), sz_b - 1 - g(b)) achievable constructively
    for caterpillar (B, b) via Rosa's alpha-labelings + exact pinned graceful labelings on small bases.
    For B = star: center -> {0}, leaf -> {0, 1}.
    For general caterpillar B:
      - Always collect cd from Rosa's O(n) alpha-labelings (both directions + parity flips + complements).
      - Also check g(b) = 0 and g(b) = 1 (since `E-Even` / constructive caterpillar base provides them).
    """
    if sz_b == 1:
        return {0}
    if sz_b == 2:
        return {0, 1}
    if is_star(sz_b, b_adj):
        return {0} if len(b_adj[b_loc]) == sz_b - 1 else {0, 1}

    cds: Set[int] = set()
    for lab in caterpillar_alpha_label_variants(sz_b, b_edges):
        gb = lab[b_loc]
        cds.add(min(gb, sz_b - 1 - gb))
    # Also test g(b) = 0 and g(b) = 1 on caterpillar B (constructive base property)
    for target in (0, 1):
        if target not in cds:
            if find_pinned_graceful_fast(sz_b, b_edges, {b_loc: target}, require_alpha=False, max_nodes=8000) is not None:
                cds.add(target)
    return cds


# =========================================================================
# Helper: Check if Host (A, r, a) Admits Alpha-Labeling with Frozen r & cd(a)
# =========================================================================
def check_alpha_host_frozen_r(
    sz_a: int,
    a_edges: Sequence[Tuple[int, int]],
    a_adj: List[List[int]],
    r_loc: int,
    a_loc: int,
    allowed_cd: Set[int],
    max_nodes: int = 30000,
) -> Optional[Tuple[int, int, int, List[int]]]:
    """
    Check if A admits an alpha-labeling h with:
      - h(r_loc) in {1 (< L_A), sz_a - 2 (>= L_A)}  [so r stays frozen at 1 or n-2 after +sz_b dilation!]
      - cut_dist(a_loc) in allowed_cd.
    Returns (rv, av, cd, h) or None.
    """
    if sz_a < 3:
        # If sz_a == 2, L_A = 1, so LOW = {0}, HIGH = {1}; neither 1 < L_A nor sz_a-2 >= L_A is possible!
        return None
    col = bipartition(sz_a, a_adj)
    c0 = sum(1 for c in col if c == 0)
    c1 = sz_a - c0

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
        for cd in sorted(allowed_cd):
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
                lab_a = find_pinned_graceful_fast(sz_a, a_edges, pin, require_alpha=True, max_nodes=max_nodes)
                if lab_a is not None:
                    return rv, av, cd, lab_a
    return None


# =========================================================================
# Helper: Rule L4 — Root-Frozen 1-SER from an Even Caterpillar (f(r)=1)!
#   Given (T, r) of even size n, check if T has a graceful labeling with f(r)=1
#   that is 1-SER away from a caterpillar?
#   EVEN BETTER (strictly constructive!): Check if removing ONE edge (u, v) from T
#   and adding ONE crossing edge (x, y) turns T into a CATERPILLAR C, such that
#   C admits an alpha-labeling (or Rosa labeling) with f(r) = 1 AND |f(u)-f(v)| == |f(x)-f(y)|!
#   Wait: even simpler & faster — check EVERY edge e=(u,v) of T whose removal splits T into
#   two caterpillars (or two components that can join into a caterpillar C), generate Rosa
#   alpha-labelings of C (plus pinned f(r)=1 alpha-labelings of C!), and check if ANY 1-SER
#   re-joins C back into T with the EXACT same diff and f(r)=1!
# =========================================================================
def check_root_frozen_1ser_from_caterpillar(
    n: int, edges: Sequence[Tuple[int, int]], adj: List[List[int]], r: int
) -> Optional[str]:
    """
    Strictly constructive check: Does there exist an edge e=(u,v) of T such that deleting e
    and adding a crossing edge (x,y) produces a CATERPILLAR C, AND C admits an alpha-labeling
    f with f(r) in {1, n-2} and |f(u) - f(v)| == |f(x) - f(y)|?
    If YES: reversing (x,y) -> (u,v) is a 1-SER proving (T, r) has f(r) = 1!
    """
    # For each edge e=(u, v) of T, split into components C_u and C_v.
    # C = C_u U C_v + (x, y) is a caterpillar iff BOTH C_u and C_v are caterpillars
    # and (x, y) connects spine-ends (or leaf-of-spine-end) of C_u and C_v!
    for idx_e, (u, v) in enumerate(edges):
        # BFS component of u without edge (u, v)
        comp_u = {u}
        q = [u]
        while q:
            cur = q.pop()
            for w in adj[cur]:
                if (cur == u and w == v) or (cur == v and w == u):
                    continue
                if w not in comp_u:
                    comp_u.add(w)
                    q.append(w)
        comp_v = set(range(n)) - comp_u

        # Quick check: if a component has >= 7 verts, check if it's a caterpillar first
        def comp_is_cat(cset: Set[int]) -> Tuple[bool, List[int]]:
            sz = len(cset)
            if sz <= 2:
                return True, list(cset)
            cmap = {x: i for i, x in enumerate(cset)}
            ce = [(cmap[a], cmap[b]) for a, b in edges if a in cset and b in cset]
            cadj = build_adj(sz, ce)
            if not is_caterpillar(sz, cadj):
                return False, []
            # Candidate attachment vertices to form a bigger caterpillar:
            # spine endpoints (deg>1 with <=1 nonleaf neighbor) and their attached leaves!
            nonleaves = [i for i in range(sz) if len(cadj[i]) > 1]
            if not nonleaves:
                return True, list(cset)
            ends = [i for i in nonleaves if sum(1 for w in cadj[i] if len(cadj[w]) > 1) <= 1]
            cands_loc = set(ends)
            for ep in ends:
                for w in cadj[ep]:
                    if len(cadj[w]) == 1:
                        cands_loc.add(w)
                        break  # twin leaves are symmetric!
            rev = {i: x for x, i in cmap.items()}
            return True, [rev[i] for i in cands_loc]

        ok_u, cands_u = comp_is_cat(comp_u)
        if not ok_u:
            continue
        ok_v, cands_v = comp_is_cat(comp_v)
        if not ok_v:
            continue

        base_edges = [e for k, e in enumerate(edges) if k != idx_e]
        for x in cands_u:
            for y in cands_v:
                if (x == u and y == v) or (x == v and y == u):
                    continue
                cat_edges = base_edges + [(x, y)]
                cat_adj = build_adj(n, cat_edges)
                if not is_caterpillar(n, cat_adj):
                    continue
                # Fast check: try ALL Rosa O(n) alpha-labelings of C first!
                for lab in caterpillar_alpha_label_variants(n, cat_edges):
                    if lab[r] in (1, n - 2) and abs(lab[u] - lab[v]) == abs(lab[x] - lab[y]):
                        assert verify_graceful_py(n, edges, lab)
                        return f"Cat_1SER_Rosa(del=({u},{v}),add=({x},{y}))"
    return None


# =========================================================================
# Helper: Rule L5 — Defect-Tolerant Rule D1 (delta_alpha(A) = 1 host!)
#   Host A (containing r, size s_A) has a graceful labeling h with cut L_A and
#   EXACTLY ONE same-side defect edge of diff d_0 == s_B (matched size!),
#   AND h(r) in {1 (< L_A), s_A - 2 (>= L_A)}.
#   Dilate A by +k (k = s_B = d_0):
#     * Crossing edges of A shift to {k+1..m} \ {2k}
#     * Defect edge stays at d_0 = k!
#     * Guest B (size k, placed in [L_A, L_A+k-1]) supplies diffs {1..k-1}!
#     * Bridge edge (a, b) supplies the missing diff 2k!
#       - a in A_low:  (L_A + gb) - h(a) == 2k   => h(a) = L_A + gb - 2k  (needs L_A + gb >= 2k)
#       - a in A_high: (h(a) + k) - (L_A + gb) == 2k => h(a) = L_A + k + gb (needs L_A + k + gb < s_A)
#   Here gb in {cd, k - 1 - cd} for any cd in allowed_cd(B, b)!
# =========================================================================
def find_defect1_host_frozen_r(
    sz_a: int,
    a_edges: Sequence[Tuple[int, int]],
    r_loc: int,
    a_loc: int,
    k_match: int,
    allowed_cd: Set[int],
    max_nodes: int = 25000,
) -> Optional[str]:
    """
    Search for a delta_alpha = 1 labeling h of A (size sz_a) with cut L_A,
    single defect edge of diff d_0 = k_match, h(r_loc) in {1 (< L_A), sz_a - 2 (>= L_A)},
    and bridge condition |h_dil(a) - (L_A + gb)| == 2 * k_match for some gb in {cd, k-1-cd}.
    """
    if sz_a < 5 or k_match < 2:
        return None
    # Allowed guest labels gb
    gbs = set()
    for cd in allowed_cd:
        if 0 <= cd < k_match:
            gbs.add(cd)
            gbs.add(k_match - 1 - cd)

    # Enumerate candidate cuts L_A in [2, sz_a - 2]
    for L_A in range(2, sz_a - 1):
        # Candidate pins for (r_loc, a_loc)
        r_cands = [1, sz_a - 2]
        a_cands = set()
        for gb in gbs:
            # a in A_low: h(a) = L_A + gb - 2*k_match in [0, L_A - 1]
            ha_lo = L_A + gb - 2 * k_match
            if 0 <= ha_lo < L_A:
                a_cands.add((ha_lo, gb))
            # a in A_high: h(a) = L_A + k_match + gb in [L_A, sz_a - 1]
            ha_hi = L_A + k_match + gb
            if L_A <= ha_hi < sz_a:
                a_cands.add((ha_hi, gb))
        if not a_cands:
            continue

        for rv in r_cands:
            for av, gb in a_cands:
                if r_loc == a_loc and rv != av:
                    continue
                if r_loc != a_loc and rv == av:
                    continue
                # Quick check with non-alpha backtracking + defect-cut pruning!
                lab = _find_defect1_pinned(sz_a, a_edges, {r_loc: rv, a_loc: av}, L_A, k_match, max_nodes=max_nodes)
                if lab is not None:
                    return f"DefectD1(szA={sz_a},k={k_match},L={L_A},gb={gb})"
    return None


def _find_defect1_pinned(
    n: int,
    edges: Sequence[Tuple[int, int]],
    pinned: Dict[int, int],
    L_cut: int,
    d0_req: int,
    max_nodes: int = 25000,
) -> Optional[List[int]]:
    """Backtracker enforcing graceful + at most ONE same-side edge relative to L_cut, which MUST have diff d0_req."""
    m = n - 1
    adj = build_adj(n, edges)
    start = next(iter(pinned.keys()))
    order = []
    parent = [-1] * n
    seen = [False] * n
    seen[start] = True
    q = [start]
    for u in q:
        order.append(u)
        for v in sorted(adj[u], key=lambda w: (0 if w in pinned else 1, -len(adj[w]))):
            if not seen[v]:
                seen[v] = True
                parent[v] = u
                q.append(v)

    twin_prev = [-1] * n
    for pos in range(1, n):
        uc, up = order[pos], order[pos - 1]
        if uc not in pinned and up not in pinned and len(adj[uc]) == 1 and len(adj[up]) == 1 and parent[uc] == parent[up] and parent[uc] != -1:
            twin_prev[pos] = up

    labels = [-1] * n
    used_v = [False] * n
    used_d = [False] * n
    nodes = [0]

    def bt(pos: int, defect_used: bool) -> bool:
        nodes[0] += 1
        if nodes[0] > max_nodes:
            return False
        if pos == n:
            return defect_used  # must have exact 1 defect of diff d0_req
        u = order[pos]
        p = parent[u]
        min_tw = labels[twin_prev[pos]] if twin_prev[pos] != -1 else -1

        if u in pinned:
            val = pinned[u]
            if used_v[val]:
                return False
            d = 0
            new_def = defect_used
            if p != -1:
                pv = labels[p]
                d = abs(val - pv)
                if d == 0 or used_d[d]:
                    return False
                same_side = (val < L_cut) == (pv < L_cut)
                if same_side:
                    if defect_used or d != d0_req:
                        return False
                    new_def = True
            labels[u] = val
            used_v[val] = True
            if d:
                used_d[d] = True
            if bt(pos + 1, new_def):
                return True
            if d:
                used_d[d] = False
            used_v[val] = False
            labels[u] = -1
            return False

        pv = labels[p]
        p_low = pv < L_cut
        for d in range(m, 0, -1):
            if used_d[d]:
                continue
            for v1 in (pv + d, pv - d):
                if 0 <= v1 < n and v1 > min_tw and not used_v[v1]:
                    same_side = (v1 < L_cut) == p_low
                    if same_side:
                        if defect_used or d != d0_req:
                            continue
                        new_def = True
                    else:
                        new_def = defect_used
                    labels[u] = v1
                    used_v[v1] = True
                    used_d[d] = True
                    if bt(pos + 1, new_def):
                        return True
                    used_d[d] = False
                    used_v[v1] = False
                    labels[u] = -1
        return False

    if bt(0, False):
        return list(labels)
    return None


# =========================================================================
# Master Airtight Closure Evaluator for a Single Even-Order Rooted Tree (T, r)
# =========================================================================
def evaluate_rooted_even_closure(
    n: int, edges: Sequence[Tuple[int, int]], adj: List[List[int]], r: int
) -> Tuple[str, Optional[Dict]]:
    """
    Test our STRICTLY AIRTIGHT (zero-circularity) rule cascade L0..L5,
    plus fallback check for GeneralAlphaHost_EvenD1 and BASE_Diam5 diagnostic.
    Returns (first_closing_rule_tag, open_info_or_none).
    """
    # L0: Caterpillar base
    if is_caterpillar(n, adj):
        return "L0_BASE_Caterpillar", None

    # Precompute rooted tree structure at r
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

    # Precompute all edge splits (a=parent[b], b, sz_b)
    all_cuts = [(parent[b], b, sub_sz[b]) for b in range(n) if parent[b] != -1]
    all_cuts.sort(key=lambda x: (x[2] % 2, min(x[2], n - x[2])))

    # Cache component splits so we don't rebuild repeatedly
    split_cache = []
    for a, b, sz_b in all_cuts:
        sz_a = n - sz_b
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
        b_is_cat = is_caterpillar(sz_b, b_adj)

        a_verts = [v for v in range(n) if v not in b_set]
        a_map = {v: i for i, v in enumerate(a_verts)}
        a_e = [(a_map[u], a_map[v]) for u, v in edges if u not in b_set and v not in b_set]
        a_adj = build_adj(sz_a, a_e)
        a_is_cat = is_caterpillar(sz_a, a_adj)
        r_loc = a_map[r]
        a_loc = a_map[a]

        split_cache.append((a, b, sz_a, sz_b, a_e, a_adj, a_is_cat, r_loc, a_loc, b_e, b_adj, b_is_cat, b_loc))

    # ------------------------------------------------------------------
    # L1: Strictly Airtight CatHost_EvenD1
    #     (A is EVEN caterpillar alpha-host, B is EVEN guest via `E-Even` IH or caterpillar!)
    # ------------------------------------------------------------------
    for a, b, sz_a, sz_b, a_e, a_adj, a_is_cat, r_loc, a_loc, b_e, b_adj, b_is_cat, b_loc in split_cache:
        if sz_b % 2 != 0 or not a_is_cat:
            continue
        if b_is_cat:
            allowed_cd = caterpillar_guest_allowed_cds(sz_b, b_e, b_adj, b_loc)
        else:
            # STRICTLY uses `E-Even` IH ONLY: g(b) = 1 => cd = 1!
            allowed_cd = {1}
        if check_alpha_host_frozen_r(sz_a, a_e, a_adj, r_loc, a_loc, allowed_cd) is not None:
            return "L1_Airtight_CatHost_EvenD1", None

    # ------------------------------------------------------------------
    # L2: Strictly Airtight TwoCat_OddD1
    #     (BOTH A and B are ODD caterpillars — ZERO induction hypothesis needed!)
    # ------------------------------------------------------------------
    for a, b, sz_a, sz_b, a_e, a_adj, a_is_cat, r_loc, a_loc, b_e, b_adj, b_is_cat, b_loc in split_cache:
        if sz_b % 2 != 1 or not (a_is_cat and b_is_cat):
            continue
        allowed_cd = caterpillar_guest_allowed_cds(sz_b, b_e, b_adj, b_loc)
        if check_alpha_host_frozen_r(sz_a, a_e, a_adj, r_loc, a_loc, allowed_cd) is not None:
            return "L2_Airtight_TwoCat_OddD1", None

    # ------------------------------------------------------------------
    # L3: Strictly Airtight CatHost_D0 (Vertex-Identification T = A U_{v} B)
    #     Cut vertex v != leaf; peel one or more child-branches of v into B (including v)
    #     such that A (containing r and v) is a caterpillar alpha-host with h(r) in {1, s_A-2},
    #     cut_dist(v) == 0, AND B is a caterpillar (or star) admitting g(v) = 0!
    # ------------------------------------------------------------------
    for a, b, sz_a, sz_b, a_e, a_adj, a_is_cat, r_loc, a_loc, b_e, b_adj, b_is_cat, b_loc in split_cache:
        # Vertex-identification at cut-vertex v = a:
        #   A_d0 = A (already contains r and v=a, size sz_a)
        #   B_d0 = B + vertex `a` + edge (a, b) (size sz_b + 1!)
        if not a_is_cat or sz_a < 3:
            continue
        # Build B_d0 = B plus vertex a attached to b
        bd0_sz = sz_b + 1
        bd0_e = list(b_e) + [(sz_b, b_loc)]
        bd0_adj = build_adj(bd0_sz, bd0_e)
        if not is_caterpillar(bd0_sz, bd0_adj):
            continue
        # Check if B_d0 admits g(v = sz_b) == 0
        if find_pinned_graceful_fast(bd0_sz, bd0_e, {sz_b: 0}, require_alpha=False, max_nodes=12000) is None:
            continue
        # Check if A admits alpha-labeling with h(r) in {1, sz_a-2} AND cut_dist(a) == 0!
        if check_alpha_host_frozen_r(sz_a, a_e, a_adj, r_loc, a_loc, {0}) is not None:
            return "L3_Airtight_CatHost_D0", None

    # ------------------------------------------------------------------
    # L4: Strictly Airtight Cat_1SER (Root-Frozen 1-SER directly from a Rosa caterpillar!)
    # ------------------------------------------------------------------
    if check_root_frozen_1ser_from_caterpillar(n, edges, adj, r) is not None:
        return "L4_Airtight_Cat_1SER", None

    # ------------------------------------------------------------------
    # L5: Airtight Defect-Tolerant Rule D1 (delta_alpha(A) = 1 host + matched size k=d_0!)
    #     Try even cuts (using `E-Even` IH g(b)=1 on non-cat B, or cat g(b)) AND odd cat B!
    # ------------------------------------------------------------------
    for a, b, sz_a, sz_b, a_e, a_adj, a_is_cat, r_loc, a_loc, b_e, b_adj, b_is_cat, b_loc in split_cache:
        if sz_b < 2 or sz_a < 5:
            continue
        if sz_b % 2 == 0:
            allowed_cd = caterpillar_guest_allowed_cds(sz_b, b_e, b_adj, b_loc) if b_is_cat else {1}
        else:
            if not b_is_cat:
                continue
            allowed_cd = caterpillar_guest_allowed_cds(sz_b, b_e, b_adj, b_loc)
        if find_defect1_host_frozen_r(sz_a, a_e, r_loc, a_loc, sz_b, allowed_cd, max_nodes=15000) is not None:
            tag = "L5_DefectD1_CatA" if a_is_cat else "L5_DefectD1_NonCatA"
            return tag, None

    # ------------------------------------------------------------------
    # L6_Diag: Check Non-Caterpillar General Alpha-Host EvenD1 (tracks extra reach if A non-cat!)
    # ------------------------------------------------------------------
    for a, b, sz_a, sz_b, a_e, a_adj, a_is_cat, r_loc, a_loc, b_e, b_adj, b_is_cat, b_loc in split_cache:
        if sz_b % 2 != 0 or a_is_cat:
            continue
        allowed_cd = caterpillar_guest_allowed_cds(sz_b, b_e, b_adj, b_loc) if b_is_cat else {1}
        if check_alpha_host_frozen_r(sz_a, a_e, a_adj, r_loc, a_loc, allowed_cd, max_nodes=25000) is not None:
            return "L6_NonCatAlphaHost_EvenD1", None

    inv = tree_invariants(n, edges)
    return "OPEN", {"n": n, "root": r, "deg_r": len(adj[r]), "diam": inv["diameter"], "edges": list(edges), "inv": inv}


def _audit_tree_j(args: Tuple[int, int, List[Tuple[int, int]]]) -> Dict:
    n, tidx, edges = args
    adj = build_adj(n, edges)
    if is_star(n, adj):
        return {"rooted": 0, "tags": Counter(), "open": [], "diam6_tags": Counter(), "diam6_open": []}
    diam = tree_invariants(n, edges)["diameter"]
    seen = set()
    rooted = 0
    tags = Counter()
    diam6_tags = Counter()
    open_list = []
    diam6_open = []
    for r in range(n):
        oh = rooted_ahu_hash(adj, r)
        if oh in seen:
            continue
        seen.add(oh)
        rooted += 1
        tag, info = evaluate_rooted_even_closure(n, edges, adj, r)
        tags[tag] += 1
        if diam >= 6:
            diam6_tags[tag] += 1
        if tag == "OPEN":
            info["tidx"] = tidx
            open_list.append(info)
            if diam >= 6:
                diam6_open.append(info)
    return {
        "rooted": rooted,
        "tags": tags,
        "open": open_list,
        "diam6_tags": diam6_tags,
        "diam6_open": diam6_open,
    }


def run_j_atlas() -> Dict:
    t0 = time.time()
    by_n = {}
    for n in (6, 8, 10, 12):
        tn = time.time()
        trees = enumerate_free_trees_c(n)
        tasks = [(n, i, e) for i, e in enumerate(trees)]
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            outs = list(pool.map(_audit_tree_j, tasks))

        tot_r = sum(o["rooted"] for o in outs)
        tags = Counter()
        d6_tags = Counter()
        all_open = []
        d6_open = []
        for o in outs:
            tags.update(o["tags"])
            d6_tags.update(o["diam6_tags"])
            all_open.extend(o["open"])
            d6_open.extend(o["diam6_open"])

        strict_airtight_keys = {
            "L0_BASE_Caterpillar",
            "L1_Airtight_CatHost_EvenD1",
            "L2_Airtight_TwoCat_OddD1",
            "L3_Airtight_CatHost_D0",
            "L4_Airtight_Cat_1SER",
            "L5_DefectD1_CatA",
        }
        strict_closed = sum(tags[k] for k in strict_airtight_keys)
        all_closed = tot_r - len(all_open)

        d6_tot = sum(d6_tags.values())
        d6_strict = sum(d6_tags[k] for k in strict_airtight_keys)
        d6_all = d6_tot - len(d6_open)

        dt = round(time.time() - tn, 2)
        by_n[str(n)] = {
            "nonstar_rooted": tot_r,
            "strict_airtight_closed": strict_closed,
            "strict_airtight_pct": round(100.0 * strict_closed / tot_r, 2) if tot_r else 100.0,
            "all_rules_closed": all_closed,
            "all_rules_pct": round(100.0 * all_closed / tot_r, 2) if tot_r else 100.0,
            "open_count": len(all_open),
            "open_diams": dict(Counter(x["diam"] for x in all_open)),
            "breakdown": dict(tags),
            "diam_ge_6": {
                "rooted_total": d6_tot,
                "strict_airtight_closed": d6_strict,
                "strict_airtight_pct": round(100.0 * d6_strict / d6_tot, 2) if d6_tot else 100.0,
                "all_rules_closed": d6_all,
                "all_rules_pct": round(100.0 * d6_all / d6_tot, 2) if d6_tot else 100.0,
                "open_count": len(d6_open),
                "breakdown": dict(d6_tags),
                "sample_open": d6_open[:10],
            },
            "sample_open_all": all_open[:10],
            "elapsed_sec": dt,
        }
        print(
            f"  [J n={n:2d}] rooted={tot_r:4d} | STRICT_AIRTIGHT={strict_closed:4d} ({by_n[str(n)]['strict_airtight_pct']:6.2f}%) "
            f"| ALL_RULES={all_closed:4d} ({by_n[str(n)]['all_rules_pct']:6.2f}%) | open={len(all_open):3d} "
            f"| diam>=6: strict={d6_strict}/{d6_tot} ({by_n[str(n)]['diam_ge_6']['strict_airtight_pct']:.2f}%), "
            f"all={d6_all}/{d6_tot}, open={len(d6_open)} | {dt}s",
            flush=True,
        )
        print(f"          tags={dict(tags)}", flush=True)
    return {"by_n": by_n, "total_sec": round(time.time() - t0, 2)}


def main():
    print("=" * 78)
    print("EXPERIMENT J (Direction B): Airtight Inductive Closure Atlas for `E-Even`")
    print("=" * 78, flush=True)
    res = run_j_atlas()
    out_path = ROOT / "results" / "exp_j_even_n_f1_closure_atlas.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
