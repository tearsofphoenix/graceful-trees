"""
constructive.py — Constructive Graceful Labeling Theorems, Proof Certificates,
KRT Rooted-Product Decomposition, and Hrnčiar-Haviar Transfer Operations.
"""
from __future__ import annotations

from collections import Counter, deque
from typing import Dict, List, Optional, Sequence, Tuple

from core import (
    bipartition,
    build_adj,
    is_alpha_c,
    is_caterpillar,
    tree_diameter_path,
    verify_graceful_py,
)


# =========================================================================
# Theorem 1: Rosa (1967) Caterpillar alpha-Labeling — O(n)
# =========================================================================
def caterpillar_alpha_label(n: int, edges: Sequence[Tuple[int, int]]) -> Optional[List[int]]:
    if n == 1:
        return [0]
    if n == 2:
        return [0, 1]
    adj = build_adj(n, edges)
    if not is_caterpillar(n, adj):
        return None

    nonleaves = [u for u in range(n) if len(adj[u]) > 1]
    if not nonleaves:
        return None
    # Find spine endpoint
    start = next(
        (u for u in nonleaves if sum(1 for v in adj[u] if len(adj[v]) > 1) <= 1),
        nonleaves[0],
    )
    spine = []
    prev, cur = -1, start
    while cur != -1:
        spine.append(cur)
        nxt = -1
        for v in adj[cur]:
            if len(adj[v]) > 1 and v != prev:
                nxt = v
                break
        prev, cur = cur, nxt

    labels = [-1] * n
    lo, hi = 0, n - 1
    for i, u in enumerate(spine):
        if i % 2 == 0:
            labels[u] = lo
            lo += 1
            for v in adj[u]:
                if len(adj[v]) == 1:
                    labels[v] = hi
                    hi -= 1
        else:
            labels[u] = hi
            hi -= 1
            for v in adj[u]:
                if len(adj[v]) == 1:
                    labels[v] = lo
                    lo += 1
    assert verify_graceful_py(n, edges, labels)
    return labels


# =========================================================================
# Theorem 2: Koh-Rogers-Tan (1979) Rooted Product Composition (T0 o_r H)
#   Given ANY graceful tree (T0, f0) on p vertices and ANY alpha-labeled tree
#   (H, g) on q vertices with distinguished root r_H, the rooted product
#   T0 o_{r_H} H on p*q vertices is GRACEFUL!
# =========================================================================
def krt_rooted_product_label(
    p: int,
    t0_edges: Sequence[Tuple[int, int]],
    f0: Sequence[int],
    q: int,
    h_edges: Sequence[Tuple[int, int]],
    g_in: Sequence[int],
    root_h: int = 0,
) -> Tuple[List[Tuple[int, int]], List[int]]:
    """
    Construct the rooted product T = T0 o_{root_h} H and its exact graceful labeling.
    Vertex indexing: vertex (i, u) -> i * q + u for i in 0..p-1, u in 0..q-1.
    """
    assert verify_graceful_py(p, t0_edges, f0), "T0 labeling must be graceful"
    assert is_alpha_c(q, h_edges, g_in), "H labeling must be an alpha-labeling"

    h_adj = build_adj(q, h_edges)
    h_col = bipartition(q, h_adj)
    g = list(g_in)

    # Ensure root_h lies in the LOWER bipartite class X (g(X) = {0..x-1})
    low_class = 0 if max(g[u] for u in range(q) if h_col[u] == 0) < min(
        g[u] for u in range(q) if h_col[u] == 1
    ) else 1
    if h_col[root_h] != low_class:
        # Complement labeling: g'(u) = (q - 1) - g(u) preserves alpha-labeling and swaps low/high
        g = [(q - 1) - val for val in g]
        low_class = 1 - low_class

    # Build product edges
    edges = []
    for i in range(p):
        base = i * q
        for u, v in h_edges:
            edges.append((base + u, base + v))
    for i, j in t0_edges:
        edges.append((i * q + root_h, j * q + root_h))

    # Assign KRT labels:
    #   u in X (low_class):  F(i, u) = t * q + g(u)
    #   v in Y (high_class): F(i, v) = (p - 1 - t) * q + g(v)
    labels = [-1] * (p * q)
    for i in range(p):
        t = f0[i]
        base = i * q
        for u in range(q):
            if h_col[u] == low_class:
                labels[base + u] = t * q + g[u]
            else:
                labels[base + u] = (p - 1 - t) * q + g[u]

    assert verify_graceful_py(p * q, edges, labels), "KRT formula verification failed!"
    return edges, labels


# =========================================================================
# Canonical Rooted Tree Hashing (AHU) for Exact Rooted-Product Detection
# =========================================================================
def _rooted_subtree_hash(u: int, parent: int, adj: List[List[int]]) -> Tuple:
    child_hashes = sorted(
        _rooted_subtree_hash(v, u, adj) for v in adj[u] if v != parent
    )
    return tuple(child_hashes)


def detect_rooted_product_decomposition(
    n: int, edges: Sequence[Tuple[int, int]]
) -> Optional[Tuple[int, List[Tuple[int, int]], int, List[Tuple[int, int]], int, List[int]]]:
    """
    Detect if tree T on n vertices can be decomposed as a rooted product T0 o_r H
    with p = |T0| >= 2 and q = |H| >= 2 (so n = p * q).
    Returns (p, t0_edges, q, h_edges, root_h, vertex_map) where vertex_map[i*q + u]
    is the original vertex index in T.
    """
    if n < 4:
        return None
    adj = build_adj(n, edges)

    # Try all divisors q of n with 2 <= q <= n // 2
    divisors = [q for q in range(2, n // 2 + 1) if n % q == 0]
    for q in divisors:
        p = n // q
        # In T0 o_r H, deleting the p-1 inter-copy edges breaks T into p isomorphic
        # rooted copies of H, each of size q!
        # Find candidate root-set R of size p:
        # Actually, removing leaves greedily in reverse: every component of size q
        # attached by a single edge to the rest of T must be a leaf-copy of H!
        # Let's root T arbitrarily at 0 and look at subtree sizes mod q:
        # Wait: in T0 o_r H, EVERY edge of T0 separates T into two components whose
        # sizes are multiples of q! Conversely, deleting ALL edges whose deletion splits
        # T into components of sizes divisible by q leaves p connected components of size q!
        parent = [-1] * n
        order = []
        q_bfs = deque([0])
        parent[0] = 0
        while q_bfs:
            u = q_bfs.popleft()
            order.append(u)
            for v in adj[u]:
                if parent[v] == -1:
                    parent[v] = u
                    q_bfs.append(v)
        sub_sz = [1] * n
        for u in reversed(order):
            if u != 0:
                sub_sz[parent[u]] += sub_sz[u]

        cut_edges = set()
        for u in range(1, n):
            if sub_sz[u] % q == 0:
                a, b = (u, parent[u]) if u < parent[u] else (parent[u], u)
                cut_edges.add((a, b))

        if len(cut_edges) != p - 1:
            continue

        # Check connected components after removing cut_edges
        comp_id = [-1] * n
        comps: List[List[int]] = []
        ok = True
        for start in range(n):
            if comp_id[start] != -1:
                continue
            cid = len(comps)
            comp = []
            dq = deque([start])
            comp_id[start] = cid
            while dq:
                u = dq.popleft()
                comp.append(u)
                for v in adj[u]:
                    e = (u, v) if u < v else (v, u)
                    if e not in cut_edges and comp_id[v] == -1:
                        comp_id[v] = cid
                        dq.append(v)
            if len(comp) != q:
                ok = False
                break
            comps.append(comp)
        if not ok or len(comps) != p:
            continue

        # In each component, ALL incident cut_edges must touch the SAME unique root vertex!
        comp_roots = [-1] * p
        t0_edges = []
        for u, v in cut_edges:
            cu, cv = comp_id[u], comp_id[v]
            if comp_roots[cu] == -1:
                comp_roots[cu] = u
            elif comp_roots[cu] != u:
                ok = False
                break
            if comp_roots[cv] == -1:
                comp_roots[cv] = v
            elif comp_roots[cv] != v:
                ok = False
                break
            t0_edges.append((cu, cv))
        if not ok or any(r == -1 for r in comp_roots):
            continue

        # Verify all p components rooted at comp_roots[i] are isomorphic rooted trees!
        comp_adj = [[] for _ in range(n)]
        for u, v in edges:
            e = (u, v) if u < v else (v, u)
            if e not in cut_edges:
                comp_adj[u].append(v)
                comp_adj[v].append(u)

        hashes = [_rooted_subtree_hash(comp_roots[i], -1, comp_adj) for i in range(p)]
        if len(set(hashes)) != 1:
            continue

        # Build canonical isomorphism map from component 0 (H) to each component i
        def canonical_order(root: int) -> List[int]:
            memo: Dict[int, Tuple] = {}

            def compute(u: int, par: int) -> Tuple:
                ch = sorted((compute(v, u), v) for v in comp_adj[u] if v != par)
                h = tuple(c[0] for c in ch)
                memo[u] = (h, [c[1] for c in ch])
                return h

            compute(root, -1)
            res = []

            def emit(u: int):
                res.append(u)
                for v in memo[u][1]:
                    emit(v)

            emit(root)
            return res

        orders = [canonical_order(comp_roots[i]) for i in range(p)]
        h_order = orders[0]
        h_idx = {u: idx for idx, u in enumerate(h_order)}
        h_edges = []
        for u in h_order:
            for v in comp_adj[u]:
                if h_idx[u] < h_idx[v]:
                    h_edges.append((h_idx[u], h_idx[v]))

        # vertex_map[i*q + local_u] = original vertex in T
        vertex_map = []
        for i in range(p):
            vertex_map.extend(orders[i])
        return p, t0_edges, q, h_edges, 0, vertex_map

    return None


# =========================================================================
# Theorem 3: Hrnčiar-Haviar (2001) Exact Difference-Preserving Transfers
# =========================================================================
def apply_type1_leaf_transfer(
    n: int,
    edges: Sequence[Tuple[int, int]],
    labels: Sequence[int],
    u: int,
    v: int,
    moved_leaves: Sequence[int],
) -> Optional[List[Tuple[int, int]]]:
    """
    Hrnčiar-Haviar Type-1 Transfer:
    If moved_leaves are neighbors of u (not containing v) whose labels are symmetric
    under reflection x -> f(u) + f(v) - x, moving their attachment from u to v
    preserves the exact graceful labeling!
    """
    S = f_u_plus_v = labels[u] + labels[v]
    moved_set = set(moved_leaves)
    if v in moved_set or u == v:
        return None
    lab_set = {labels[w] for w in moved_set}
    # Reflection invariance check: for every l in lab_set, S - l must also be in lab_set
    if not all((S - l) in lab_set for l in lab_set):
        return None

    new_edges = []
    moved_found = 0
    for a, b in edges:
        if (a == u and b in moved_set) or (b == u and a in moved_set):
            w = b if a == u else a
            new_edges.append((v, w))
            moved_found += 1
        else:
            new_edges.append((a, b))
    if moved_found != len(moved_set):
        return None
    if verify_graceful_py(n, new_edges, labels):
        return new_edges
    return None


def enumerate_hrnciar_haviar_neighbors(
    n: int, edges: Sequence[Tuple[int, int]], labels: Sequence[int]
) -> List[Tuple[List[Tuple[int, int]], str]]:
    """
    Given a gracefully labeled tree (T, f), enumerate new trees reachable in ONE
    exact Hrnčiar-Haviar transfer (keeping the EXACT same vertex labeling f!).
    Supports:
      - Single-branch transfer: move edge (u, w) to (v, w) when f(u) + f(v) = 2*f(w)
        (and v is not in the w-component of T - (u,w))
      - Pair/group transfer: move subset S of neighbors of u to v when
        {f(w) : w in S} is closed under x -> f(u) + f(v) - x (and v not in any moved branch)
    """
    adj = build_adj(n, edges)
    val_to_vert = {labels[i]: i for i in range(n)}
    results = []

    def component_without(start: int, blocked: int) -> set:
        comp = {start}
        dq = deque([start])
        while dq:
            x = dq.popleft()
            for y in adj[x]:
                if y != blocked and y not in comp:
                    comp.add(y)
                    dq.append(y)
        return comp

    # Precompute branch components for every directed edge (u -> w)
    branch_comp: Dict[Tuple[int, int], set] = {}
    for u in range(n):
        for w in adj[u]:
            branch_comp[(u, w)] = component_without(w, u)

    for u in range(n):
        nbrs = adj[u]
        if len(nbrs) < 2:
            continue
        # 1. Single-branch transfers: f(v) = 2*f(w) - f(u)
        for w in nbrs:
            fv = 2 * labels[w] - labels[u]
            if fv in val_to_vert:
                v = val_to_vert[fv]
                if v != u and v not in branch_comp[(u, w)]:
                    ne = apply_type1_leaf_transfer(n, edges, labels, u, v, [w])
                    if ne is not None:
                        results.append((ne, f"SingleTransfer(u={u}[{labels[u]}]->v={v}[{fv}], branch={w}[{labels[w]}])"))

        # 2. General reflection-symmetric subset transfers (Type-1 for any k >= 2):
        #    For every target vertex v != u, define S = f(u) + f(v).
        #    Partition u's neighbors (excluding branch containing v) into reflection pairs {w1, w2}
        #    with f(w1) + f(w2) == S and self-dual singletons with 2*f(w) == S.
        #    Any non-empty union of pairs/singletons can be moved together from u to v!
        nbr_by_val = {labels[w]: w for w in nbrs}
        for v in range(n):
            if v == u:
                continue
            S = labels[u] + labels[v]
            # Collect valid reflection atoms (singletons or pairs) whose branches don't contain v
            atoms: List[List[int]] = []
            used_w = set()
            for w in nbrs:
                if w in used_w or v in branch_comp[(u, w)]:
                    continue
                partner_val = S - labels[w]
                if partner_val == labels[w]:
                    atoms.append([w])
                    used_w.add(w)
                elif partner_val in nbr_by_val:
                    w2 = nbr_by_val[partner_val]
                    if w2 != w and w2 not in used_w and v not in branch_comp[(u, w2)]:
                        atoms.append([w, w2])
                        used_w.add(w)
                        used_w.add(w2)
            if not atoms:
                continue
            # Emit individual pairs (singletons already emitted above) and full maximal symmetric block
            full_moved: List[int] = []
            for atom in atoms:
                full_moved.extend(atom)
                if len(atom) == 2:
                    ne = apply_type1_leaf_transfer(n, edges, labels, u, v, atom)
                    if ne is not None:
                        results.append(
                            (ne, f"PairTransfer(u={u}[{labels[u]}]->v={v}[{labels[v]}], branches={tuple(atom)})")
                        )
            if len(atoms) >= 2:
                ne = apply_type1_leaf_transfer(n, edges, labels, u, v, full_moved)
                if ne is not None:
                    results.append(
                        (ne, f"BlockTransfer(u={u}[{labels[u]}]->v={v}[{labels[v]}], k={len(full_moved)})")
                    )
    return results


def caterpillar_alpha_label_variants(n: int, edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    """Return distinct valid Rosa alpha-labelings of a caterpillar (both spine directions + complements)."""
    if n <= 2:
        lab = caterpillar_alpha_label(n, edges)
        return [lab] if lab else []
    adj = build_adj(n, edges)
    if not is_caterpillar(n, adj):
        return []
    nonleaves = [u for u in range(n) if len(adj[u]) > 1]
    ends = [u for u in nonleaves if sum(1 for v in adj[u] if len(adj[v]) > 1) <= 1]
    variants = []
    seen = set()
    for start in ends:
        spine = []
        prev, cur = -1, start
        while cur != -1:
            spine.append(cur)
            nxt = -1
            for v in adj[cur]:
                if len(adj[v]) > 1 and v != prev:
                    nxt = v
                    break
            prev, cur = cur, nxt
        for parity_flip in (0, 1):
            labels = [-1] * n
            lo, hi = 0, n - 1
            for i, u in enumerate(spine):
                if (i + parity_flip) % 2 == 0:
                    labels[u] = lo
                    lo += 1
                    for v in adj[u]:
                        if len(adj[v]) == 1:
                            labels[v] = hi
                            hi -= 1
                else:
                    labels[u] = hi
                    hi -= 1
                    for v in adj[u]:
                        if len(adj[v]) == 1:
                            labels[v] = lo
                            lo += 1
            t = tuple(labels)
            if t not in seen and verify_graceful_py(n, edges, labels):
                seen.add(t)
                variants.append(labels)
    return variants


# =========================================================================
# Theorem 3b: Exact O(n) One-Cut Rosa-Path Transfer for THREE Infinite
#   3-Leg Spider Families: S(a, c, c), S(a, c, c+1), and S(a, 2c-1, c)
#   Start from Rosa's alternating path P_{m+1} = (v_0, ..., v_m):
#     f(v_{2j}) = j,   f(v_{2j+1}) = m - j,   |f(v_i)-f(v_{i+1})| = m - i.
#     - S(a, c, c)   : delete (v_{a+c}, v_{a+c+1}) [diff c], add (v_a, v_m) [diff c, same parity].
#     - S(a, c, c+1) : delete (v_{a+c}, v_{a+c+1}) [diff c+1], add (v_a, v_m) [diff c+1, opp parity].
#     - S(a, 2c-1, c): delete (v_{a+2c-1}, v_{a+2c}) [diff c], add (v_a, v_{a+2c}) [diff c, direct].
# =========================================================================
def spider_one_cut_constructive_label(n: int, edges: Sequence[Tuple[int, int]]) -> Optional[Tuple[List[int], str]]:
    if n < 7:
        return None
    adj = build_adj(n, edges)
    branch_verts = [u for u in range(n) if len(adj[u]) >= 3]
    if len(branch_verts) != 1 or len(adj[branch_verts[0]]) != 3:
        return None
    center = branch_verts[0]

    legs: List[List[int]] = []
    for start in adj[center]:
        leg = [start]
        prev, cur = center, start
        while True:
            nxts = [w for w in adj[cur] if w != prev]
            if not nxts:
                break
            prev, cur = cur, nxts[0]
            leg.append(cur)
        legs.append(leg)

    m = n - 1
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    for ia, ib, ic in perms:
        la, lb, lc = legs[ia], legs[ib], legs[ic]
        a, b, c = len(la), len(lb), len(lc)

        if c == b or c == b + 1:
            path_verts = list(reversed(la)) + [center] + list(lb) + list(reversed(lc))
            labels = [-1] * n
            for k, u in enumerate(path_verts):
                labels[u] = (k // 2) if (k % 2 == 0) else (m - k // 2)
            if verify_graceful_py(n, edges, labels):
                fam = f"S({a},{b},{b})" if c == b else f"S({a},{b},{b+1})"
                return labels, f"One-Cut Rosa-Path Transfer (Reversed): {fam} (n={n})"

        if b == 2 * c - 1:
            path_verts = list(reversed(la)) + [center] + list(lb) + list(lc)
            labels = [-1] * n
            for k, u in enumerate(path_verts):
                labels[u] = (k // 2) if (k % 2 == 0) else (m - k // 2)
            if verify_graceful_py(n, edges, labels):
                return labels, f"One-Cut Rosa-Path Transfer (Direct): S({a},{b},{c}) (n={n})"

    return None


def spider_acc_constructive_label(n: int, edges: Sequence[Tuple[int, int]]) -> Optional[List[int]]:
    """Backward-compatible wrapper returning labels for One-Cut Rosa-Path Transfer spiders."""
    out = spider_one_cut_constructive_label(n, edges)
    return out[0] if out is not None else None


# =========================================================================
# Theorem 3c: Exact O(n) Parity-Reflection Theorem for ALL Subdivided Stars S(2^k)
#   (The unique minimal obstruction to pure Rule-D1 alpha-cut dilation!)
#   For ANY k >= 1 (n = 2k + 1 vertices, m = 2k edges):
#     f(center) = 0,   f(mid_i) = 2i,   f(leaf_i) = 2k + 1 - 2i   (i = 1..k).
#   Central edges give all evens {2, 4, ..., 2k};
#   Leaf edges |4i - (2k+1)| split cleanly into {1 mod 4} U {3 mod 4} = all odds {1..2k-1}!
# =========================================================================
def subdivided_star_s2k_label(n: int, edges: Sequence[Tuple[int, int]]) -> Optional[List[int]]:
    if n < 3 or n % 2 == 0:
        return None
    k = (n - 1) // 2
    adj = build_adj(n, edges)
    branch_verts = [u for u in range(n) if len(adj[u]) >= 3]
    if k == 1:
        return [0, 2, 1] if len(edges) == 2 and verify_graceful_py(3, edges, [0, 2, 1]) else None
    if k == 2:
        # S(2,2) = P_5; find center (unique vertex with two neighbors of deg 2)
        centers = [u for u in range(n) if len(adj[u]) == 2 and all(len(adj[v]) == 2 for v in adj[u])]
        if len(centers) != 1:
            return None
        center = centers[0]
    else:
        if len(branch_verts) != 1 or len(adj[branch_verts[0]]) != k:
            return None
        center = branch_verts[0]

    # Verify every neighbor of center has degree 2 and leads to a leaf
    legs: List[Tuple[int, int]] = []
    for mid in adj[center]:
        if len(adj[mid]) != 2:
            return None
        leaf = adj[mid][0] if adj[mid][1] == center else adj[mid][1]
        if len(adj[leaf]) != 1:
            return None
        legs.append((mid, leaf))
    if len(legs) != k:
        return None

    labels = [-1] * n
    labels[center] = 0
    for idx, (mid, leaf) in enumerate(legs, start=1):
        labels[mid] = 2 * idx
        labels[leaf] = 2 * k + 1 - 2 * idx

    assert verify_graceful_py(n, edges, labels), "S(2^k) Parity-Reflection formula failed!"
    return labels


# =========================================================================
# Theorem 3d: Closed-Form O(n) Rosa Caterpillar Spine-Folding Algebra
#   (Theorems L1 & L2 — Infinite Lobster & Multi-Branch Depth >= 3 Families)
#
#   In Rosa's alpha-labeling f of ANY caterpillar C with spine v_0..v_L and
#   leaf counts c_0..c_L:
#     (Identity) |f(v_q) - f(v_{q+1})| = |V(C_{>q})| = (L - q) + sum_{i=q+1}^L c_i.
#     (Theorem L1) For ANY prefix c_0..c_a and ANY odd-length middle c_{a+1}..c_q
#       (q + 1 - a = 2t even), |f(v_a) - f(v_{q+1})| = t + sum_{j=0}^{t-1} c_{a+2j+1} =: W(a, q).
#       Folding ANY sub-caterpillar B = C_{>q} of size W(a, q) onto v_a via
#       (v_q, v_{q+1}) -> (v_a, v_{q+1}) yields an EXACT O(n) graceful tree!
#     (Theorem L2) For ANY k spine cuts 0 <= q_1 < ... < q_k < L, independently
#       replacing each (v_{q_j}, v_{q_j+1}) by (u_j, w_j) with u_j in C_{<=q_j},
#       w_j in block B_j, and |f(u_j) - f(w_j)| = |V(C_{>q_j})| is ALWAYS
#       connected, acyclic (left-pointing block DAG), and strictly graceful!
# =========================================================================
def build_rosa_caterpillar_exact(
    leaf_counts: Sequence[int], parity_flip: int = 0
) -> Tuple[int, List[Tuple[int, int]], List[int], List[int], List[List[int]]]:
    """Build caterpillar C(c_0..c_L) and its exact O(n) Rosa alpha-labeling."""
    L = len(leaf_counts) - 1
    spine_ids = list(range(L + 1))
    edges: List[Tuple[int, int]] = [(i, i + 1) for i in range(L)]
    spine_leaf_ids: List[List[int]] = [[] for _ in range(L + 1)]
    nxt = L + 1
    for i, c in enumerate(leaf_counts):
        for _ in range(c):
            edges.append((i, nxt))
            spine_leaf_ids[i].append(nxt)
            nxt += 1
    n = nxt
    labels = [-1] * n
    lo, hi = 0, n - 1
    for i in range(L + 1):
        if (i + parity_flip) % 2 == 0:
            labels[i] = lo
            lo += 1
            for w in spine_leaf_ids[i]:
                labels[w] = hi
                hi -= 1
        else:
            labels[i] = hi
            hi -= 1
            for w in spine_leaf_ids[i]:
                labels[w] = lo
                lo += 1
    return n, edges, labels, spine_ids, spine_leaf_ids


def theorem_l1_spine_fold_label(
    prefix_leaves: Sequence[int],
    middle_leaves: Sequence[int],
    tail_leaf_counts: Optional[Sequence[int]] = None,
) -> Tuple[int, List[Tuple[int, int]], List[int]]:
    """
    Closed-Form Theorem L1 (Same-Parity Spine-Tail Fold) in O(n) time:
    - prefix_leaves = [c_0, ..., c_a] (arbitrary non-negative ints, len >= 1)
    - middle_leaves = [c_{a+1}, ..., c_q] (arbitrary non-negative ints, ODD len 2t-1 >= 1)
    - tail_leaf_counts: optional sub-caterpillar B of exact size W = t + sum_{j=0}^{t-1} middle_leaves[2j]
      (defaults to star K_{1, W-1}, producing an arbitrary-spine lobster!).
    """
    a = len(prefix_leaves) - 1
    if a < 0 or len(middle_leaves) < 1 or len(middle_leaves) % 2 != 1:
        raise ValueError("Require len(prefix_leaves) >= 1 and odd len(middle_leaves) >= 1")
    t = (len(middle_leaves) + 1) // 2
    W = t + sum(middle_leaves[2 * j] for j in range(t))
    if tail_leaf_counts is None:
        tail_leaf_counts = [W - 1]
    elif sum(1 + c for c in tail_leaf_counts) != W:
        raise ValueError(f"tail_leaf_counts must have total vertices W={W}")

    all_c = list(prefix_leaves) + list(middle_leaves) + list(tail_leaf_counts)
    q = a + len(middle_leaves)
    n, edges, labels, _, _ = build_rosa_caterpillar_exact(all_c, parity_flip=0)
    assert abs(labels[a] - labels[q + 1]) == W
    assert abs(labels[q] - labels[q + 1]) == W

    new_edges = [e for e in edges if e != (q, q + 1) and e != (q + 1, q)]
    new_edges.append((a, q + 1))
    assert verify_graceful_py(n, new_edges, labels), "Theorem L1 formula verification failed!"
    return n, new_edges, labels


def theorem_l2_simultaneous_k_fold_label(
    leaf_counts: Sequence[int],
    cuts: Sequence[int],
    parity_flip: int = 0,
    prefer_spine_attach: bool = True,
) -> Optional[Tuple[int, List[Tuple[int, int]], List[int], List[Tuple[int, int]]]]:
    """
    Closed-Form Theorem L2 (Simultaneous k-Cut Rosa Caterpillar Folding) in O(n) time:
    Independently replaces k spine cuts (v_{q_j}, v_{q_j+1}) -> (u_j, w_j) with u_j in C_{<=q_j},
    w_j in block B_j, and |f(u_j) - f(w_j)| = |V(C_{>q_j})|.
    """
    L = len(leaf_counts) - 1
    cuts_sorted = sorted(cuts)
    n, edges, labels, _, spine_leaf_ids = build_rosa_caterpillar_exact(leaf_counts, parity_flip)
    val_to_v = {labels[v]: v for v in range(n)}
    v_spine: Dict[int, int] = {}
    for i in range(L + 1):
        v_spine[i] = i
        for w in spine_leaf_ids[i]:
            v_spine[w] = i

    bounds = list(cuts_sorted) + [L]
    chosen_adds: List[Tuple[int, int]] = []
    removed_set = set()
    for j, qj in enumerate(cuts_sorted):
        q_next = bounds[j + 1]
        d_j = sum(1 + leaf_counts[i] for i in range(qj + 1, L + 1))
        removed_set.add((qj, qj + 1))
        found: Optional[Tuple[int, int]] = None
        w_cands = [qj + 1] + [
            w
            for i in range(qj + 1, q_next + 1)
            for w in (([i] if i != qj + 1 else []) + spine_leaf_ids[i])
        ]
        for w in w_cands:
            fw = labels[w]
            for target_val in (fw - d_j, fw + d_j):
                if target_val in val_to_v:
                    u = val_to_v[target_val]
                    if v_spine[u] <= qj and not (u == qj and w == qj + 1):
                        if prefer_spine_attach and u <= L and w == qj + 1:
                            found = (u, w)
                            break
                        if found is None:
                            found = (u, w)
            if found is not None and prefer_spine_attach and found[0] <= L and found[1] == qj + 1:
                break
        if found is None:
            return None
        chosen_adds.append(found)

    new_edges = [e for e in edges if e not in removed_set and (e[1], e[0]) not in removed_set]
    new_edges.extend(chosen_adds)
    assert verify_graceful_py(n, new_edges, labels), "Theorem L2 verification failed!"
    return n, new_edges, labels, chosen_adds


# =========================================================================
# Theorem 3e: Exact 4-Line Closed-Form Theorem for ALL Even-Order Double-Stars
#   D(a, b) with Root Center f(u) = 1 (a >= 1, b >= 1, a + b EVEN, n = a + b + 2)
#   Proof:
#     m = n - 1 = a + b + 1 is ODD; set h = (m - 1) // 2.
#     Assign f(u) = 1, f(v) = m (diff m-1), and one leaf of v at 0 (diff m).
#     The remaining m - 2 = 2h - 1 labels {2..m-1} decompose into (h-1) reflection
#     pairs {x, m+1-x} (x = 2..h) — each pair yielding TWO distinct diffs {x-1, m-x}
#     when placed together on either u or v — plus the UNIQUE midpoint x* = h + 1
#     (diff h on either u or v). Since a + (b-1) = 2h-1 is ODD, exactly one of a, b-1
#     is odd: assign x* to that side and distribute the (h-1) pairs arbitrarily!
# =========================================================================
def double_star_even_f1_label(a: int, b: int) -> Tuple[int, List[Tuple[int, int]], List[int]]:
    """
    Construct D(a, b) on n = a + b + 2 EVEN vertices (u=0 with a leaves, v=1 with b leaves)
    and its exact O(n) graceful labeling with f(u) = 1.
    """
    if a < 1 or b < 1 or (a + b) % 2 != 0:
        raise ValueError("Require a >= 1, b >= 1, and a + b even (n = a + b + 2 even)")
    n = a + b + 2
    m = n - 1
    h = (m - 1) // 2
    edges: List[Tuple[int, int]] = [(0, 1)]
    u_leaves = list(range(2, 2 + a))
    v_leaves = list(range(2 + a, n))
    for w in u_leaves:
        edges.append((0, w))
    for w in v_leaves:
        edges.append((1, w))

    labels = [-1] * n
    labels[0] = 1
    labels[1] = m
    labels[v_leaves[0]] = 0
    rem_u = list(u_leaves)
    rem_v = list(v_leaves[1:])
    if len(rem_u) % 2 == 1:
        labels[rem_u.pop()] = h + 1
    else:
        labels[rem_v.pop()] = h + 1

    pairs = [(x, m + 1 - x) for x in range(2, h + 1)]
    idx = 0
    for i in range(0, len(rem_u), 2):
        labels[rem_u[i]], labels[rem_u[i + 1]] = pairs[idx]
        idx += 1
    for i in range(0, len(rem_v), 2):
        labels[rem_v[i]], labels[rem_v[i + 1]] = pairs[idx]
        idx += 1
    assert labels[0] == 1 and verify_graceful_py(n, edges, labels)
    return n, edges, labels


# =========================================================================
# Theorem 4: Unified Recursive Constructive Prover
#   Attempts to prove T is graceful purely via constructive theorems:
#     1. Rosa Caterpillar alpha-labeling
#     2. Exact Parity-Reflection Theorem for ALL Subdivided Stars S(2^k)
#     3. Exact One-Cut Rosa-Path Transfer for S(a,c,c), S(a,c,c+1), S(a,2c-1,c)
#     4. Recursive KRT Rooted-Product Decomposition (T = T0 o_r H)
# =========================================================================
def constructive_prove_graceful(
    n: int, edges: Sequence[Tuple[int, int]]
) -> Tuple[Optional[List[int]], Optional[str]]:
    """
    Attempt to constructively prove tree T is graceful using pure mathematical theorems
    (NO backtracking, NO local search!).
    Returns (labels, proof_certificate_str) or (None, None).
    """
    # 1. Rosa (1967) Caterpillar alpha-labeling
    lab = caterpillar_alpha_label(n, edges)
    if lab is not None:
        return lab, f"Rosa(1967) Caterpillar alpha-labeling (n={n})"

    # 2. Exact Parity-Reflection Theorem for ALL Subdivided Stars S(2^k)
    lab = subdivided_star_s2k_label(n, edges)
    if lab is not None:
        return lab, f"Parity-Reflection Theorem for Subdivided Star S(2^{(n-1)//2}) (n={n})"

    # 3. Exact One-Cut Rosa-Path Transfer for S(a,c,c), S(a,c,c+1), S(a,2c-1,c)
    sp_out = spider_one_cut_constructive_label(n, edges)
    if sp_out is not None:
        return sp_out

    # 4. Recursive Koh-Rogers-Tan (1979) Rooted Product Decomposition T = T0 o_r H
    decomp = detect_rooted_product_decomposition(n, edges)
    if decomp is not None:
        p, t0_edges, q, h_edges, root_h, vmap = decomp
        g = caterpillar_alpha_label(q, h_edges)
        if g is not None and is_alpha_c(q, h_edges, g):
            f0, cert0 = constructive_prove_graceful(p, t0_edges)
            if f0 is not None:
                _, prod_labels = krt_rooted_product_label(p, t0_edges, f0, q, h_edges, g, root_h)
                orig_labels = [-1] * n
                for prod_v, orig_v in enumerate(vmap):
                    orig_labels[orig_v] = prod_labels[prod_v]
                if verify_graceful_py(n, edges, orig_labels):
                    return (
                        orig_labels,
                        f"KRT(1979) Rooted Product: ({p}-tree via [{cert0}]) o ({q}-caterpillar alpha)",
                    )

    return None, None
