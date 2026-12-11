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
# Theorem 3c+: Exact 3-Line Inverted Parity-Reflection Theorem for ALL
#   S(2^k)^{+t} (k >= 1, t >= 1, n = 2k + 1 + t) and S(2^k, 1^c) (c >= 0)
#   - S(2^k, 1^c): f(c)=0, f(u_i)=2i, f(w_i)=2k+1-2i (i=1..k), plus c direct
#     center leaves {2k+1..2k+c}.
#   - S(2^k)^{+t}: f(c)=2k, f(u_i)=2(i-1), f(w_i)=2k+1-2i (i=1..k), plus t
#     extra leaves on u_1=0 labeled {2k+1..2k+t}.
#     Bonus E-Even Corollary: for t=1 (n=2k+2 even), complementing yields f(c)=1!
# =========================================================================
def s2k_center_leaves_label(k: int, c: int = 0) -> Tuple[int, List[Tuple[int, int]], List[int]]:
    """O(n) Parity-Reflection labeling for S(2^k, 1^c) (n = 2k + 1 + c) with f(center) = 0."""
    if k < 1 or c < 0:
        raise ValueError("Require k >= 1 and c >= 0")
    n = 2 * k + 1 + c
    edges: List[Tuple[int, int]] = []
    labels = [-1] * n
    labels[0] = 0
    for i in range(1, k + 1):
        u, w = 2 * i - 1, 2 * i
        edges.append((0, u))
        edges.append((u, w))
        labels[u] = 2 * i
        labels[w] = 2 * k + 1 - 2 * i
    for j in range(c):
        lf = 2 * k + 1 + j
        edges.append((0, lf))
        labels[lf] = 2 * k + 1 + j
    assert verify_graceful_py(n, edges, labels)
    return n, edges, labels


def s2k_plus_t_label(k: int, t: int = 1, complement_for_c1: bool = False) -> Tuple[int, List[Tuple[int, int]], List[int]]:
    """
    O(n) Inverted Parity-Reflection labeling for S(2^k)^{+t} (k >= 1, t >= 1, n = 2k + 1 + t):
    center=0, u_1=1 has 1+t leaves, arms 2..k are subdivided length-2 legs.
    If t == 1 and complement_for_c1=True, returns the complement with f(center) == 1!
    """
    if k < 1 or t < 1:
        raise ValueError("Require k >= 1 and t >= 1")
    n = 2 * k + 1 + t
    edges: List[Tuple[int, int]] = []
    labels = [-1] * n
    labels[0] = 2 * k
    for i in range(1, k + 1):
        u, w = 2 * i - 1, 2 * i
        edges.append((0, u))
        edges.append((u, w))
        labels[u] = 2 * (i - 1)
        labels[w] = 2 * k + 1 - 2 * i
    for j in range(t):
        lf = 2 * k + 1 + j
        edges.append((1, lf))
        labels[lf] = 2 * k + 1 + j
    if complement_for_c1:
        labels = [n - 1 - x for x in labels]
    assert verify_graceful_py(n, edges, labels)
    return n, edges, labels


# =========================================================================
# Theorem 3f: Closed-Form O(k) Theorem for ALL Even-Order S(2^k)^+ (k >= 2,
#   n = 2k + 2) Rooted at Double-Leaf Mid-Vertex u_1 with f(u_1) = 1
#   (Eliminates the exact SER=4 survivor family in bottom-up `E-Even` closure!)
# =========================================================================
def _s2k_even_block_perm(m: int) -> List[int]:
    p = [0] * m
    p[0], p[1] = m - 3, m - 1
    if m % 2 == 0:
        for s in range(1, m // 2 - 1):
            p[2 * s], p[2 * s + 1] = m - 3 - 2 * s, m - 2 * s
        p[m - 2], p[m - 1] = 0, 2
    else:
        for s in range(1, (m - 1) // 2):
            p[2 * s], p[2 * s + 1] = m - 3 - 2 * s, m - 2 * s
        p[m - 1] = 1
    return p


def _s2k_odd_r_even_m_perm(m: int) -> List[int]:
    p = [0] * m
    p[0] = m - 2
    for s in range(m // 2 - 1):
        p[2 * s + 1], p[2 * s + 2] = m - 4 - 2 * s, m - 1 - 2 * s
    p[m - 1] = 1
    return p


def s2k_plus_u1_f1_label(k: int) -> Tuple[int, List[Tuple[int, int]], List[int]]:
    """
    Closed-form O(k) graceful labeling of S(2^k)^+ (n = 2k + 2 even, k >= 2)
    with f(u_1) = 1 (vertex 0=center, 1=u_1, 2..3=u_1's leaves, 2j..2j+1=arms 2..k).
    """
    if k < 2:
        raise ValueError(f"S(2^k)^+ requires k >= 2, got {k}")
    n = 2 * k + 2
    edges: List[Tuple[int, int]] = [(0, 1), (1, 2), (1, 3)]
    for j in range(2, k + 1):
        edges.append((0, 2 * j))
        edges.append((2 * j, 2 * j + 1))

    if k == 2:
        labels = [4, 1, 2, 3, 0, 5]
    elif k == 3:
        labels = [7, 1, 3, 4, 6, 2, 0, 5]
    elif k == 5:
        labels = [0, 1, 4, 5, 11, 6, 10, 3, 9, 7, 8, 2]
    elif k == 7:
        labels = [15, 1, 14, 4, 13, 2, 5, 10, 3, 12, 8, 9, 7, 11, 0, 6]
    elif k == 11:
        raw_arms = [(2 * i + 1, 22 - 2 * i) for i in range(1, 11) if i != 7] + [(23, 0)]
        labels = [0] * n
        labels[0], labels[1], labels[2], labels[3] = n - 2, 1, n - 16, n - 9
        for idx, (u, w) in enumerate(raw_arms, start=2):
            labels[2 * idx], labels[2 * idx + 1] = n - 1 - u, n - 1 - w
    elif k % 2 == 0:
        q = k // 2
        w1 = (3 * q, 3 * q + 1)
        arms = (
            [(3 * q + 2 + i, 2 * q - i) for i in range(q - 1)]
            + [(4 * q + 1, q)]
            + [(q + 1, 2 * q + 1)]
            + [(q - 1 - j, 2 * q + 2 + j) for j in range(q - 2)]
        )
        labels = [0] * n
        labels[0], labels[1], labels[2], labels[3] = 0, 1, w1[0], w1[1]
        for idx, (u, w) in enumerate(arms, start=2):
            labels[2 * idx], labels[2 * idx + 1] = u, w
    elif k % 4 == 1:
        r = (k - 1) // 4
        w1 = (6 * r, 6 * r + 2)
        arms = (
            [(6 * r + 3 + i, 4 * r + 2 - i) for i in range(r)]
            + [(7 * r + 3 + i, 3 * r + 1 - i) for i in range(r + 1)]
            + [(r, 3 * r + 2)]
            + [(2 * r - 1 - j, 4 * r + 3 + j) for j in range(r - 1)]
            + [(2 * r, 6 * r + 1)]
            + [(r - 1 - j, 5 * r + 2 + j) for j in range(r - 2)]
        )
        labels = [0] * n
        labels[0], labels[1], labels[2], labels[3] = 0, 1, w1[0], w1[1]
        for idx, (u, w) in enumerate(arms, start=2):
            labels[2 * idx], labels[2 * idx + 1] = u, w
    else:
        r = (k - 3) // 4
        ul = list(range(1, 2 * r + 1)) + [2 * r + 2]
        uh = list(range(6 * r + 6, 8 * r + 8))
        u_set = set(ul) | set(uh)
        W = [x for x in range(1, n) if x not in u_set]
        w_high = sorted([x for x in W if x <= 4 * r + 3 and x != 3 * r + 4] + [4 * r + 5])
        wh_pair = list(reversed(w_high))
        wh_pair[-2], wh_pair[-1] = wh_pair[-1], wh_pair[-2]
        arms_high = list(zip(uh, wh_pair))
        if r == 3:
            w1 = (19, 22)
            arms_low = [(2, 18), (3, 23), (4, 13), (5, 16), (6, 20), (8, 21)]
        elif r == 4:
            w1 = (25, 28)
            arms_low = [(5, 16), (7, 20), (8, 23), (10, 27), (6, 24), (2, 22), (4, 26), (3, 29)]
        else:
            arms_odd: List[Tuple[int, int]] = [(r + 1, 3 * r + 4), (2 * r + 2, 4 * r + 7), (2 * r - 1, 4 * r + 6)]
            pairs = (r - 3) // 2
            for t in range(pairs):
                arms_odd.append((2 * r - 2 * t, 4 * r + 9 + 2 * t))
                arms_odd.append((2 * r - 3 - 2 * t, 4 * r + 8 + 2 * t))
            if (r - 3) % 2 == 1:
                arms_odd.append((2 * r - 2 * pairs, 4 * r + 9 + 2 * pairs))
            anchor = (2, 4 * r + 4)
            w1 = (6 * r + 1, 6 * r + 4)
            used_u = {1, anchor[0]} | {u for u, _ in arms_odd}
            used_w = set(w_high) | set(w1) | {anchor[1]} | {w for _, w in arms_odd}
            rem_u = sorted(x for x in ul if x not in used_u)
            rem_w = sorted(x for x in W if x not in used_w)
            ou = [x for x in rem_u if x % 2 == 1]
            eu = [x for x in rem_u if x % 2 == 0]
            ow = [x for x in rem_w if x % 2 == 1]
            ew = [x for x in rem_w if x % 2 == 0]
            arms_rem_odd = list(zip(reversed(ou), ow))
            m = len(eu)
            if r % 2 == 0 or m % 2 == 1:
                perm = _s2k_even_block_perm(m)
            elif m == 2:
                perm = [0, 1]
            else:
                perm = _s2k_odd_r_even_m_perm(m)
            arms_low = arms_odd + [anchor] + arms_rem_odd + [(eu[i], ew[perm[i]]) for i in range(m)]
        arms = arms_high + arms_low
        labels = [0] * n
        labels[0], labels[1], labels[2], labels[3] = 0, 1, w1[0], w1[1]
        for idx, (u, w) in enumerate(arms, start=2):
            labels[2 * idx], labels[2 * idx + 1] = u, w
    assert labels[1] == 1 and verify_graceful_py(n, edges, labels)
    return n, edges, labels


# =========================================================================
# Theorem 3g (N1): Generalized Modular Parity-Reflection Theorem for ALL
#   Uniform Stars-of-Stars T(k, s; c) and Heavy-Leg Extensions T(k, s)^{+t}
#   For ANY k >= 1, s >= 1 (q := s + 1 >= 2), c >= 0, t >= 1:
#     - T(k, s; c) on n = 1 + k*q + c vertices (center 0 with k stars K_{1,s}
#       and c direct leaves):
#         f(0) = 0,  f(u_i) = q*i,  f(w_{i,b}) = q*(k+1-i) - b  (i=1..k, b=1..s),
#         direct leaves = {k*q+1, ..., k*q+c}.
#       Proof (mod 2q): central diffs cover all multiples {q, 2q, ..., kq};
#       leaf diffs |2qi - q(k+1) + b| are non-zero mod q and distinct because an
#       opposite-sign collision forces b + b' == 0 (mod 2q), impossible for
#       2 <= b + b' <= 2q - 2!
#     - T(k, s)^{+t} on n = 1 + k*q + t vertices (center 0 with K_{1,s+t} and
#       k-1 copies of K_{1,s}):
#         f(0) = k*q,  f(u_i) = q*(i-1),  f(w_{i,b}) = q*(k+1-i) - b,
#         extra t leaves on u_1 (f(u_1) = 0) = {k*q+1, ..., k*q+t}.
# =========================================================================
def tks_center_leaves_label(
    k: int, s: int, c: int = 0
) -> Tuple[int, List[Tuple[int, int]], List[int]]:
    """O(n) Generalized Modular Parity-Reflection labeling for T(k, s; c) with f(center)=0."""
    if k < 1 or s < 1 or c < 0:
        raise ValueError("Require k >= 1, s >= 1, c >= 0")
    q = s + 1
    n = 1 + k * q + c
    edges: List[Tuple[int, int]] = []
    labels = [-1] * n
    labels[0] = 0
    nxt = 1
    for i in range(1, k + 1):
        u = nxt
        nxt += 1
        edges.append((0, u))
        labels[u] = q * i
        for b in range(1, s + 1):
            w = nxt
            nxt += 1
            edges.append((u, w))
            labels[w] = q * (k + 1 - i) - b
    for j in range(1, c + 1):
        dl = nxt
        nxt += 1
        edges.append((0, dl))
        labels[dl] = k * q + j
    assert verify_graceful_py(n, edges, labels)
    return n, edges, labels


def tks_plus_t_label(
    k: int, s: int, t: int = 1
) -> Tuple[int, List[Tuple[int, int]], List[int]]:
    """O(n) Inverted Generalized Modular Parity-Reflection labeling for T(k, s)^{+t} with f(u_1)=0."""
    if k < 1 or s < 1 or t < 1:
        raise ValueError("Require k >= 1, s >= 1, t >= 1")
    q = s + 1
    n = 1 + k * q + t
    edges: List[Tuple[int, int]] = []
    labels = [-1] * n
    labels[0] = k * q
    nxt = 1
    u1 = -1
    for i in range(1, k + 1):
        u = nxt
        nxt += 1
        if i == 1:
            u1 = u
        edges.append((0, u))
        labels[u] = q * (i - 1)
        for b in range(1, s + 1):
            w = nxt
            nxt += 1
            edges.append((u, w))
            labels[w] = q * (k + 1 - i) - b
    for j in range(1, t + 1):
        el = nxt
        nxt += 1
        edges.append((u1, el))
        labels[el] = k * q + j
    assert labels[u1] == 0 and verify_graceful_py(n, edges, labels)
    return n, edges, labels


# =========================================================================
# Theorem 3h (N2): Complement-Pairing Theorem for ALL Double Subdivided
#   Stars S(2^{k_0}, 1^a) - S(2^{k_1}) (k_0, k_1, a >= 0, K = k_0 + k_1 >= 1)
#   Set f(c_0) = 0, f(c_1) = 2K + 1. Each self-complementary pair
#   P_i = {2i, 2K + 1 - 2i} (i = 1..K) realizes the IDENTICAL difference pair
#   {2i, |4i - (2K+1)|} whether attached to c_0 as (2i, 2K+1-2i) or reversed
#   onto c_1 as (2K+1-2i, 2i)! Direct leaves on c_0 = 0 get {2K+2..2K+1+a}.
# =========================================================================
def double_subdivided_star_label(
    k0: int, k1: int, a: int = 0
) -> Tuple[int, List[Tuple[int, int]], List[int]]:
    """O(n) Complement-Pairing labeling for S(2^{k0}, 1^a) - S(2^{k1}) with f(c0)=0, f(c1)=2K+1."""
    K = k0 + k1
    if k0 < 0 or k1 < 0 or a < 0 or K < 1:
        raise ValueError("Require k0, k1, a >= 0 and k0 + k1 >= 1")
    n = 2 + 2 * K + a
    edges: List[Tuple[int, int]] = [(0, 1)]
    labels = [-1] * n
    labels[0] = 0
    labels[1] = 2 * K + 1
    nxt = 2
    for i in range(1, k0 + 1):
        u, w = nxt, nxt + 1
        nxt += 2
        edges.append((0, u))
        edges.append((u, w))
        labels[u] = 2 * i
        labels[w] = 2 * K + 1 - 2 * i
    for i in range(k0 + 1, K + 1):
        u, w = nxt, nxt + 1
        nxt += 2
        edges.append((1, u))
        edges.append((u, w))
        labels[u] = 2 * K + 1 - 2 * i
        labels[w] = 2 * i
    for j in range(1, a + 1):
        dl = nxt
        nxt += 1
        edges.append((0, dl))
        labels[dl] = 2 * K + 1 + j
    assert verify_graceful_py(n, edges, labels)
    return n, edges, labels


# =========================================================================
# Theorem 3i (L3 / N3): Exact Rosa Locality Identity & Local Modular Lobster
#   Algebra (Unbounded Spine Length, Unbounded Branch Count k >= 1!)
#   In Rosa's alpha-labeling of C(c_0..c_L) with w_i := 1 + c_i:
#     f(v_{2r}) = sum_{j<r} w_{2j+1},  f(v_{2r+1}) = n - sum_{j<=r} w_{2j}.
#   For ANY 0 <= a < q < c <= L with a != c (mod 2), |V(C_{>c})| cancels:
#     |f(v_a) - f(v_c)| - d_q = sum_{a<i<=q, i==c} w_i - sum_{q<i<=c, i!=c} w_i.
#   Hence ANY chain of k >= 1 local modules separated by arbitrary caterpillar
#   spine segments (length >= 1, arbitrary direct leaf counts; length 1 shares
#   a spine vertex giving 2 independent stars on the same spine vertex!) is
#   graceful in O(n) time:
#     - ("twin", s):           attaches K_{1,s} to u and K_{1,s} to u'
#     - ("left", s, t)  (s<t): attaches K_{1,s} to u, inserts 0-leaf y, u' gets t-1 leaves
#     - ("right", t, s) (s<t): u gets t-1 leaves, inserts 0-leaf x, attaches K_{1,s} to u'
#     - ("depth3", c1, c2, c3): local 5-step depth-3 sub-caterpillar fold
# =========================================================================
def theorem_l3_modular_lobster_label(
    free_segments: Sequence[Sequence[int]],
    modules: Sequence[Tuple],
) -> Tuple[int, List[Tuple[int, int]], List[int]]:
    """O(n) Local Modular Lobster Algebra (Theorem L3) for arbitrary spine & arbitrary k modules."""
    k = len(modules)
    if len(free_segments) != k + 1 or any(len(seg) < 1 for seg in free_segments):
        raise ValueError("Require len(free_segments) == len(modules) + 1 and each segment non-empty")

    lc: List[int] = []
    cut_specs: List[Tuple[int, str, Tuple]] = []
    for j in range(k):
        lc.extend(free_segments[j])
        a_idx = len(lc) - 1
        mod = modules[j]
        kind = mod[0]
        if kind == "twin":
            s = mod[1]
            if s < 1:
                raise ValueError("twin module requires s >= 1")
            q = len(lc)
            lc.extend([s, s])
            cut_specs.append((q, "twin", (a_idx, q + 2)))
        elif kind == "left":
            s, t = mod[1], mod[2]
            if not (1 <= s < t):
                raise ValueError("left module requires 1 <= s < t")
            q = len(lc)
            lc.extend([s, t])
            cut_specs.append((q, "left", (a_idx, t - s)))
        elif kind == "right":
            t, s = mod[1], mod[2]
            if not (1 <= s < t):
                raise ValueError("right module requires 1 <= s < t")
            q = len(lc)
            lc.extend([t, s])
            cut_specs.append((q, "right", (q + 2, t - s)))
        elif kind == "depth3":
            c_m2, c_m1, c_q = mod[1], mod[2], mod[3]
            c_qp1 = c_m2 + c_q + 1
            q = len(lc) + 2
            lc.extend([c_m2, c_m1, c_q, c_qp1])
            cut_specs.append((q, "depth3", (a_idx, q + 2)))
        else:
            raise ValueError(f"Unknown Theorem L3 module: {mod}")
    lc.extend(free_segments[-1])

    n, edges, labels, _, spine_leaf_ids = build_rosa_caterpillar_exact(lc, parity_flip=0)
    val_to_v = {labels[v]: v for v in range(n)}
    removed = set()
    added: List[Tuple[int, int]] = []
    for q, kind, param in cut_specs:
        removed.add((q, q + 1))
        d_q = abs(labels[q] - labels[q + 1])
        if kind in ("twin", "depth3"):
            u, w = param
            assert abs(labels[u] - labels[w]) == d_q
            added.append((u, w))
        elif kind == "left":
            u, beta = param
            target_fy = (labels[q + 2] + beta) if (q % 2 == 1) else (labels[q + 2] - beta)
            y = val_to_v[target_fy]
            assert y in spine_leaf_ids[q + 1] and abs(labels[u] - labels[y]) == d_q
            added.append((u, y))
        elif kind == "right":
            w, alpha = param
            target_fx = (labels[q - 1] + alpha) if (q % 2 == 1) else (labels[q - 1] - alpha)
            x = val_to_v[target_fx]
            assert x in spine_leaf_ids[q] and abs(labels[x] - labels[w]) == d_q
            added.append((x, w))

    new_edges = [e for e in edges if e not in removed and (e[1], e[0]) not in removed]
    new_edges.extend(added)
    assert verify_graceful_py(n, new_edges, labels)
    return n, new_edges, labels


# =========================================================================
# Theorem N4: Closed-Form O(n) Bridged Double Subdivided Star Theorem
#   S(2^{k0}, 1^a) - P_d - S(2^{k1})  for d in {2, 3}, ALL k0 >= 1, k1 >= 1, a >= 0.
#   (Generalizes Theorem N2 [d=1] and eliminates the SOLE diam >= 6 miss across
#    all 13,188 free trees n <= 15: S(2^3) - v - S(2^3) at n=15!)
#
#   Proof (d=2, c0 - v - c1, K = k0 + k1, m = 2K + 2):
#     - Case 1 (not both k0, k1 odd): f(c0)=0, f(v)=2K+2, f(c1)=1 (bridge diffs 2K+2, 2K+1).
#       Partition {2..2K+1} into K pairs P_i = {2i, 2K+3-2i} (i=1..K).
#       Each P_i gives odd leaf diff |4i-(2K+3)| (bijecting onto {1,3,...,2K-1});
#       attached to c0=0 as (2i, 2K+3-2i) it gives even diff 2i, while attached to c1=1
#       as (2K+3-2i, 2i) it gives even diff 2(K+1-i). Choosing S of size k0 closed under
#       i <-> K+1-i (assigning midpoint (K+1)/2 to the odd side when K is odd) realizes
#       all even diffs {2,4,...,2K}. Direct leaves on c0=0 take {2K+3,...,2K+2+a}.
#     - Case 2 (k0, k1 both odd, k0 >= 3, K >= 4 even): Drop the 2 outer symmetric pairs
#       {P_1, P_2, P_{K-1}, P_K} and replace them + v by the constant 4-leg boundary gadget:
#         f(c0)=0, f(v)=2K+1, f(c1)=1 [diffs 2K+1, 2K],
#         3 legs on c0: (2K+2, 3) [2K+2, 2K-1], (2, 2K) [2, 2K-2], (4, 2K-1) [4, 2K-5],
#         1 leg  on c1: (2K-2, 5) [2K-3, 2K-7].
#       The remaining (K-4)/2 symmetric pairs {P_i, P_{K+1-i}} (3 <= i <= K-2) distribute
#       (k0-3)/2 to c0 and (k1-1)/2 to c1 identically to Case 1! Direct leaves on c0=0
#       take {2K+3,...,2K+2+a}.
#     - Case 3 (d=3, c0 - v1 - v2 - c1, m = 2K + 3): Identical pairing P_i = {2i, 2K+3-2i}:
#       Case 3a (not both odd): f(c0)=0, f(v1)=2K+3, f(v2)=1, f(c1)=2K+2 (c1 attaches to 2i).
#       Case 3b (both odd, k0>=3): f(c0)=0, f(v1)=2K+1, f(v2)=2, f(c1)=2K+2,
#         3 legs on c0: (2K+3, 1), (4, 2K-1), (2K-2, 5); 1 leg on c1: (2K, 3).
#     - Corner case (k0=1, k1>=3 odd, a>=1): Rule D1 gluing alpha-caterpillar
#       A = C(1, a, 0, ..., 0) (v_d at cut-distance 0) with Theorem 3c guest B = S(2^{k1}).
# =========================================================================
def bridged_double_s2k_label(
    k0: int, k1: int, d: int = 2, a: int = 0
) -> Tuple[int, List[Tuple[int, int]], List[int]]:
    """
    Constructive O(n) graceful labeling of S(2^{k0}, 1^a) - P_d - S(2^{k1})
    for d in {2, 3} and ALL k0 >= 1, k1 >= 1, a >= 0.
    Returns (n, edges, labels).
    """
    if d not in (2, 3):
        raise ValueError("bridged_double_s2k_label supports d in {2, 3}")
    if k0 < 1 or k1 < 1 or a < 0:
        raise ValueError("Require k0 >= 1, k1 >= 1, a >= 0")

    K = k0 + k1

    # Corner case k0 == 1, k1 == 1 (path P_{d+5} + a direct leaves on c0=0)
    if k0 == 1 and k1 == 1:
        if d == 2:
            edges = [(0, 1), (1, 2), (0, 3), (3, 4), (2, 5), (5, 6)]
            lab = [0, 6, 2, 5, 3, 1, 4]
            nxt = 7
        else:
            edges = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (3, 6), (6, 7)]
            lab = [0, 6, 1, 5, 7, 4, 3, 2]
            nxt = 8
        for t in range(a):
            edges.append((0, nxt))
            lab.append(nxt)
            nxt += 1
        return nxt, edges, lab

    # Corner case k0 == 1, k1 >= 3 odd, a >= 1: Rule D1 (cat C(1, a, 0...) + S(2^{k1}))
    if k0 == 1 and k1 % 2 == 1 and k1 >= 3 and a >= 1:
        # Host A = caterpillar C(1, a, 0, ..., 0) with spine 0 - 1 - ... - d:
        # v_0=0 (1 leaf w0), v_1=1 (a leaves), v_2..v_d (0 leaves); p = d + 2 + a
        p = d + 2 + a
        ae: List[Tuple[int, int]] = [(i, i + 1) for i in range(d)]
        al = [0] * p
        lo, hi = 0, p - 1
        nxt_a = d + 1
        lc = [1, a] + [0] * (d - 1)
        for i in range(d + 1):
            if i % 2 == 0:
                al[i] = lo
                lo += 1
                for _ in range(lc[i]):
                    ae.append((i, nxt_a))
                    al[nxt_a] = hi
                    hi -= 1
                    nxt_a += 1
            else:
                al[i] = hi
                hi -= 1
                for _ in range(lc[i]):
                    ae.append((i, nxt_a))
                    al[nxt_a] = lo
                    lo += 1
                    nxt_a += 1
        L = lo
        b = 2 * k1 + 1
        # S(2^{k1}) via Theorem 3c: vertex 0 is center (label 0)
        be = []
        gl = [0] * b
        for i in range(1, k1 + 1):
            u, w = 2 * i - 1, 2 * i
            be.append((0, u))
            be.append((u, w))
            gl[u] = 2 * i
            gl[w] = 2 * k1 + 1 - 2 * i
        # Dilate A by +b at cut L; bridge vertex is spine end v_d (index d)
        al_dil = [x if x < L else x + b for x in al]
        if al[d] == L - 1:
            gl_use = [(b - 1) - x for x in gl]
        else:
            assert al[d] == L
            gl_use = gl
        edges = ae + [(u + p, v + p) for u, v in be] + [(d, p)]
        lab = al_dil + [L + x for x in gl_use]
        return p + b, edges, lab

    # If k0 == 1, k1 >= 3 odd and a == 0, swap centers (isomorphic tree)
    if k0 % 2 == 1 and k1 % 2 == 1 and k0 < 3:
        k0, k1 = k1, k0

    edges: List[Tuple[int, int]] = [(i, i + 1) for i in range(d)]
    c1_idx = d
    nxt = d + 1

    if d == 2:
        if not (k0 % 2 == 1 and k1 % 2 == 1):
            lab = [0, 2 * K + 2, 1]
            S = set()
            if K % 2 == 1 and k0 % 2 == 1:
                S.add((K + 1) // 2)
            need_pairs = (k0 - len(S)) // 2
            for i in range(1, need_pairs + 1):
                S.add(i)
                S.add(K + 1 - i)
            for i in range(1, K + 1):
                if i in S:
                    edges.append((0, nxt))
                    edges.append((nxt, nxt + 1))
                    lab.extend([2 * i, 2 * K + 3 - 2 * i])
                else:
                    edges.append((c1_idx, nxt))
                    edges.append((nxt, nxt + 1))
                    lab.extend([2 * K + 3 - 2 * i, 2 * i])
                nxt += 2
        else:
            lab = [0, 2 * K + 1, 1]
            for u, w in ((2 * K + 2, 3), (2, 2 * K), (4, 2 * K - 1)):
                edges.append((0, nxt))
                edges.append((nxt, nxt + 1))
                lab.extend([u, w])
                nxt += 2
            edges.append((c1_idx, nxt))
            edges.append((nxt, nxt + 1))
            lab.extend([2 * K - 2, 5])
            nxt += 2
            need_pairs_0 = (k0 - 3) // 2
            S = set()
            for t in range(need_pairs_0):
                i = 3 + t
                S.add(i)
                S.add(K + 1 - i)
            for i in range(3, K - 1):
                if i in S:
                    edges.append((0, nxt))
                    edges.append((nxt, nxt + 1))
                    lab.extend([2 * i, 2 * K + 3 - 2 * i])
                else:
                    edges.append((c1_idx, nxt))
                    edges.append((nxt, nxt + 1))
                    lab.extend([2 * K + 3 - 2 * i, 2 * i])
                nxt += 2
    else:  # d == 3
        if not (k0 % 2 == 1 and k1 % 2 == 1):
            lab = [0, 2 * K + 3, 1, 2 * K + 2]
            S = set()
            if K % 2 == 1 and k0 % 2 == 1:
                S.add((K + 1) // 2)
            need_pairs = (k0 - len(S)) // 2
            for i in range(1, need_pairs + 1):
                S.add(i)
                S.add(K + 1 - i)
            for i in range(1, K + 1):
                parent = 0 if i in S else c1_idx
                edges.append((parent, nxt))
                edges.append((nxt, nxt + 1))
                lab.extend([2 * i, 2 * K + 3 - 2 * i])
                nxt += 2
        else:
            lab = [0, 2 * K + 1, 2, 2 * K + 2]
            for u, w in ((2 * K + 3, 1), (4, 2 * K - 1), (2 * K - 2, 5)):
                edges.append((0, nxt))
                edges.append((nxt, nxt + 1))
                lab.extend([u, w])
                nxt += 2
            edges.append((c1_idx, nxt))
            edges.append((nxt, nxt + 1))
            lab.extend([2 * K, 3])
            nxt += 2
            need_pairs_0 = (k0 - 3) // 2
            S = set()
            for t in range(need_pairs_0):
                i = 3 + t
                S.add(i)
                S.add(K + 1 - i)
            for i in range(3, K - 1):
                parent = 0 if i in S else c1_idx
                edges.append((parent, nxt))
                edges.append((nxt, nxt + 1))
                lab.extend([2 * i, 2 * K + 3 - 2 * i])
                nxt += 2

    # Direct leaves on c0 = 0
    for t in range(a):
        edges.append((0, nxt))
        lab.append(2 * K + d + 1 + t)
        nxt += 1

    return nxt, edges, lab


# =========================================================================
# Lemma O1: Universal 0 -> 1 Two-Leg Lift
#   Given ANY graceful tree (B, r) of order n_B with g(r) = 0, attaching a
#   pendant 2-leg r - u - w at r yields an exact O(n) graceful labeling f
#   of order n = n_B + 2 with f(r) = 1:
#       f(v) = g(v) + 1  for v in V(B),
#       f(u) = n_B + 1,   f(w) = 0.
#   Immediate corollaries: O(n) f(r)=1 constructions for S(2^k, 1^c) at center,
#   S(2^{k0}, 1^a)-P_d-S(2^{k1}) (d in {1,2,3}, k0 >= 2) at center c_0, etc.
# =========================================================================
def two_leg_lift_0_to_1_label(
    n_b: int,
    edges_b: Sequence[Tuple[int, int]],
    labels_b: Sequence[int],
    r: int,
) -> Tuple[int, List[Tuple[int, int]], List[int], int]:
    """
    Universal 0 -> 1 Two-Leg Lift (Lemma O1).

    Input:
      (n_b, edges_b, labels_b, r) where `labels_b` is a graceful labeling of B
      with `labels_b[r] == 0` (if `labels_b[r] == n_b - 1`, automatically
      complements first so g(r) = 0).
    Output:
      (n, edges, labels, r) for T = B with a pendant 2-leg (r - u - w)
      attached at r, where n = n_b + 2 and labels[r] == 1.
    """
    if labels_b[r] == n_b - 1:
        g = [(n_b - 1) - x for x in labels_b]
    else:
        g = list(labels_b)
    if g[r] != 0:
        raise ValueError(f"two_leg_lift_0_to_1_label requires g(r) in {{0, n_b-1}}, got {labels_b[r]}")
    u_idx = n_b
    w_idx = n_b + 1
    edges = list(edges_b) + [(r, u_idx), (u_idx, w_idx)]
    lab = [x + 1 for x in g] + [n_b + 1, 0]
    return n_b + 2, edges, lab, r


# =========================================================================
# Theorem O2: Complete 5-Orbit Universal f(r)=1 Theorem for S(2^k)^+
#   For EVERY k >= 2 (even order n = 2k + 2) and EVERY ONE of the 5 vertex
#   automorphism orbits of S(2^k)^+:
#     1. "center"     (r = c)       : complement of Theorem 3c+ (s2k_plus_t_label)
#     2. "heavy_mid"  (r = u_1)     : Theorem 3f (s2k_plus_u1_f1_label)
#     3. "normal_mid" (r = u_2)     : 3-line c=2k boundary-pair formula (ALL k >= 3; k=2 explicit)
#     4. "heavy_leaf" (r = w_{1,1}) : +2-shift of Theorem 3c for S(2^{k-1}) + heavy claw {2k+1, 1, 0}
#     5. "normal_leaf"(r = w_k)     : direct Theorem 3c+ (s2k_plus_t_label)
#   produces an explicit O(n) graceful labeling f with f(r) = 1.
# =========================================================================
def s2k_plus_all_orbits_f1_label(
    k: int, orbit: str
) -> Tuple[int, List[Tuple[int, int]], List[int], int]:
    """
    Closed-form O(n) graceful labeling of S(2^k)^+ (k >= 2, n = 2k + 2) with f(r) = 1
    for ANY of its 5 root orbits:
      orbit in {"center", "heavy_mid", "normal_mid", "heavy_leaf", "normal_leaf"}.

    Canonical vertex layout of S(2^k)^+:
      0 = center c
      1 = heavy mid u_1, with leaves 2 = w_{1,1} and 3 = w_{1,2}
      For j = 2..k: mid vertex 2j = u_j, leaf 2j+1 = w_j.
    Returns (n, edges, labels, root_idx) with labels[root_idx] == 1.
    """
    if k < 2:
        raise ValueError(f"k must be >= 2 for S(2^k)^+, got {k}")
    n = 2 * k + 2
    m = n - 1  # 2k + 1

    if orbit == "heavy_mid":
        n0, edges, lab = s2k_plus_u1_f1_label(k)
        return n0, edges, lab, 1

    if orbit == "center":
        n0, edges, lab = s2k_plus_t_label(k, 1)
        # In s2k_plus_t_label(k, 1): vertex 0 is center with label 2k = m - 1 -> complement gives f(0) = 1!
        comp = [m - x for x in lab]
        return n0, edges, comp, 0

    if orbit == "normal_leaf":
        n0, edges, lab = s2k_plus_t_label(k, 1)
        # In s2k_plus_t_label(k, 1): last normal leg leaf (vertex 2k+1? find normal leaf with label 1)
        # Specifically: leg 1 is heavy (u_1 = 1, leaves 2, 3); legs 2..k have leaves 2j+1.
        # In s2k_plus_t_label(k, 1), normal leaf w_k has label 2k - 1 - 2(k-1) = 1 directly!
        r_idx = lab.index(1)
        return n0, edges, lab, r_idx

    # Build canonical edges for orbits 3 and 4
    edges: List[Tuple[int, int]] = [(0, 1), (1, 2), (1, 3)]
    for j in range(2, k + 1):
        u = 2 * j
        edges.append((0, u))
        edges.append((u, u + 1))

    if orbit == "heavy_leaf":
        # Shift Theorem 3c for S(2^{k-1}) by +2 on {2, ..., 2k}:
        #   f(c) = 2; for i = 1..k-1: f(u_{i+1}) = 2 + 2i, f(w_{i+1}) = 2k + 1 - 2i
        # Attach heavy leg: f(u_1) = 2k + 1 (diff 2k-1), f(w_{1,1}) = 1 (diff 2k), f(w_{1,2}) = 0 (diff 2k+1).
        lab = [0] * n
        lab[0] = 2
        lab[1] = 2 * k + 1
        lab[2] = 1
        lab[3] = 0
        for i in range(1, k):
            u = 2 * (i + 1)
            lab[u] = 2 + 2 * i
            lab[u + 1] = 2 * k + 1 - 2 * i
        return n, edges, lab, 2

    if orbit == "normal_mid":
        lab = [0] * n
        if k == 2:
            # Explicit base case k = 2 (n = 6, m = 5):
            # c = 3, u_1 = 0, w_{1,1} = 5, w_{1,2} = 4, u_2 = 1, w_2 = 2 -> diffs {3, 5, 4, 2, 1}
            lab[0] = 3
            lab[1] = 0
            lab[2] = 5
            lab[3] = 4
            lab[4] = 1
            lab[5] = 2
            return n, edges, lab, 4
        # Universal 3-line formula for ALL k >= 3 (ZERO parity splits!):
        #   c = 2k, u_1 = 0, w_{1,1} = 2k+1, w_{1,2} = 2,
        #   u_2 = 1, w_2 = 2k-1,
        #   u_3 = 3, w_3 = 2k-2,
        #   for i = 2..k-2: u_{i+2} = 2i, w_{i+2} = 2k + 1 - 2i.
        lab[0] = 2 * k
        lab[1] = 0
        lab[2] = 2 * k + 1
        lab[3] = 2
        lab[4] = 1
        lab[5] = 2 * k - 1
        lab[6] = 3
        lab[7] = 2 * k - 2
        for i in range(2, k - 1):
            u = 2 * (i + 2)
            lab[u] = 2 * i
            lab[u + 1] = 2 * k + 1 - 2 * i
        return n, edges, lab, 4

    raise ValueError(
        f"Unknown orbit {orbit!r}; expected one of "
        f"('center', 'heavy_mid', 'normal_mid', 'heavy_leaf', 'normal_leaf')"
    )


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
