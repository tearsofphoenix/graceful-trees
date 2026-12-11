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
# Theorem 3b: Exact O(n) One-Cut Rosa-Path Transfer for ALL 3-Leg Spiders S(a, c, c)
#   Given S(a, c, c) (two equal legs of length c >= 1 and one arbitrary leg a >= 1,
#   m = a + 2c):
#     1. Label P_{m+1} = (v_0, ..., v_m) via Rosa's alternating path labeling:
#          f(v_{2j}) = j,   f(v_{2j+1}) = m - j.
#     2. Delete edge (v_{a+c}, v_{a+c+1}) (exact difference = c) and add edge
#        (v_a, v_m) (exact difference = c because a === m (mod 2)!).
#     3. Vertex v_a becomes the center with 3 legs of lengths a, c, and c!
# =========================================================================
def spider_acc_constructive_label(n: int, edges: Sequence[Tuple[int, int]]) -> Optional[List[int]]:
    if n < 7:
        return None
    adj = build_adj(n, edges)
    branch_verts = [u for u in range(n) if len(adj[u]) >= 3]
    if len(branch_verts) != 1:
        return None
    center = branch_verts[0]
    if len(adj[center]) != 3:
        return None

    # Extract the 3 leg paths starting from center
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

    # Check if two legs have equal length c
    lens = [len(L) for L in legs]
    a_idx = -1
    if lens[0] == lens[1]:
        a_idx, b_idx, c_idx = 2, 0, 1
    elif lens[0] == lens[2]:
        a_idx, b_idx, c_idx = 1, 0, 2
    elif lens[1] == lens[2]:
        a_idx, b_idx, c_idx = 0, 1, 2
    else:
        return None

    leg_a = legs[a_idx]  # length a, ordered center -> tip
    leg_b = legs[b_idx]  # length c, ordered center -> tip
    leg_c = legs[c_idx]  # length c, ordered center -> tip
    m = n - 1

    # Map vertices of S(a, c, c) to positions 0..m on the Rosa path:
    #   v_0 .. v_{a-1}: leg_a reversed (tip -> near center)
    #   v_a           : center
    #   v_{a+1}..v_{a+c}: leg_b (near center -> tip)
    #   v_{a+c+1}..v_m  : leg_c reversed (tip -> near center, so v_m is adjacent to center v_a!)
    path_verts = list(reversed(leg_a)) + [center] + list(leg_b) + list(reversed(leg_c))
    assert len(path_verts) == n

    labels = [-1] * n
    for k, u in enumerate(path_verts):
        if k % 2 == 0:
            labels[u] = k // 2
        else:
            labels[u] = m - (k // 2)

    assert verify_graceful_py(n, edges, labels), "S(a,c,c) One-Cut Transfer formula failed!"
    return labels


# =========================================================================
# Theorem 4: Unified Recursive Constructive Prover
#   Attempts to prove T is graceful purely via constructive theorems:
#     1. Rosa Caterpillar alpha-labeling
#     2. Exact One-Cut Rosa-Path Transfer for 3-leg spiders S(a, c, c)
#     3. Recursive KRT Rooted-Product Decomposition (T = T0 o_r H)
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

    # 2. Exact One-Cut Rosa-Path Transfer for 3-leg spiders S(a, c, c)
    lab = spider_acc_constructive_label(n, edges)
    if lab is not None:
        return lab, f"One-Cut Rosa-Path Transfer for 3-Leg Spider S(a,c,c) (n={n})"

    # 3. Recursive Koh-Rogers-Tan (1979) Rooted Product Decomposition T = T0 o_r H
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
