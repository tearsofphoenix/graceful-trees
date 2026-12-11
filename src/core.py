"""
core.py — Core Tree Data Structures, ctypes C Engine Bridge, Independent Verifier,
Tree Family Generators, and Structural Invariant Extractors.
"""
from __future__ import annotations

import ctypes
import math
import os
import platform
import random
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Load C shared library
_LIB_EXT = "dylib" if platform.system() == "Darwin" else "so"
_LIB_PATH = Path(__file__).resolve().parent.parent / "c_engine" / f"libgraceful.{_LIB_EXT}"
_lib = ctypes.CDLL(str(_LIB_PATH))

_c_int_p = ctypes.POINTER(ctypes.c_int)

_lib.verify_graceful_exact.argtypes = [ctypes.c_int, _c_int_p, _c_int_p, _c_int_p]
_lib.verify_graceful_exact.restype = ctypes.c_int

_lib.is_alpha_labeling.argtypes = [ctypes.c_int, _c_int_p, _c_int_p, _c_int_p]
_lib.is_alpha_labeling.restype = ctypes.c_int

_lib.solve_graceful_tree.argtypes = [
    ctypes.c_int, _c_int_p, _c_int_p, _c_int_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_uint64, _c_int_p,
]
_lib.solve_graceful_tree.restype = ctypes.c_int

_lib.solve_graceful_tabu_only.argtypes = [
    ctypes.c_int, _c_int_p, _c_int_p, _c_int_p,
    ctypes.c_int, ctypes.c_uint64, _c_int_p,
]
_lib.solve_graceful_tabu_only.restype = ctypes.c_int

_lib.evaluate_labeling_energy.argtypes = [
    ctypes.c_int, _c_int_p, _c_int_p, _c_int_p, _c_int_p,
]
_lib.evaluate_labeling_energy.restype = ctypes.c_int

_lib.enumerate_free_trees.argtypes = [ctypes.c_int, _c_int_p, _c_int_p, ctypes.c_int]
_lib.enumerate_free_trees.restype = ctypes.c_int

# Exact OEIS A000055 counts for reference
OEIS_A000055 = {
    1: 1, 2: 1, 3: 1, 4: 2, 5: 3, 6: 6, 7: 11, 8: 23, 9: 47, 10: 106,
    11: 235, 12: 551, 13: 1301, 14: 3159, 15: 7741, 16: 19320, 17: 48629,
    18: 123867, 19: 317955, 20: 823065, 21: 2144505, 22: 5623756,
}


def edges_to_arrays(edges: Sequence[Tuple[int, int]]):
    m = len(edges)
    eu = (ctypes.c_int * m)(*[e[0] for e in edges])
    ev = (ctypes.c_int * m)(*[e[1] for e in edges])
    return eu, ev


def verify_graceful_py(n: int, edges: Sequence[Tuple[int, int]], labels: Sequence[int]) -> bool:
    """Independent pure-Python exact verifier for graceful tree labelings."""
    if n <= 0 or len(labels) != n or len(edges) != n - 1:
        return False
    if n == 1:
        return labels[0] == 0
    # Check bijection on vertices {0..n-1}
    if set(labels) != set(range(n)):
        return False
    # Check tree connectivity
    adj = [[] for _ in range(n)]
    for u, v in edges:
        if not (0 <= u < n and 0 <= v < n) or u == v:
            return False
        adj[u].append(v)
        adj[v].append(u)
    vis = [False] * n
    q = deque([0])
    vis[0] = True
    seen = 1
    while q:
        u = q.popleft()
        for v in adj[u]:
            if not vis[v]:
                vis[v] = True
                seen += 1
                q.append(v)
    if seen != n:
        return False
    # Check edge difference bijection {1..n-1}
    diffs = {abs(labels[u] - labels[v]) for u, v in edges}
    return diffs == set(range(1, n))


def verify_graceful_c(n: int, edges: Sequence[Tuple[int, int]], labels: Sequence[int]) -> bool:
    eu, ev = edges_to_arrays(edges)
    lab = (ctypes.c_int * n)(*labels)
    return bool(_lib.verify_graceful_exact(n, eu, ev, lab))


def is_alpha_c(n: int, edges: Sequence[Tuple[int, int]], labels: Sequence[int]) -> bool:
    eu, ev = edges_to_arrays(edges)
    lab = (ctypes.c_int * n)(*labels)
    return bool(_lib.is_alpha_labeling(n, eu, ev, lab))


def solve_graceful_c(
    n: int,
    edges: Sequence[Tuple[int, int]],
    bt_budget: int = 5000,
    tabu_budget: int = 500000,
    seed: int = 42,
) -> Tuple[int, Optional[List[int]], int]:
    """
    Call C multi-stage solver.
    Returns (stage, labels_or_None, work_units).
    stage: 0=fail, 1=caterpillar, 2=backtrack, 3=tabu_sa
    """
    eu, ev = edges_to_arrays(edges)
    out = (ctypes.c_int * n)()
    work = ctypes.c_int(0)
    stage = _lib.solve_graceful_tree(
        n, eu, ev, out, bt_budget, tabu_budget, ctypes.c_uint64(seed), ctypes.byref(work)
    )
    if stage > 0:
        return stage, list(out), work.value
    return 0, None, work.value


def solve_tabu_only_c(
    n: int,
    edges: Sequence[Tuple[int, int]],
    tabu_budget: int = 500000,
    seed: int = 42,
) -> Tuple[bool, Optional[List[int]], int]:
    eu, ev = edges_to_arrays(edges)
    out = (ctypes.c_int * n)()
    steps = ctypes.c_int(0)
    ok = _lib.solve_graceful_tabu_only(
        n, eu, ev, out, tabu_budget, ctypes.c_uint64(seed), ctypes.byref(steps)
    )
    if ok:
        return True, list(out), steps.value
    return False, None, steps.value


def evaluate_energy_c(n: int, edges: Sequence[Tuple[int, int]], labels: Sequence[int]) -> Tuple[int, int]:
    """Returns (quadratic_energy, missing_diffs)."""
    eu, ev = edges_to_arrays(edges)
    lab = (ctypes.c_int * n)(*labels)
    miss = ctypes.c_int(0)
    eq = _lib.evaluate_labeling_energy(n, eu, ev, lab, ctypes.byref(miss))
    return eq, miss.value


def enumerate_free_trees_c(n: int, max_trees: Optional[int] = None) -> List[List[Tuple[int, int]]]:
    """Enumerate all non-isomorphic free trees of order n via C engine."""
    if n == 1:
        return [[]]
    cap = max_trees if max_trees is not None else OEIS_A000055.get(n, 2_000_000)
    m = n - 1
    out_eu = np.empty(cap * m, dtype=np.int32)
    out_ev = np.empty(cap * m, dtype=np.int32)
    cnt = _lib.enumerate_free_trees(
        n,
        out_eu.ctypes.data_as(_c_int_p),
        out_ev.ctypes.data_as(_c_int_p),
        cap,
    )
    trees = []
    for i in range(cnt):
        base = i * m
        edges = [(int(out_eu[base + j]), int(out_ev[base + j])) for j in range(m)]
        trees.append(edges)
    return trees


# =========================================================================
# Tree Adjacency, Bipartition, Invariants & Structural Features
# =========================================================================
def build_adj(n: int, edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    return adj


def bipartition(n: int, adj: List[List[int]]) -> List[int]:
    color = [-1] * n
    color[0] = 0
    q = deque([0])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if color[v] == -1:
                color[v] = 1 - color[u]
                q.append(v)
    return color


def bfs_dist(n: int, adj: List[List[int]], start: int) -> Tuple[List[int], List[int]]:
    dist = [-1] * n
    parent = [-1] * n
    dist[start] = 0
    q = deque([start])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                parent[v] = u
                q.append(v)
    return dist, parent


def tree_diameter_path(n: int, adj: List[List[int]]) -> List[int]:
    if n <= 1:
        return [0]
    d0, _ = bfs_dist(n, adj, 0)
    a = max(range(n), key=lambda u: d0[u])
    da, pa = bfs_dist(n, adj, a)
    b = max(range(n), key=lambda u: da[u])
    path = []
    cur = b
    while cur != -1:
        path.append(cur)
        cur = pa[cur]
    path.reverse()
    return path


def is_caterpillar(n: int, adj: List[List[int]]) -> bool:
    if n <= 3:
        return True
    for u in range(n):
        if len(adj[u]) > 1:
            nonleaf_nbrs = sum(1 for v in adj[u] if len(adj[v]) > 1)
            if nonleaf_nbrs > 2:
                return False
    return True


def is_lobster(n: int, adj: List[List[int]]) -> bool:
    """A tree is a lobster iff removing all leaves produces a caterpillar."""
    if n <= 4:
        return True
    nonleaves = [u for u in range(n) if len(adj[u]) > 1]
    if len(nonleaves) <= 3:
        return True
    idx_map = {u: i for i, u in enumerate(nonleaves)}
    sub_adj = [[] for _ in nonleaves]
    for u in nonleaves:
        for v in adj[u]:
            if v in idx_map:
                sub_adj[idx_map[u]].append(idx_map[v])
    return is_caterpillar(len(nonleaves), sub_adj)


def tree_invariants(n: int, edges: Sequence[Tuple[int, int]]) -> Dict[str, float]:
    adj = build_adj(n, edges)
    degs = [len(adj[u]) for u in range(n)]
    diam_path = tree_diameter_path(n, adj)
    diam = len(diam_path) - 1
    col = bipartition(n, adj)
    c0 = sum(1 for c in col if c == 0)
    c1 = n - c0
    leaves = sum(1 for d in degs if d == 1)
    branch_pts = sum(1 for d in degs if d >= 3)
    # Distance to caterpillar: count of vertices at distance >= 2 from diameter spine
    spine_set = set(diam_path)
    dist_spine = [-1] * n
    q = deque(diam_path)
    for u in diam_path:
        dist_spine[u] = 0
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist_spine[v] == -1:
                dist_spine[v] = dist_spine[u] + 1
                q.append(v)
    non_cat_verts = sum(1 for d in dist_spine if d >= 2)
    max_dist_spine = max(dist_spine) if dist_spine else 0
    return {
        "n": n,
        "diameter": diam,
        "max_deg": max(degs) if degs else 0,
        "leaves": leaves,
        "leaf_ratio": leaves / max(1, n),
        "branch_pts": branch_pts,
        "bipartite_imbalance": abs(c0 - c1) / max(1, n),
        "non_cat_verts": non_cat_verts,
        "max_dist_spine": max_dist_spine,
        "is_caterpillar": int(is_caterpillar(n, adj)),
        "is_lobster": int(is_lobster(n, adj)),
    }


def alpha_defect(n: int, edges: Sequence[Tuple[int, int]], labels: Sequence[int]) -> int:
    """
    Compute the alpha-defect of a graceful labeling:
    The minimum number of edges (u, v) whose orientation violates a bipartite threshold k
    (i.e., with color[u]=0, color[v]=1, either count(label[u] > label[v]) or count(label[u] < label[v])).
    Note: An alpha-labeling has defect 0 AND max(A) < min(B) (or vice versa).
    Here we compute the strict bipartite-separation violation count:
    min over k in 0..n-1 and orientation s in {0,1} of misclassified vertices across threshold k!
    """
    adj = build_adj(n, edges)
    col = bipartition(n, adj)
    a_labs = sorted(labels[u] for u in range(n) if col[u] == 0)
    b_labs = sorted(labels[u] for u in range(n) if col[u] == 1)
    # Minimal vertex swaps / misclassifications for A < B:
    # A should occupy {0..|A|-1}, B should occupy {|A|..n-1}
    na = len(a_labs)
    nb = len(b_labs)
    # Misplaced vertices in A (have label >= na) equals misplaced vertices in B (have label < na)
    def_ab = sum(1 for x in a_labs if x >= na)
    # Misplaced vertices for B < A: B occupies {0..nb-1}
    def_ba = sum(1 for x in b_labs if x >= nb)
    return min(def_ab, def_ba)


# =========================================================================
# Rich Tree Family Generators (scales effortlessly to n = 100, 200+)
# =========================================================================
def gen_random_prufer(n: int, rng: random.Random) -> List[Tuple[int, int]]:
    """Uniform random labeled tree via Prüfer code."""
    if n <= 1:
        return []
    if n == 2:
        return [(0, 1)]
    code = [rng.randrange(n) for _ in range(n - 2)]
    deg = [1] * n
    for x in code:
        deg[x] += 1
    import heapq
    leaves = [i for i in range(n) if deg[i] == 1]
    heapq.heapify(leaves)
    edges = []
    for x in code:
        u = heapq.heappop(leaves)
        edges.append((u, x))
        deg[u] -= 1
        deg[x] -= 1
        if deg[x] == 1:
            heapq.heappush(leaves, x)
    u = heapq.heappop(leaves)
    v = heapq.heappop(leaves)
    edges.append((u, v))
    return edges


def gen_path(n: int) -> List[Tuple[int, int]]:
    return [(i, i + 1) for i in range(n - 1)]


def gen_star(n: int) -> List[Tuple[int, int]]:
    return [(0, i) for i in range(1, n)]


def gen_caterpillar(n: int, rng: random.Random, spine_frac: float = 0.4) -> List[Tuple[int, int]]:
    k = max(2, min(n, int(round(n * spine_frac))))
    edges = [(i, i + 1) for i in range(k - 1)]
    for v in range(k, n):
        p = rng.randrange(k)
        edges.append((p, v))
    return edges


def gen_spider(leg_lengths: Sequence[int]) -> Tuple[int, List[Tuple[int, int]]]:
    """Center 0 with legs of given lengths."""
    edges = []
    nxt = 1
    for L in leg_lengths:
        prev = 0
        for _ in range(L):
            edges.append((prev, nxt))
            prev = nxt
            nxt += 1
    return nxt, edges


def gen_lobster(n: int, rng: random.Random, spine_len: Optional[int] = None, max_deg: int = 99) -> List[Tuple[int, int]]:
    """Generate a lobster tree on n vertices (all vertices within distance <= 2 of spine)."""
    if n <= 3:
        return gen_path(n)
    k = spine_len if spine_len is not None else max(2, min(n // 3, int(n * 0.25)))
    k = max(2, min(k, n))
    edges = [(i, i + 1) for i in range(k - 1)]
    deg = [0] * n
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    dist1 = []
    cur = k
    while cur < n:
        # Either attach to spine (dist 1) or to a dist-1 node (dist 2)
        attach_to_d1 = dist1 and rng.random() < 0.6
        if attach_to_d1:
            cands = [u for u in dist1 if deg[u] < max_deg]
            if cands:
                p = rng.choice(cands)
                edges.append((p, cur))
                deg[p] += 1
                deg[cur] += 1
                cur += 1
                continue
        cands = [u for u in range(k) if deg[u] < max_deg]
        if not cands:
            cands = [u for u in dist1 if deg[u] < max_deg]
        if not cands:
            # Fallback: allow degree overflow on a spine node
            p = rng.randrange(k)
        else:
            p = rng.choice(cands)
        edges.append((p, cur))
        deg[p] += 1
        deg[cur] += 1
        if p < k:
            dist1.append(cur)
        cur += 1
    return edges


def gen_kary_tree(n: int, k: int = 2) -> List[Tuple[int, int]]:
    """Complete/balanced k-ary tree on n vertices."""
    edges = []
    for i in range(1, n):
        p = (i - 1) // k
        edges.append((p, i))
    return edges


def gen_firecracker(num_stars: int, star_size: int) -> Tuple[int, List[Tuple[int, int]]]:
    """Firecracker F(num_stars, star_size): num_stars copies of K_{1, star_size-1} linked by one leaf each."""
    edges = []
    prev_leaf = -1
    nxt = 0
    for s in range(num_stars):
        center = nxt
        nxt += 1
        first_leaf = nxt
        for _ in range(star_size - 1):
            edges.append((center, nxt))
            nxt += 1
        if prev_leaf != -1:
            edges.append((prev_leaf, first_leaf))
        prev_leaf = first_leaf
    return nxt, edges


def gen_banana(num_stars: int, star_size: int) -> Tuple[int, List[Tuple[int, int]]]:
    """Banana tree B(num_stars, star_size): connect one leaf of each star to a common apex vertex 0."""
    edges = []
    apex = 0
    nxt = 1
    for _ in range(num_stars):
        center = nxt
        nxt += 1
        first_leaf = nxt
        for _ in range(star_size - 1):
            edges.append((center, nxt))
            nxt += 1
        edges.append((apex, first_leaf))
    return nxt, edges


def gen_random_bounded_deg_tree(n: int, max_deg: int, rng: random.Random) -> List[Tuple[int, int]]:
    """Random tree with maximum degree <= max_deg (e.g. max_deg=3 subcubic trees!)."""
    edges = []
    deg = [0] * n
    avail = [0]
    for v in range(1, n):
        p = rng.choice(avail)
        edges.append((p, v))
        deg[p] += 1
        deg[v] += 1
        if deg[p] >= max_deg:
            avail.remove(p)
        if deg[v] < max_deg:
            avail.append(v)
    return edges


def gen_broom(n: int, handle_len: int) -> List[Tuple[int, int]]:
    """Path of length handle_len with remaining vertices as star leaves at one end."""
    handle_len = max(1, min(n - 1, handle_len))
    edges = [(i, i + 1) for i in range(handle_len - 1)]
    tip = handle_len - 1
    for v in range(handle_len, n):
        edges.append((tip, v))
    return edges


def gen_olive_tree(k: int) -> Tuple[int, List[Tuple[int, int]]]:
    """Olive tree O_k: spider with leg lengths 1, 2, ..., k (n = 1 + k(k+1)/2)."""
    return gen_spider(list(range(1, k + 1)))


def gen_double_star_subdivided(n: int, rng: random.Random) -> List[Tuple[int, int]]:
    """Two hubs connected by a path, each hub having subdivided branches (known hard family)."""
    bridge = max(2, min(n // 5, 6))
    edges = [(i, i + 1) for i in range(bridge - 1)]
    hubs = [0, bridge - 1]
    cur = bridge
    while cur < n:
        h = hubs[cur % 2]
        leg = rng.randint(1, min(4, n - cur))
        prev = h
        for _ in range(leg):
            edges.append((prev, cur))
            prev = cur
            cur += 1
    return edges
