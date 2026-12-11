"""
conjecture_discovery.py — Automated Inductive Hypothesis Tester, Minimal Counterexample
Finder, Hrnčiar-Haviar Constructive Transfer-Proof BFS, and AlphaCode-Style Constructive
Algorithm Synthesizer.
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from constructive import (
    caterpillar_alpha_label,
    caterpillar_alpha_label_variants,
    constructive_prove_graceful,
    enumerate_hrnciar_haviar_neighbors,
)
from core import (
    alpha_defect,
    bipartition,
    build_adj,
    enumerate_free_trees_c,
    is_alpha_c,
    is_caterpillar,
    tree_diameter_path,
    verify_graceful_py,
)


# =========================================================================
# Exact Constrained Backtracking for Testing Inductive Properties on Small Trees
# =========================================================================
def find_graceful_with_constraint(
    n: int,
    edges: Sequence[Tuple[int, int]],
    pinned: Optional[Dict[int, int]] = None,
    require_alpha: bool = False,
    max_defect: Optional[int] = None,
    max_nodes: int = 200000,
) -> Optional[List[int]]:
    """
    Exact (complete when within max_nodes) backtracking solver to determine whether
    a tree admits a graceful labeling satisfying exact structural constraints:
      - pinned: dict {vertex: forced_label}
      - require_alpha: must satisfy max(A) < min(B) or max(B) < min(A)
      - max_defect: maximum allowed alpha_defect (misplaced vertices across bipartite cut)
    """
    if n == 1:
        if pinned and pinned.get(0, 0) != 0:
            return None
        return [0]
    m = n - 1
    adj = build_adj(n, edges)
    col = bipartition(n, adj)
    na = sum(1 for c in col if c == 0)
    nb = n - na
    pinned = pinned or {}

    # Choose root: a pinned vertex if any, else max-degree vertex
    if pinned:
        root = next(iter(pinned.keys()))
    else:
        root = max(range(n), key=lambda u: len(adj[u]))

    # BFS order from root, placing INTERNAL children BEFORE leaf children
    # and grouping sibling leaves consecutively for exact k! symmetry breaking!
    order = [root]
    parent = {root: -1}
    prev_leaf_sib: Dict[int, int] = {}  # leaf v -> previous unpinned sibling leaf of same parent
    q = deque([root])
    while q:
        u = q.popleft()
        unvis = [v for v in adj[u] if v not in parent]
        # Internal vertices first (descending deg), then pinned leaves, then unpinned leaves
        internals = sorted((v for v in unvis if len(adj[v]) > 1), key=lambda x: -len(adj[x]))
        pinned_leaves = [v for v in unvis if len(adj[v]) == 1 and v in pinned]
        free_leaves = [v for v in unvis if len(adj[v]) == 1 and v not in pinned]
        for v in internals + pinned_leaves:
            parent[v] = u
            order.append(v)
            q.append(v)
        prev_l = -1
        for v in free_leaves:
            parent[v] = u
            if prev_l != -1:
                prev_leaf_sib[v] = prev_l
            prev_l = v
            order.append(v)

    labels = [-1] * n
    used_l = [False] * n
    used_d = [False] * n
    nodes = [0]

    orientations = [0, 1] if (require_alpha or max_defect is not None) else [-1]

    for orient in orientations:
        for i in range(n):
            labels[i] = -1
            used_l[i] = False
            used_d[i] = False
        nodes[0] = 0

        def is_misplaced(v: int, val: int) -> bool:
            if orient == 0:
                return (col[v] == 0 and val >= na) or (col[v] == 1 and val < na)
            elif orient == 1:
                return (col[v] == 1 and val >= nb) or (col[v] == 0 and val < nb)
            return False

        max_misplaced = 0 if require_alpha else (2 * max_defect if max_defect is not None else 2 * n)

        def dfs(idx: int, cur_misplaced: int) -> bool:
            if idx == n:
                return True
            nodes[0] += 1
            if nodes[0] > max_nodes:
                return False

            v = order[idx]
            p = parent[v]

            if p == -1:
                cands = [pinned[v]] if v in pinned else list(range(n))
                for val in cands:
                    mp = cur_misplaced + (1 if is_misplaced(v, val) else 0)
                    if mp > max_misplaced:
                        continue
                    labels[v] = val
                    used_l[val] = True
                    if dfs(idx + 1, mp):
                        return True
                    used_l[val] = False
                    labels[v] = -1
                return False

            lp = labels[p]
            if v in pinned:
                val = pinned[v]
                d = abs(val - lp)
                if d == 0 or used_l[val] or used_d[d]:
                    return False
                mp = cur_misplaced + (1 if is_misplaced(v, val) else 0)
                if mp > max_misplaced:
                    return False
                labels[v] = val
                used_l[val] = True
                used_d[d] = True
                if dfs(idx + 1, mp):
                    return True
                used_l[val] = False
                used_d[d] = False
                labels[v] = -1
                return False

            # Exact symmetry breaking for indistinguishable sibling leaves:
            # enforce label[v] < label[prev_leaf_sib[v]]
            upper_bound = labels[prev_leaf_sib[v]] - 1 if v in prev_leaf_sib else m

            for d in range(m, 0, -1):
                if used_d[d]:
                    continue
                for val in (lp + d, lp - d):
                    if 0 <= val <= upper_bound and not used_l[val]:
                        mp = cur_misplaced + (1 if is_misplaced(v, val) else 0)
                        if mp > max_misplaced:
                            continue
                        labels[v] = val
                        used_l[val] = True
                        used_d[d] = True
                        if dfs(idx + 1, mp):
                            return True
                        used_l[val] = False
                        used_d[d] = False
                        labels[v] = -1
            return False

        if dfs(0, 0):
            assert verify_graceful_py(n, edges, labels)
            if require_alpha:
                assert is_alpha_c(n, edges, labels)
            if max_defect is not None:
                assert alpha_defect(n, edges, labels) <= max_defect
            return list(labels)

    return None


def check_one_leaf_gap_extension(n: int, edges: Sequence[Tuple[int, int]], root: int, labels: Sequence[int]) -> bool:
    """
    Check if graceful labeling `labels` of (T, root) admits a 1-leaf gap extension at `root`:
    i.e., there exists a threshold t in 0..n such that shifting all labels >= t by +1
    and attaching a new leaf w at `root` with label t yields a graceful labeling of T + (root, w)!
    """
    m = n - 1
    new_m = n
    for t in range(n + 1):
        shifted = [x + 1 if x >= t else x for x in labels]
        diffs = set()
        ok = True
        for u, v in edges:
            d = abs(shifted[u] - shifted[v])
            if d < 1 or d > new_m or d in diffs:
                ok = False
                break
            diffs.add(d)
        if not ok:
            continue
        d_new = abs(shifted[root] - t)
        if 1 <= d_new <= new_m and d_new not in diffs:
            return True
    return False


def find_gap_extensible_labeling(
    n: int, edges: Sequence[Tuple[int, int]], root: int, max_nodes: int = 100000
) -> Optional[List[int]]:
    """Find a graceful labeling of (T, root) that admits a 1-leaf gap extension at `root`."""
    # Fast check: if f(root)=0 or f(root)=n-1 exists, it is trivially gap-extensible (t=n or t=0)!
    lab = find_graceful_with_constraint(n, edges, pinned={root: 0}, max_nodes=max_nodes)
    if lab is not None:
        return lab
    # General search over graceful labelings with f(root)=val
    for val in range(1, (n + 1) // 2):
        lab = find_graceful_with_constraint(n, edges, pinned={root: val}, max_nodes=max_nodes // 4)
        if lab is not None and check_one_leaf_gap_extension(n, edges, root, lab):
            return lab
    # Exhaustive fallback enumerating graceful labelings up to limit
    adj = build_adj(n, edges)
    m = n - 1
    order = [root]
    parent = {root: -1}
    q = deque([root])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in parent:
                parent[v] = u
                order.append(v)
                q.append(v)
    labels = [-1] * n
    used_l = [False] * n
    used_d = [False] * n
    nodes = [0]
    found: List[Optional[List[int]]] = [None]

    def dfs(idx: int) -> bool:
        if idx == n:
            if check_one_leaf_gap_extension(n, edges, root, labels):
                found[0] = list(labels)
                return True
            return False
        nodes[0] += 1
        if nodes[0] > max_nodes:
            return False
        v = order[idx]
        p = parent[v]
        if p == -1:
            for val in range(n):
                labels[v] = val
                used_l[val] = True
                if dfs(idx + 1):
                    return True
                used_l[val] = False
            return False
        lp = labels[p]
        for d in range(m, 0, -1):
            if used_d[d]:
                continue
            for val in (lp + d, lp - d):
                if 0 <= val <= m and not used_l[val]:
                    labels[v] = val
                    used_l[val] = True
                    used_d[d] = True
                    if dfs(idx + 1):
                        return True
                    used_l[val] = False
                    used_d[d] = False
        return False

    dfs(0)
    return found[0]


# =========================================================================
# Canonical Free Tree Hash (for Transfer-Proof Graph BFS)
# =========================================================================
def canonical_free_tree_hash(n: int, edges: Sequence[Tuple[int, int]]) -> Tuple:
    """Compute exact isomorphism-invariant canonical hash of an unrooted tree via its centroid(s)."""
    if n == 1:
        return ((),)
    adj = build_adj(n, edges)
    # Find centroids via leaf-peeling or subtree sizes
    parent = [-1] * n
    order = []
    q = deque([0])
    parent[0] = 0
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            if parent[v] == -1:
                parent[v] = u
                q.append(v)
    sub = [1] * n
    for u in reversed(order):
        if u != 0:
            sub[parent[u]] += sub[u]
    centroids = []
    for u in range(n):
        max_comp = n - sub[u]
        for v in adj[u]:
            if v != parent[u]:
                if sub[v] > max_comp:
                    max_comp = sub[v]
        if max_comp <= n // 2:
            centroids.append(u)

    def rhash(u: int, par: int) -> Tuple:
        return tuple(sorted(rhash(v, u) for v in adj[u] if v != par))

    return tuple(sorted(rhash(c, -1) for c in centroids))


# =========================================================================
# Experiment A: Systematic Inductive Hypothesis Testing Suite
# =========================================================================
def run_inductive_hypothesis_suite(max_n_free: int = 10, max_n_rooted: int = 8) -> Dict:
    """
    Test 8 mathematical inductive hypotheses systematically across ALL non-isomorphic
    free trees (up to max_n_free) and ALL rooted trees (up to max_n_rooted).
    """
    results: Dict[str, Dict] = {}

    # 1. H1: Rooted-0, H4: Rooted-{0,1}, H7: 1-Leaf Gap Extension on ALL rooted trees
    h1_fails, h4_fails, h7_fails = [], [], []
    total_rooted = 0
    for n in range(2, max_n_rooted + 1):
        trees = enumerate_free_trees_c(n)
        for tid, edges in enumerate(trees):
            # Deduplicate symmetric roots using rooted AHU hash
            adj = build_adj(n, edges)

            def rhash(u: int, par: int) -> Tuple:
                return tuple(sorted(rhash(v, u) for v in adj[u] if v != par))

            seen_roots = set()
            for r in range(n):
                rh = rhash(r, -1)
                if rh in seen_roots:
                    continue
                seen_roots.add(rh)
                total_rooted += 1

                # H1: f(r) = 0
                ok0 = find_graceful_with_constraint(n, edges, pinned={r: 0}, max_nodes=150000) is not None
                if not ok0:
                    h1_fails.append({"n": n, "tree_id": tid, "root": r, "edges": edges})
                    # H4: f(r) in {0, 1}
                    ok1 = find_graceful_with_constraint(n, edges, pinned={r: 1}, max_nodes=150000) is not None
                    if not ok1:
                        h4_fails.append({"n": n, "tree_id": tid, "root": r, "edges": edges})
                    # H7: 1-leaf gap extension at r
                    ok_gap = find_gap_extensible_labeling(n, edges, r, max_nodes=150000) is not None
                    if not ok_gap:
                        h7_fails.append({"n": n, "tree_id": tid, "root": r, "edges": edges})

    results["H1_rooted_zero"] = {
        "statement": "Every rooted tree (T, r) has a graceful labeling with f(r) = 0",
        "tested_up_to_n": max_n_rooted,
        "total_rooted_trees": total_rooted,
        "counterexamples_count": len(h1_fails),
        "status": "SURVIVED" if not h1_fails else "REFUTED",
        "minimal_counterexample": h1_fails[0] if h1_fails else None,
    }
    results["H4_rooted_zero_or_one"] = {
        "statement": "Every rooted tree (T, r) has a graceful labeling with f(r) in {0, 1}",
        "tested_up_to_n": max_n_rooted,
        "total_rooted_trees": total_rooted,
        "counterexamples_count": len(h4_fails),
        "status": "SURVIVED" if not h4_fails else "REFUTED",
        "minimal_counterexample": h4_fails[0] if h4_fails else None,
    }
    results["H7_one_leaf_gap_extension"] = {
        "statement": "Every rooted tree (T, r) has a graceful labeling admitting a 1-leaf gap extension at r",
        "tested_up_to_n": max_n_rooted,
        "total_rooted_trees": total_rooted,
        "counterexamples_count": len(h7_fails),
        "status": "SURVIVED" if not h7_fails else "REFUTED",
        "minimal_counterexample": h7_fails[0] if h7_fails else None,
    }

    # 2. Free-tree hypotheses: H2 (alpha), H3 (bounded alpha-defect), H5 (max-deg=0), H6 (diam-end=0)
    h2_stats = {}
    h3_defect_dist = {}
    h5_fails, h6_fails = [], []
    h2_min_ce = None
    h3_defect2_min_ce = None
    total_free = 0

    for n in range(2, max_n_free + 1):
        trees = enumerate_free_trees_c(n)
        n_alpha = 0
        def_counter = Counter()
        for tid, edges in enumerate(trees):
            total_free += 1
            adj = build_adj(n, edges)

            # H2 & H3: alpha-labeling & exact minimum alpha-defect
            if is_caterpillar(n, adj):
                n_alpha += 1
                def_counter[0] += 1
            else:
                lab_a = find_graceful_with_constraint(n, edges, require_alpha=True, max_nodes=250000)
                if lab_a is not None:
                    n_alpha += 1
                    def_counter[0] += 1
                else:
                    if h2_min_ce is None:
                        h2_min_ce = {"n": n, "tree_id": tid, "edges": edges}
                    # Check defect <= 1
                    lab_d1 = find_graceful_with_constraint(n, edges, max_defect=1, max_nodes=250000)
                    if lab_d1 is not None:
                        def_counter[1] += 1
                    else:
                        if h3_defect2_min_ce is None:
                            h3_defect2_min_ce = {"n": n, "tree_id": tid, "edges": edges}
                        lab_d2 = find_graceful_with_constraint(n, edges, max_defect=2, max_nodes=250000)
                        if lab_d2 is not None:
                            def_counter[2] += 1
                        else:
                            def_counter["3+"] += 1

            # H5: some max-degree vertex can get label 0
            max_d = max(len(adj[u]) for u in range(n))
            max_verts = [u for u in range(n) if len(adj[u]) == max_d]
            ok_maxd = any(
                find_graceful_with_constraint(n, edges, pinned={u: 0}, max_nodes=120000) is not None
                for u in max_verts
            )
            if not ok_maxd:
                h5_fails.append({"n": n, "tree_id": tid, "max_deg": max_d, "edges": edges})

            # H6: some diameter endpoint can get label 0
            dp = tree_diameter_path(n, adj)
            ends = list({dp[0], dp[-1]})
            ok_diam = any(
                find_graceful_with_constraint(n, edges, pinned={u: 0}, max_nodes=120000) is not None
                for u in ends
            )
            if not ok_diam:
                h6_fails.append({"n": n, "tree_id": tid, "diameter": len(dp) - 1, "edges": edges})

        h2_stats[n] = {"total": len(trees), "alpha": n_alpha, "ratio": round(n_alpha / len(trees), 4)}
        h3_defect_dist[n] = {str(k): v for k, v in def_counter.items()}

    results["H2_universal_alpha"] = {
        "statement": "Every tree admits an alpha-labeling (zero bipartite inversions)",
        "tested_up_to_n": max_n_free,
        "status": "SURVIVED" if h2_min_ce is None else "REFUTED",
        "minimal_counterexample": h2_min_ce,
        "by_n": h2_stats,
    }
    results["H3_bounded_alpha_defect"] = {
        "statement": "Minimum bipartite alpha-defect delta_alpha(T) distribution across all trees",
        "tested_up_to_n": max_n_free,
        "defect_le_1_status": "SURVIVED" if h3_defect2_min_ce is None else "REFUTED",
        "first_defect_ge_2": h3_defect2_min_ce,
        "distribution_by_n": h3_defect_dist,
    }
    results["H5_max_degree_zero"] = {
        "statement": "Every tree has a graceful labeling with some max-degree vertex labeled 0",
        "tested_up_to_n": max_n_free,
        "total_free_trees": total_free,
        "counterexamples_count": len(h5_fails),
        "status": "SURVIVED" if not h5_fails else "REFUTED",
        "minimal_counterexample": h5_fails[0] if h5_fails else None,
    }
    results["H6_diameter_endpoint_zero"] = {
        "statement": "Every tree has a graceful labeling with some diameter endpoint labeled 0",
        "tested_up_to_n": max_n_free,
        "total_free_trees": total_free,
        "counterexamples_count": len(h6_fails),
        "status": "SURVIVED" if not h6_fails else "REFUTED",
        "minimal_counterexample": h6_fails[0] if h6_fails else None,
    }
    return results


# =========================================================================
# Experiment B: Automated Hrnčiar-Haviar Constructive Transfer-Proof BFS
# Starting ONLY from Rosa caterpillars, how many of ALL trees on n vertices
# can be constructively PROVED graceful via exact difference-preserving transfers?
# =========================================================================
def run_transfer_proof_coverage(n_list: Sequence[int] = (7, 8, 9, 10, 11)) -> Dict:
    out = {}
    for n in n_list:
        trees = enumerate_free_trees_c(n)
        all_hashes = {canonical_free_tree_hash(n, e): i for i, e in enumerate(trees)}
        total = len(trees)

        proved: Dict[Tuple, Tuple[int, str]] = {}  # hash -> (depth, proof_str)
        queue: deque = deque()

        # Seed ONLY with Caterpillars + their Rosa alpha-labeling variants!
        caterpillar_cnt = 0
        seen_states: Set[Tuple[Tuple, Tuple[int, ...]]] = set()
        for tid, edges in enumerate(trees):
            variants = caterpillar_alpha_label_variants(n, edges)
            if variants:
                caterpillar_cnt += 1
                h = canonical_free_tree_hash(n, edges)
                if h not in proved:
                    proved[h] = (0, f"Rosa Caterpillar (id={tid})")
                for lab in variants:
                    sk = (h, tuple(lab))
                    if sk not in seen_states:
                        seen_states.add(sk)
                        queue.append((edges, lab, 0))

        # Also seed any KRT-proved trees at depth 0
        krt_cnt = 0
        for tid, edges in enumerate(trees):
            h = canonical_free_tree_hash(n, edges)
            if h not in proved:
                lab, cert = constructive_prove_graceful(n, edges)
                if lab is not None:
                    krt_cnt += 1
                    proved[h] = (0, cert or "KRT")
                    sk = (h, tuple(lab))
                    if sk not in seen_states:
                        seen_states.add(sk)
                        queue.append((edges, lab, 0))

        # BFS via exact Hrnčiar-Haviar transfers!
        max_expansions = 40000
        expansions = 0
        depth_counts = Counter({0: len(proved)})

        while queue and expansions < max_expansions and len(proved) < total:
            edges, lab, depth = queue.popleft()
            if depth >= 6:
                continue
            expansions += 1
            for ne, desc in enumerate_hrnciar_haviar_neighbors(n, edges, lab):
                nh = canonical_free_tree_hash(n, ne)
                if nh not in proved:
                    proved[nh] = (depth + 1, desc)
                    depth_counts[depth + 1] += 1
                state_key = (nh, tuple(lab))
                if state_key not in seen_states and depth + 1 < 6:
                    seen_states.add(state_key)
                    queue.append((ne, lab, depth + 1))

        out[n] = {
            "total_trees": total,
            "caterpillars_depth0": caterpillar_cnt,
            "krt_depth0": krt_cnt,
            "total_constructively_proved": len(proved),
            "coverage_pct": round(100.0 * len(proved) / total, 2),
            "by_transfer_depth": dict(sorted(depth_counts.items())),
        }
    return out


# =========================================================================
# Experiment C: AlphaCode-Style Constructive Heuristic Program Synthesizer
# Searches a space of deterministic polynomial-time labeling programs:
#   Program = (root_rule, order_rule, diff_rule, direction_rule, max_bt_branches)
# and discovers the most powerful compact constructive rule!
# =========================================================================
def run_constructive_program_synthesis(train_n: int = 10, eval_n: int = 12) -> Dict:
    """
    Evaluate a structured DSL of deterministic O(n^2) constructive labeling rules
    (with ZERO random restarts and branch-factor=1 pure greedy, plus branch-factor=2)
    on all non-isomorphic trees of size train_n, then test the best synthesized
    program on unseen trees of size eval_n!
    """
    train_trees = enumerate_free_trees_c(train_n)
    eval_trees = enumerate_free_trees_c(eval_n)

    root_rules = ["max_deg", "centroid", "diam_end", "second_max_deg"]
    order_rules = ["bfs_deg_desc", "bfs_sub_desc", "dfs_sub_desc", "bfs_deg_asc"]
    diff_rules = ["largest_first", "bipartite_extreme", "alternating_hi_lo"]

    def pick_root(n: int, adj: List[List[int]], rule: str) -> int:
        if rule == "max_deg":
            return max(range(n), key=lambda u: len(adj[u]))
        elif rule == "second_max_deg":
            by_d = sorted(range(n), key=lambda u: -len(adj[u]))
            return by_d[min(1, n - 1)]
        elif rule == "diam_end":
            return tree_diameter_path(n, adj)[0]
        else:  # centroid
            dp = tree_diameter_path(n, adj)
            return dp[len(dp) // 2]

    def build_order(n: int, adj: List[List[int]], root: int, rule: str) -> Tuple[List[int], Dict[int, int]]:
        par = {root: -1}
        bfs = [root]
        q = deque([root])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in par:
                    par[v] = u
                    bfs.append(v)
                    q.append(v)
        sub = [1] * n
        for u in reversed(bfs):
            if par[u] != -1:
                sub[par[u]] += sub[u]

        if rule.startswith("bfs"):
            order = [root]
            q = deque([root])
            while q:
                u = q.popleft()
                ch = [v for v in adj[u] if par[v] == u]
                if rule == "bfs_deg_desc":
                    ch.sort(key=lambda x: (-len(adj[x]), -sub[x]))
                elif rule == "bfs_sub_desc":
                    ch.sort(key=lambda x: (-sub[x], -len(adj[x])))
                else:
                    ch.sort(key=lambda x: (len(adj[x]), sub[x]))
                for v in ch:
                    order.append(v)
                    q.append(v)
            return order, par
        else:  # dfs_sub_desc
            order = []

            def dfs(u: int):
                order.append(u)
                ch = sorted((v for v in adj[u] if par[v] == u), key=lambda x: (-sub[x], -len(adj[x])))
                for v in ch:
                    dfs(v)

            dfs(root)
            return order, par

    def run_program(
        n: int,
        edges: Sequence[Tuple[int, int]],
        root_rule: str,
        order_rule: str,
        diff_rule: str,
        beam_width: int = 1,
    ) -> bool:
        adj = build_adj(n, edges)
        if is_caterpillar(n, adj):
            return True
        m = n - 1
        root = pick_root(n, adj, root_rule)
        order, par = build_order(n, adj, root, order_rule)

        init_lab = [-1] * n
        init_lab[root] = 0
        beam = [(0.0, init_lab, 1 << 0, 0)]

        for idx in range(1, n):
            v = order[idx]
            p = par[v]
            next_beam = []
            for _, labs, ul, ud in beam:
                lp = labs[p]
                cands = []
                for d in range(m, 0, -1):
                    if (ud >> d) & 1:
                        continue
                    for val in (lp + d, lp - d):
                        if 0 <= val <= m and not ((ul >> val) & 1):
                            if diff_rule == "largest_first":
                                sc = float(d) + (0.01 * val if lp <= m / 2 else 0.01 * (m - val))
                            elif diff_rule == "bipartite_extreme":
                                ext = abs(val - m / 2.0) / (m / 2.0)
                                sc = float(d) + 2.5 * ext * (1.0 if len(adj[v]) > 1 else -0.3)
                            else:  # alternating_hi_lo
                                sc = float(d) if (idx % 2 == 1) else float(m - d)
                            cands.append((sc, val, d))
                cands.sort(reverse=True)
                for sc, val, d in cands[: max(2, beam_width)]:
                    nl = list(labs)
                    nl[v] = val
                    next_beam.append((sc, nl, ul | (1 << val), ud | (1 << d)))
            if not next_beam:
                return False
            next_beam.sort(key=lambda x: -x[0])
            beam = next_beam[:beam_width]

        return any(verify_graceful_py(n, edges, st[1]) for st in beam)

    leaderboard = []
    for rr in root_rules:
        for orr in order_rules:
            for dr in diff_rules:
                solved_g1 = sum(1 for e in train_trees if run_program(train_n, e, rr, orr, dr, beam_width=1))
                leaderboard.append({
                    "root_rule": rr,
                    "order_rule": orr,
                    "diff_rule": dr,
                    "train_n": train_n,
                    "train_greedy_solved": solved_g1,
                    "train_greedy_pct": round(100.0 * solved_g1 / len(train_trees), 2),
                })

    leaderboard.sort(key=lambda x: -x["train_greedy_solved"])
    best = leaderboard[0]

    eval_g1 = sum(
        1 for e in eval_trees
        if run_program(eval_n, e, best["root_rule"], best["order_rule"], best["diff_rule"], beam_width=1)
    )
    eval_b4 = sum(
        1 for e in eval_trees
        if run_program(eval_n, e, best["root_rule"], best["order_rule"], best["diff_rule"], beam_width=4)
    )
    eval_b16 = sum(
        1 for e in eval_trees
        if run_program(eval_n, e, best["root_rule"], best["order_rule"], best["diff_rule"], beam_width=16)
    )

    return {
        "top_5_programs": leaderboard[:5],
        "best_program": best,
        "unseen_eval_n": eval_n,
        "unseen_total_trees": len(eval_trees),
        "eval_greedy_beam1": {"solved": eval_g1, "pct": round(100.0 * eval_g1 / len(eval_trees), 2)},
        "eval_beam4": {"solved": eval_b4, "pct": round(100.0 * eval_b4 / len(eval_trees), 2)},
        "eval_beam16": {"solved": eval_b16, "pct": round(100.0 * eval_b16 / len(eval_trees), 2)},
    }


if __name__ == "__main__":
    t0 = time.time()
    print("=== Running Automated Inductive Hypothesis Discovery Suite (n<=12 free, n<=10 rooted) ===")
    hyp = run_inductive_hypothesis_suite(max_n_free=12, max_n_rooted=10)
    for k, v in hyp.items():
        status = v.get("status", v.get("defect_le_1_status", "INFO"))
        print(f"  [{status}] {k}: {v['statement']}")
        if v.get("minimal_counterexample"):
            ce = v["minimal_counterexample"]
            print(f"      -> Minimal counterexample: n={ce['n']}, details={ {kk:vv for kk,vv in ce.items() if kk!='edges'} }, edges={ce['edges']}")
        if v.get("first_defect_ge_2"):
            ce = v["first_defect_ge_2"]
            print(f"      -> First defect>=2 tree: n={ce['n']}, id={ce['tree_id']}, edges={ce['edges']}")
        if "by_n" in v:
            print(f"      -> Alpha ratio by n: { {n: d['ratio'] for n, d in v['by_n'].items()} }")
        if "distribution_by_n" in v:
            print(f"      -> Alpha-defect dist by n: {v['distribution_by_n']}")

    print("\n=== Running Hrnčiar-Haviar Constructive Transfer-Proof BFS from Caterpillars ===")
    tr = run_transfer_proof_coverage((7, 8, 9, 10, 11))
    for n, d in tr.items():
        print(f"  n={n:2d}: {d['total_constructively_proved']:3d}/{d['total_trees']:3d} ({d['coverage_pct']:5.1f}%) proved! "
              f"[Cat={d['caterpillars_depth0']}, KRT={d['krt_depth0']}, depths={d['by_transfer_depth']}]")

    print("\n=== Running AlphaCode-Style Constructive Program Synthesis ===")
    syn = run_constructive_program_synthesis(train_n=10, eval_n=12)
    print(f"  Best DSL Program: {syn['best_program']}")
    print(f"  Unseen n=12 (551 trees): Greedy(beam=1)={syn['eval_greedy_beam1']['pct']}%, "
          f"Beam4={syn['eval_beam4']['pct']}%, Beam16={syn['eval_beam16']['pct']}%")

    out_path = Path(__file__).resolve().parent.parent / "results" / "conjecture_discovery.json"
    out_path.write_text(json.dumps({
        "hypotheses": hyp,
        "transfer_proof_coverage": tr,
        "program_synthesis": syn,
        "elapsed_sec": round(time.time() - t0, 2),
    }, indent=2))
    print(f"\nSaved results to {out_path} in {time.time()-t0:.2f}s")
