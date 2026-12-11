"""
experiments/exp_c_2ser_descent.py — Experiment C: Testing New Law 3
(Does 2-SER Eliminate 100% of Local-Minimum Traps in the Matroid-Intersection
Reconfiguration Graph G_n?).

Tests across ALL labeled graceful trees (modulo complement) for n = 5, 6, 7, 8, 9:
  C1. Exact 1-SER vs Sequential 2-SER vs Simultaneous 2-Edge Swap (Sim-2-SER)
      strict descent rates under three structural potentials:
        - Phi_leaves(T) = number of leaves (target: Path P_n, leaves=2)
        - Phi_lex(T)    = (leaves, -diameter) (target: Path P_n)
        - Phi_noncat(T) = non_cat_verts (target: Caterpillar, non_cat_verts=0)
  C2. Unlabeled Tree Descent Existence:
      Even if some *specific* labeling of T is a 1-SER trap, does EVERY unlabeled
      non-path tree T (n = 5..9) have AT LEAST ONE graceful labeling admitting a
      1-SER move strictly decreasing Phi_leaves / Phi_lex / Phi_noncat?
  C3. Structural Anatomy of Remaining Traps (if any exist after 2-SER!).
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
sys.path.insert(0, str(ROOT / "src"))

from core import build_adj, is_caterpillar, tree_invariants
from unified_laws import (
    canonical_labeled_key,
    enumerate_ser_neighbors,
    free_tree_hash,
    rosa_path_labeled_edges,
)

NUM_WORKERS = min(12, os.cpu_count() or 4)


def enumerate_all_labeled_graceful_trees_via_ser(n: int) -> List[List[Tuple[int, int]]]:
    """
    Since we already proved G_n is 100% connected for n = 4..9,
    BFS from Rosa P_n enumerates EVERY labeled graceful tree (mod complement)!
    """
    p_edges = rosa_path_labeled_edges(n)
    p_key = canonical_labeled_key(n, p_edges)
    seen = {p_key}
    trees = [p_edges]
    q = deque([p_edges])
    while q:
        cur = q.popleft()
        for ne, _, _ in enumerate_ser_neighbors(n, cur):
            k = canonical_labeled_key(n, ne)
            if k not in seen:
                seen.add(k)
                trees.append(ne)
                q.append(ne)
    return trees


def fast_leaves_diam_noncat(n: int, edges: Sequence[Tuple[int, int]]) -> Tuple[int, int, int]:
    """Fast computation of (leaves, diameter, non_cat_verts)."""
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    deg = [len(adj[u]) for u in range(n)]
    leaves = sum(1 for d in deg if d == 1)

    # Quick diameter via 2 BFS
    def farthest(s: int) -> Tuple[int, int]:
        dist = [-1] * n
        dist[s] = 0
        q = deque([s])
        far_u, far_d = s, 0
        while q:
            u = q.popleft()
            du = dist[u]
            if du > far_d:
                far_d = du
                far_u = u
            for v in adj[u]:
                if dist[v] == -1:
                    dist[v] = du + 1
                    q.append(v)
        return far_u, far_d

    a, _ = farthest(0)
    _, diam = farthest(a)

    # Non-cat verts: vertices at distance >= 2 from the longest path?
    # Use exact definition: remove all leaves -> remaining graph R;
    # a tree is a caterpillar iff R is a path (max deg <= 2).
    # Non-cat score: count of vertices of R whose deg_R >= 3, OR exact non_cat_verts = |V(R)| - (diam(R)+1)
    # Wait: match core.py's exact definition!
    rem = [u for u in range(n) if deg[u] > 1]
    if len(rem) <= 2:
        noncat = 0
    else:
        rem_set = set(rem)
        # Diameter of induced subtree on rem
        def far_rem(s: int) -> Tuple[int, int]:
            dist = {s: 0}
            q = deque([s])
            fu, fd = s, 0
            while q:
                u = q.popleft()
                du = dist[u]
                if du > fd:
                    fd = du
                    fu = u
                for v in adj[u]:
                    if v in rem_set and v not in dist:
                        dist[v] = du + 1
                        q.append(v)
            return fu, fd

        ra, _ = far_rem(rem[0])
        _, rdiam = far_rem(ra)
        noncat = len(rem) - (rdiam + 1)

    return leaves, diam, noncat


def has_sim_2ser_descent(
    n: int,
    edges: Sequence[Tuple[int, int]],
    cur_leaves: int,
    cur_diam: int,
    cur_noncat: int,
    mode: str,
) -> bool:
    """
    Check if there exists a Simultaneous 2-Edge Swap (remove 2 edges of diffs d1, d2,
    insert 2 edges of diffs d1, d2 forming a connected spanning tree) that strictly
    improves the target potential (`leaves`, `lex`, or `noncat`).
    """
    m = len(edges)
    # Precompute union-find / component labels after removing two edges (i, j)
    for i in range(m):
        e1 = edges[i]
        d1 = abs(e1[0] - e1[1])
        for j in range(i + 1, m):
            e2 = edges[j]
            d2 = abs(e2[0] - e2[1])
            # Build 3 components of T - {e1, e2}
            comp = [-1] * n
            adj = [[] for _ in range(n)]
            for idx, (u, v) in enumerate(edges):
                if idx != i and idx != j:
                    adj[u].append(v)
                    adj[v].append(u)
            cid = 0
            for u in range(n):
                if comp[u] == -1:
                    comp[u] = cid
                    q = [u]
                    while q:
                        x = q.pop()
                        for y in adj[x]:
                            if comp[y] == -1:
                                comp[y] = cid
                                q.append(y)
                    cid += 1
            # cid must be 3! To reconnect 3 components {0,1,2} into a tree, the 2 added edges
            # must connect two distinct pairs of components (e.g. (0,1) and (1,2), or (0,1) and (0,2), etc.).
            base = [edges[idx] for idx in range(m) if idx != i and idx != j]
            cands1 = []
            for u in range(0, n - d1):
                v = u + d1
                if comp[u] != comp[v]:
                    cands1.append((u, v, comp[u], comp[v]))
            cands2 = []
            for u in range(0, n - d2):
                v = u + d2
                if comp[u] != comp[v]:
                    cands2.append((u, v, comp[u], comp[v]))

            for u1, v1, c1a, c1b in cands1:
                p1 = (c1a, c1b) if c1a < c1b else (c1b, c1a)
                for u2, v2, c2a, c2b in cands2:
                    p2 = (c2a, c2b) if c2a < c2b else (c2b, c2a)
                    if p1 == p2:
                        continue  # Would create a 2-component cycle + 1 isolated component!
                    ne = base + [(u1, v1), (u2, v2)]
                    nl, nd, nnc = fast_leaves_diam_noncat(n, ne)
                    if mode == "leaves" and nl < cur_leaves:
                        return True
                    if mode == "lex" and (nl, -nd) < (cur_leaves, -cur_diam):
                        return True
                    if mode == "noncat" and nnc < cur_noncat:
                        return True
    return False


def audit_ser_descent_for_n(n: int) -> Dict:
    t0 = time.time()
    all_labeled = enumerate_all_labeled_graceful_trees_via_ser(n)
    key_to_idx = {canonical_labeled_key(n, e): i for i, e in enumerate(all_labeled)}
    total = len(all_labeled)

    # Precompute invariants & 1-SER adjacency graph (using indices!)
    invs = [fast_leaves_diam_noncat(n, e) for e in all_labeled]
    uhashes = [free_tree_hash(n, e) for e in all_labeled]

    adj_g: List[List[int]] = [[] for _ in range(total)]
    for i, e in enumerate(all_labeled):
        nbrs = set()
        for ne, _, _ in enumerate_ser_neighbors(n, e):
            j = key_to_idx[canonical_labeled_key(n, ne)]
            if j != i:
                nbrs.add(j)
        adj_g[i] = list(nbrs)

    # Analyze labeled descent (1-SER, Seq-2-SER, Sim-2-SER) for non-path & non-cat trees
    nonpath_indices = [i for i in range(total) if invs[i][0] > 2]
    noncat_indices = [i for i in range(total) if invs[i][2] > 0]

    def check_mode(indices: List[int], mode: str) -> Dict:
        ok_1ser = 0
        ok_seq2 = 0
        traps_seq2 = []
        traps_sim2 = []

        def better(i: int, j: int) -> bool:
            li, di, nci = invs[i]
            lj, dj, ncj = invs[j]
            if mode == "leaves":
                return lj < li
            if mode == "lex":
                return (lj, -dj) < (li, -di)
            return ncj < nci

        for i in indices:
            # 1-SER check
            if any(better(i, j) for j in adj_g[i]):
                ok_1ser += 1
                ok_seq2 += 1
                continue
            # Seq-2-SER check (distance 2 in G_n)
            found2 = False
            for j in adj_g[i]:
                if any(better(i, k) for k in adj_g[j]):
                    found2 = True
                    break
            if found2:
                ok_seq2 += 1
            else:
                traps_seq2.append(i)

        # For any remaining Seq-2-SER traps, test Simultaneous 2-SER!
        if traps_seq2:
            def _test_sim(i: int) -> Tuple[int, bool]:
                li, di, nci = invs[i]
                ok = has_sim_2ser_descent(n, all_labeled[i], li, di, nci, mode)
                return i, ok

            with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
                sim_outs = list(pool.map(_test_sim, traps_seq2))
            traps_sim2 = [i for i, ok in sim_outs if not ok]

        cnt = len(indices)
        ok_sim2 = cnt - len(traps_sim2)
        return {
            "count": cnt,
            "1ser_ok": ok_1ser,
            "1ser_pct": round(100.0 * ok_1ser / cnt, 2) if cnt else 100.0,
            "seq2_ok": ok_seq2,
            "seq2_pct": round(100.0 * ok_seq2 / cnt, 2) if cnt else 100.0,
            "sim2_ok": ok_sim2,
            "sim2_pct": round(100.0 * ok_sim2 / cnt, 2) if cnt else 100.0,
            "seq2_traps": len(traps_seq2),
            "sim2_traps": len(traps_sim2),
            "sample_sim2_traps": [
                {"edges": all_labeled[i], "inv": tree_invariants(n, all_labeled[i])}
                for i in traps_sim2[:3]
            ],
        }

    res_leaves = check_mode(nonpath_indices, "leaves")
    res_lex = check_mode(nonpath_indices, "lex")
    res_noncat = check_mode(noncat_indices, "noncat")

    # C2: Unlabeled existence check — does EVERY unlabeled non-path tree have AT LEAST ONE
    # graceful labeling with a 1-SER (or Seq-2-SER) descent?
    by_uh = defaultdict(list)
    for i in range(total):
        by_uh[uhashes[i]].append(i)

    unlabeled_nonpath = [uh for uh, idxs in by_uh.items() if invs[idxs[0]][0] > 2]
    unlabeled_1ser_leaves = 0
    unlabeled_1ser_lex = 0
    unlabeled_seq2_leaves = 0
    unlabeled_traps_1ser = []

    for uh in unlabeled_nonpath:
        idxs = by_uh[uh]
        has_1l = any(any(invs[j][0] < invs[i][0] for j in adj_g[i]) for i in idxs)
        has_1x = any(any((invs[j][0], -invs[j][1]) < (invs[i][0], -invs[i][1]) for j in adj_g[i]) for i in idxs)
        has_2l = has_1l or any(
            any(any(invs[k][0] < invs[i][0] for k in adj_g[j]) for j in adj_g[i]) for i in idxs
        )
        if has_1l:
            unlabeled_1ser_leaves += 1
        else:
            unlabeled_traps_1ser.append(all_labeled[idxs[0]])
        if has_1x:
            unlabeled_1ser_lex += 1
        if has_2l:
            unlabeled_seq2_leaves += 1

    # Also check unlabeled non-caterpillars -> non_cat_verts descent!
    unlabeled_noncat = [uh for uh, idxs in by_uh.items() if invs[idxs[0]][2] > 0]
    unlabeled_1ser_noncat = sum(
        1 for uh in unlabeled_noncat
        if any(any(invs[j][2] < invs[i][2] for j in adj_g[i]) for i in by_uh[uh])
    )

    dt = round(time.time() - t0, 2)
    print(
        f"  [C n={n}] labeled={total:4d} | "
        f"leaves(1SER={res_leaves['1ser_pct']:5.1f}%, Seq2={res_leaves['seq2_pct']:6.2f}%, Sim2={res_leaves['sim2_pct']:6.2f}%) | "
        f"lex(1SER={res_lex['1ser_pct']:5.1f}%, Seq2={res_lex['seq2_pct']:6.2f}%, Sim2={res_lex['sim2_pct']:6.2f}%) | "
        f"noncat(1SER={res_noncat['1ser_pct']:5.1f}%, Seq2={res_noncat['seq2_pct']:6.2f}%) | "
        f"unlabeled-1SER(leaves={unlabeled_1ser_leaves}/{len(unlabeled_nonpath)}, noncat={unlabeled_1ser_noncat}/{len(unlabeled_noncat)}) | {dt}s",
        flush=True,
    )

    return {
        "n": n,
        "total_labeled_mod_comp": total,
        "total_unlabeled": len(by_uh),
        "labeled_descent_leaves": res_leaves,
        "labeled_descent_lex": res_lex,
        "labeled_descent_noncat": res_noncat,
        "unlabeled_nonpath_total": len(unlabeled_nonpath),
        "unlabeled_1ser_leaves_ok": unlabeled_1ser_leaves,
        "unlabeled_1ser_lex_ok": unlabeled_1ser_lex,
        "unlabeled_seq2_leaves_ok": unlabeled_seq2_leaves,
        "unlabeled_1ser_leaves_traps": [
            {"edges": e, "inv": tree_invariants(n, e)} for e in unlabeled_traps_1ser[:5]
        ],
        "unlabeled_noncat_total": len(unlabeled_noncat),
        "unlabeled_1ser_noncat_ok": unlabeled_1ser_noncat,
        "elapsed_sec": dt,
    }


def main():
    print("=" * 72)
    print("EXPERIMENT C: 1-SER vs 2-SER Descent & Trap Elimination in G_n (n=5..9)")
    print("=" * 72, flush=True)

    res = {"by_n": {}}
    for n in range(5, 10):
        res["by_n"][str(n)] = audit_ser_descent_for_n(n)

    out_path = ROOT / "results" / "exp_c_2ser_descent.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
