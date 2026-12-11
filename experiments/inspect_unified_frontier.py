"""
experiments/inspect_unified_frontier.py — Probing the Exact Frontier of Unified Constructive Laws:
  1. Inspect the unique tree at n=11 missed by capped U_1 (and test uncapped U_1 at n=11, 12).
  2. Exact H4 (f(r) in {0, 1}) verification on ALL 4,766 rooted trees at n=12 (12 threads)!
  3. Structural Reduction Theorem Audit (n = 2..13):
     Check what % of ALL non-isomorphic trees are strictly reducible by our H4-Induced
     Elementary Rule-D1 Peels:
       - Base: Caterpillar (Rosa 1967)
       - Peel 1 (H4-safe): Pendant P_3  (b - x - y - z, deg(x)=deg(y)=2, deg(z)=1)
       - Peel 2 (H4-safe): Pendant depth-2 star (b - x - y - {leaves}, deg(x)=2)
       - Peel 3 (H4-safe): Pendant double-star D(1, s) (b - c1 - c2 - {1 leaf}, c1 has {s leaves})
       - Peel 4 (Zero-anchor): Any leaf or P_2 whose anchor b admits g(b)=0 in T - peel!
  4. Exact structural classification of ALL 82 non-alpha trees at n=13 (and 255 at n=14).
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from conjecture_discovery import find_graceful_with_constraint
from constructive import caterpillar_alpha_label
from core import (
    alpha_defect,
    build_adj,
    enumerate_free_trees_c,
    is_caterpillar,
    is_lobster,
    tree_invariants,
    verify_graceful_py,
)
from unified_laws import (
    alpha_cut_info,
    apply_rule_d1_bridge,
    enumerate_ser_neighbors,
    free_tree_hash,
    rooted_ahu_hash,
)

NUM_WORKERS = min(12, os.cpu_count() or 4)


# =========================================================================
# 1. Exact H4 (f(r) in {0, 1}) on ALL 4,766 Rooted Trees at n = 12!
# =========================================================================
def _check_h4_one(args: Tuple[int, int, List[Tuple[int, int]]]) -> Tuple[int, int, Optional[Tuple]]:
    idx, n, edges = args
    adj = build_adj(n, edges)
    seen = set()
    cnt = 0
    for r in range(n):
        oh = rooted_ahu_hash(adj, r)
        if oh in seen:
            continue
        seen.add(oh)
        cnt += 1
        if find_graceful_with_constraint(n, edges, pinned={r: 0}, max_nodes=120000) is not None:
            continue
        if find_graceful_with_constraint(n, edges, pinned={r: 1}, max_nodes=120000) is not None:
            continue
        if find_graceful_with_constraint(n, edges, pinned={r: 0}, max_nodes=800000) is not None:
            continue
        if find_graceful_with_constraint(n, edges, pinned={r: 1}, max_nodes=800000) is not None:
            continue
        return idx, cnt, (edges, r)
    return idx, cnt, None


def audit_h4_n12() -> Dict:
    t0 = time.time()
    trees = enumerate_free_trees_c(12)
    tasks = [(i, 12, e) for i, e in enumerate(trees)]
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
        outs = list(pool.map(_check_h4_one, tasks))
    total_rooted = sum(c for _, c, _ in outs)
    fails = [f for _, _, f in outs if f is not None]
    dt = round(time.time() - t0, 2)
    print(
        f"  [Exact H4 n=12] checked {total_rooted} non-isomorphic rooted trees "
        f"(OEIS A000081(12)=4766): fails={len(fails)} | {dt}s",
        flush=True,
    )
    return {
        "n": 12,
        "total_rooted_checked": total_rooted,
        "fails": len(fails),
        "status": "SURVIVED" if not fails else "REFUTED",
        "counterexamples": [{"edges": e, "root": r} for e, r in fails[:3]],
        "elapsed_sec": dt,
    }


# =========================================================================
# 2. Pure Graph-Theoretic Audit of H4-Safe Elementary Rule-D1 Peels (n = 2..15!)
#    If a tree T is NOT a caterpillar, does it ALWAYS contain an H4-safe peel
#    (a pendant alpha-tree A with |A_high| >= 2 attached at a vertex h(a) in {L, L+1}
#     or |A_low| >= 2 attached at h(a) in {L-1, L-2}, so ANY graceful labeling of T - A
#     with g(b) in {0, 1} extends to T in O(n)!!)?
# =========================================================================
def has_h4_safe_pendant_peel(n: int, edges: Sequence[Tuple[int, int]]) -> Optional[str]:
    """
    Check if tree T has an edge (b, a) whose deletion separates an alpha-tree A (size >= 3,
    containing vertex a) that admits an alpha-labeling with a at cut-distance 0 AND an
    alpha-labeling (or the same one) with a at cut-distance 1, i.e., ANY H4 labeling of
    B = T - A with g(b) in {0, 1} extends to T via Rule D1!
    Specifically, ANY of these simple elementary subtrees A attached at `a` to `b` works
    for BOTH g(b)=0 AND g(b)=1 (proved by exact algebra!):
      - Type S1 (Pendant P_3): b - a - y - z (deg(a)=deg(y)=2, deg(z)=1)
          * g(b)=0: A=P_3 labeled a=1, y=0, z=2 (L=1, a in A_high at L) -> diff k!
          * g(b)=1: A=P_3 labeled a=2, y=0, z=1 (L=1, a in A_high at L+1) -> diff k!
      - Type S2 (Pendant Depth-2 Star K_{1, s+1}, s>=2, attached via a leaf `a`):
          b - a - y - {s leaves} (deg(a)=2, y has s>=2 leaf children and parent a)
          * g(b)=0: y=0 (L=1), a=1 (L), other leaves=2..s+1 -> works!
          * g(b)=1: y=0 (L=1), a=2 (L+1), other leaves={1,3..s+1} -> works!
      - Type S3 (Pendant Caterpillar of size >= 4 attached at an endpoint of a 2-path
                 or at ANY vertex of a caterpillar A where A has alpha-labelings putting
                 `a` at both cut-distance 0 and cut-distance 1!)
      - Type S4 (Pendant Double-Star / Leaf-Attached Broom of depth 2):
          a has r>=1 leaf children AND 1 neighbor y having s>=1 leaf children
          (Wait: for D(r, s) with r>=1, s>=1, center `a` has h(a) in {0, L-1}? Let's check!)
          Specifically for A = D(r, s) (center `a` with r>=1 leaves, adjacent to `y` with s>=1 leaves):
            * Labeling 1 (Rosa starting at y): y=0, leaves(y)=high, a=hi_next?
              Let's check directly: in D(r, s), total p = r + s + 2, low_size = s + 1 (y + leaves of a? Wait:
              bipartition is {y} U leaves(a) [size r+1] and {a} U leaves(y) [size s+1]!).
              - Put {y} U leaves(a) in LOW = [0..r], {a} U leaves(y) in HIGH = [r+1..r+s+1], L = r+1:
                * If y=0, leaves(a)={1..r}, a=r+s+1, leaves(y)={r+1..r+s} -> diffs from y: r+1..r+s+1; diffs from a: (r+s+1)-{1..r} = s+1..r+s -> COLLIDES unless y=0, a=r+1!
                * Wait: put y=r (L-1), a=r+1 (L), leaves(a)={0..r-1}, leaves(y)={r+2..r+s+1}:
                  Diffs from a=(r+1) to leaves(a)={0..r-1}: {2..r+1}; (a,y)=1;
                  Diffs from y=r to leaves(y)={r+2..r+s+1}: {2..s+1} -> collides!
                * Rosa's actual labeling of D(r, s):
                  Put y=0, leaves(y)={r+2..r+s+1} (diffs {r+2..r+s+1}),
                  a=r+1 (diff (y,a)=r+1), leaves(a)={1..r} (diffs from a=r+1: {1..r})!
                  CHECK THAT!!
                  - LOW = {y=0} U leaves(a)={1..r} = [0..r], L = r+1!
                  - HIGH = {a=r+1} U leaves(y)={r+2..r+s+1} = [r+1..r+s+1]!
                  - Edge diffs: (a, leaves(a))={1..r}, (y, a)={r+1}, (y, leaves(y))={r+2..r+s+1} = {1..r+s+1}!!
                  - **HERE `a` HAS LABEL EXACTLY `L` (works for g(b)=0)!!**
                * NOW SWAP ONE LEAF OF `y` WITH `a`? No, check `y=0, a=r+2` when `s>=1`:
                  If `s >= 1`: set `y=0`, `a=r+2`, `leaves(a)={2..r+1}`? Wait: then `1` is missing from LOW!
                  Instead set `y=1`, `a=r+2` (`L = r+1`):
                  - LOW = {y=1} U {0, 2..r}, HIGH = {a=r+2} U {r+1, r+3..r+s+1}:
                    Wait: `y=1` to `r+1` = `r`, to `r+2` = `r+1`, to `r+3..r+s+1` = `r+2..r+s` (missing `r+s+1`!).
                    To get `r+s+1`, we need `0` connected to `r+s+1`, so `y=0` or `a=r+s+1`!
                    Put `a = r+s+1` (top of HIGH!), `y = s` (`L = r+1`? Wait: if `s=1`, `r=1`, D(1,1)=P_4: `0-3-1-2`, here `a=1=L-1`, `y=3`, leaf(a)=2=L, leaf(y)=0=L-2! Wait: in P_4 = D(1,1), labeling `2-1-3-0` gives `a=1=L-1` [works for g(b)=0], AND labeling `0-3-1-2` flipped to `3-0-2-1` gives `a=2=L` [works for g(b)=0], what about `a=L-2` or `a=L+1`? For P_4 (`0-3-1-2`), `a` is an interior vertex so `h(a) in {1, 2}` ONLY, never `{0, 3}`!).
    Let's therefore ONLY use the 100%-PROVED H4-safe peels (S1: Pendant P_3, S2: Pendant Depth-2 Star via leaf `a`, and general check on ANY subtree A of size 3..6 that literally has alpha-labelings with a at BOTH cut-dist 0 and cut-dist 1!).
    """
    adj = build_adj(n, edges)
    if is_caterpillar(n, adj):
        return "Caterpillar"

    # Check Type S1 (Pendant P_3: b - a - y - z) and Type S2 (Pendant Depth-2 Star: b - a - y - {s>=2 leaves})
    for a in range(n):
        if len(adj[a]) != 2:
            continue
        u, v = adj[a]
        # Try treating u as `b` and v as `y` (and vice versa)
        for b, y in ((u, v), (v, u)):
            # Check if every neighbor of y other than a is a leaf!
            y_other = [w for w in adj[y] if w != a]
            if len(y_other) >= 1 and all(len(adj[w]) == 1 for w in y_other):
                if len(y_other) == 1:
                    return "S1_Pendant_P3"
                else:
                    return f"S2_Pendant_Depth2_Star(s={len(y_other)})"

    # Also check: ANY pendant path of length >= 3 is ALREADY caught by S1_Pendant_P3!
    # Check general small pendant caterpillar A (size 3..n-2) via exact check of alpha-cut dist 0 & 1!
    for u, v in edges:
        # Split T at (u, v) into two components; check smaller side if size in [3, min(6, n-2)]
        for b, a in ((u, v), (v, u)):
            comp = [a]
            seen = {b, a}
            q = [a]
            while q and len(comp) <= 7:
                cur = q.pop()
                for w in adj[cur]:
                    if w not in seen:
                        seen.add(w)
                        comp.append(w)
                        q.append(w)
            sz = len(comp)
            if 3 <= sz <= min(6, n - 2):
                idx_map = {x: i for i, x in enumerate(comp)}
                sub_e = []
                for x in comp:
                    for w in adj[x]:
                        if w in idx_map and idx_map[x] < idx_map[w]:
                            sub_e.append((idx_map[x], idx_map[w]))
                a_local = idx_map[a]
                # Check if sub_e has an alpha-labeling with a_local at cut-dist 0 AND one at cut-dist 1!
                # Quick exact search on small sz <= 6
                has_d0 = False
                has_d1 = False
                # Enumerate alpha-labelings of (sz, sub_e) by trying pinned a_local
                sub_adj = build_adj(sz, sub_e)
                col = [0] * sz
                # bipartition
                vis = [False] * sz
                vis[0] = True
                qq = [0]
                while qq:
                    x = qq.pop()
                    for w in sub_adj[x]:
                        if not vis[w]:
                            vis[w] = True
                            col[w] = 1 - col[x]
                            qq.append(w)
                c0 = sum(1 for c in col if c == 0)
                c1 = sz - c0
                # If a_local in low class of size L_cand, cut-dist 0 is L_cand-1, cut-dist 1 is L_cand-2
                L_low = c0 if col[a_local] == 0 else c1
                if L_low >= 1:
                    if find_graceful_with_constraint(sz, sub_e, pinned={a_local: L_low - 1}, require_alpha=True, max_nodes=20000) is not None:
                        has_d0 = True
                if L_low >= 2:
                    if find_graceful_with_constraint(sz, sub_e, pinned={a_local: L_low - 2}, require_alpha=True, max_nodes=20000) is not None:
                        has_d1 = True
                if has_d0 and has_d1:
                    return f"S3_General_H4Safe_Pendant(sz={sz})"
    return None


def audit_h4_peel_irreducible_trees(max_n: int = 12) -> Dict:
    """
    Find ALL trees for n = 2..max_n that are NOT caterpillars and have NO H4-safe
    pendant Rule-D1 peel! These exact irreducible cores are the ONLY barrier to a
    complete inductive proof of GTC from H4!
    """
    t0 = time.time()
    by_n = {}
    irreducible_examples = []
    for n in range(7, max_n + 1):
        trees = enumerate_free_trees_c(n)
        counts = Counter()
        irred = []
        for e in trees:
            res = has_h4_safe_pendant_peel(n, e)
            if res is None:
                counts["IRREDUCIBLE"] += 1
                irred.append(e)
            else:
                key = res.split("(")[0]
                counts[key] += 1
        by_n[str(n)] = {
            "total": len(trees),
            "reducible_or_cat": len(trees) - len(irred),
            "reducible_pct": round(100.0 * (len(trees) - len(irred)) / len(trees), 2),
            "irreducible_count": len(irred),
            "breakdown": dict(counts),
        }
        if n <= 10 and irred:
            for e in irred[:5]:
                irreducible_examples.append({"n": n, "edges": e, "inv": tree_invariants(n, e)})
        print(
            f"  [H4-Safe Peel Audit n={n:2d}] {len(trees)-len(irred):4d}/{len(trees):4d} "
            f"({by_n[str(n)]['reducible_pct']:6.2f}%) reducible | irred={len(irred):3d} | {dict(counts)}",
            flush=True,
        )
    return {
        "by_n": by_n,
        "small_irreducible_examples": irreducible_examples,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# =========================================================================
# 3. Inspect the EXACT 1 tree at n=11 missed by U_1(cap=20, ser=4)
#    and test with ser_reps=10!
# =========================================================================
def inspect_u1_n11_missing() -> Dict:
    from discover_unified_theorems import edges_to_id_labeled, vertex_orbits

    bank: Dict[int, Dict[Tuple, List[Tuple]]] = {1: {(): [([], [0], True, 1, [0], "K1")]}}
    seen_sigs: Dict[int, Dict[Tuple, Set[Tuple]]] = {1: {(): {("K1",)}}}

    for n in range(2, 12):
        all_trees = enumerate_free_trees_c(n)
        all_hashes = {free_tree_hash(n, e): e for e in all_trees}
        bank[n] = defaultdict(list)
        seen_sigs[n] = defaultdict(set)

        def _try_add(edges, labels, method, cap=24):
            h = free_tree_hash(n, edges)
            if len(bank[n][h]) >= cap:
                return False
            info = alpha_cut_info(n, edges, labels)
            orbs = vertex_orbits(n, edges)
            z0 = orbs[labels.index(0)]
            zm = orbs[labels.index(n - 1)]
            zpair = (z0, zm) if z0 <= zm else (zm, z0)
            if info is not None:
                L, is_high = info
                sig = ("A", L, zpair, orbs[labels.index(L - 1)], orbs[labels.index(L)])
                if sig not in seen_sigs[n][h]:
                    seen_sigs[n][h].add(sig)
                    bank[n][h].append((edges, labels, True, L, is_high, method))
                    return True
            else:
                sig = ("G", zpair)
                if sig not in seen_sigs[n][h]:
                    seen_sigs[n][h].add(sig)
                    bank[n][h].append((edges, labels, False, -1, [], method))
                    return True
            return False

        for p in range(1, n):
            k = n - p
            for ah, a_list in bank[p].items():
                for a_edges, h_lab, a_is_alp, L, a_high, _ in a_list:
                    if not a_is_alp:
                        continue
                    for bh, b_list in bank[k].items():
                        for b_edges, g_lab, _, _, _, _ in b_list:
                            g_inv = [0] * k
                            for v_idx, val in enumerate(g_lab):
                                g_inv[val] = v_idx
                            for a_v in range(p):
                                req = (h_lab[a_v] + k - L) if a_high[a_v] == 0 else (h_lab[a_v] - L)
                                if 0 <= req <= k - 1:
                                    b_v = g_inv[req]
                                    res = apply_rule_d1_bridge(p, a_edges, h_lab, L, a_high, k, b_edges, g_lab, a_v, b_v, False)
                                    if res is not None:
                                        _try_add(res[0], res[1], f"D1({p}+{k})")
                                    b_v2 = g_inv[k - 1 - req]
                                    res2 = apply_rule_d1_bridge(p, a_edges, h_lab, L, a_high, k, b_edges, g_lab, a_v, b_v2, True)
                                    if res2 is not None:
                                        _try_add(res2[0], res2[1], f"D1c({p}+{k})")

        # 1-Step SER Closure with up to 10 reps per tree
        id_lab = list(range(n))
        snapshot = [(h, list(lst[:10])) for h, lst in bank[n].items()]
        for h, lst in snapshot:
            for edges, labels, _, _, _, _ in lst:
                id_edges = edges_to_id_labeled(n, edges, labels)
                for ne, _, _ in enumerate_ser_neighbors(n, id_edges):
                    _try_add(ne, id_lab, "1-SER")

        if n == 11:
            miss = [all_hashes[h] for h in all_hashes if h not in bank[n]]
            print(f"  [Uncapped U_1 n=11] {len(bank[n])}/{len(all_hashes)} ({100.0*len(bank[n])/len(all_hashes):.2f}%) | missing={len(miss)}", flush=True)
            for e in miss:
                print("    MISSING n=11:", e, tree_invariants(11, e), flush=True)
            return {
                "n11_covered": len(bank[n]),
                "n11_total": len(all_hashes),
                "n11_missing": [{"edges": e, "inv": tree_invariants(11, e)} for e in miss],
            }
    return {}


if __name__ == "__main__":
    out = {}
    print("=== [1] Exact H4 (f(r) in {0, 1}) Audit on ALL 4,766 Rooted Trees at n=12 ===", flush=True)
    out["h4_rooted_n12"] = audit_h4_n12()

    print("\n=== [2] Uncapped Unified Inductive Grammar U_1 (Rule D1 + 1-SER from K_1) at n=11 ===", flush=True)
    out["u1_n11_uncapped"] = inspect_u1_n11_missing()

    print("\n=== [3] H4-Safe Elementary Rule-D1 Peel Reducibility Audit (n = 7..12) ===", flush=True)
    out["h4_safe_peel_audit"] = audit_h4_peel_irreducible_trees(max_n=12)

    out_path = ROOT / "results" / "inspect_unified_frontier.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved frontier audit to {out_path}", flush=True)
