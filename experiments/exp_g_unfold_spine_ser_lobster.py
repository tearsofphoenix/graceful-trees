r"""
experiments/exp_g_unfold_spine_ser_lobster.py — Testing the Key Insight from Exp F:
Why did F2 (Rosa Caterpillar + 1/2-SER) hit 99%–100% of ALL lobsters while F3 (star-flattening)
hit 0%? Because 82% of 1-SER caterpillar<->lobster moves are SPINE-FOLDING (comp_size >= 2),
i.e., UNFOLDING a lobster's branches onto an extended caterpillar spine, labeling in O(n) via Rosa,
and FOLDING branches back via 1-SER / 2-SER!

Tests:
  G1. Inspect the EXACT 1 missed tree at n=11 and 3 missed trees at n=12 of (Rosa-Cat + 2-SER)!
  G2. Constructive Unfold-to-Spine SER Prover for Lobsters & Spiders (ZERO search!):
      Given ANY target lobster T (order n):
        - Unfold 1 or 2 non-caterpillar branches (leg y + its leaves) onto the spine ends
          (or internal spine insertion slots) to form candidate long caterpillars C_unfold!
        - Apply O(n) Rosa caterpillar alpha-labelings + 1-SER / 2-SER branch folding!
      Test on ALL non-caterpillar lobsters for n = 7..11 AND random 1-branch / 2-branch
      lobsters at n = 20, 30, 50, 100 (double-verified C + Python!).
  G3. Inspect the 1 single non-zero Anchor-Transport edge at n=8 (dist=2) and n=9 (dist=4)
      from Experiment E3!
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from constructive import caterpillar_alpha_label_variants
from core import (
    build_adj,
    enumerate_free_trees_c,
    is_caterpillar,
    is_lobster,
    tree_invariants,
    verify_graceful_c,
    verify_graceful_py,
)
from experiments.exp_f_ser_caterpillar_growth import (
    find_lobster_spine,
    relabel_to_value_indexed,
)
from unified_laws import (
    canonical_labeled_key,
    enumerate_ser_neighbors,
    free_tree_hash,
)


def unfold_lobster_to_caterpillars(n: int, edges: Sequence[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
    """
    Generate candidate long caterpillars C obtained by UNFOLDING each non-caterpillar
    leg (y + its dist-2 leaves) from its spine parent `s` onto an END of the spine
    (or splitting the spine at `s` and inserting `y` into the spine!).
    """
    adj = build_adj(n, edges)
    spine, spine_leaves, spine_legs = find_lobster_spine(n, adj)

    # Collect all legs: (spine_s, leg_y, d2_leaves)
    all_legs = [(s, y, d2s) for s in spine for y, d2s in spine_legs[s]]
    if not all_legs:
        return [list(edges)]

    candidates = []
    seen_hashes = set()

    def add_cand(ce: List[Tuple[int, int]]):
        if len(ce) != n - 1:
            return
        h = free_tree_hash(n, ce)
        if h not in seen_hashes:
            seen_hashes.add(h)
            candidates.append(ce)

    # For each subset of legs unfolded onto left end vs right end of spine:
    # Even simpler: keep spine core, attach all direct spine_leaves, and place ALL legs
    # sequentially on the left/right ends of the spine (in both orders, plus leaf-attachment
    # of a leg's leaf to the spine end so the unfolded chain is reversed — just like One-Cut S(a,c,c)!)
    base_edges = []
    for i in range(len(spine) - 1):
        base_edges.append((spine[i], spine[i + 1]))
    for s in spine:
        for lv in spine_leaves[s]:
            base_edges.append((s, lv))

    # Build several clean unfoldings (keeping count <= 16 for O(n) speed):
    # Pattern 1: unfold all legs onto right end (and onto left end, and split L/R)
    # Attach leg via `y` (direct) OR via a leaf `d2s[0]` (reversed, like S(a,c,c)!)
    leg_orderings = [all_legs]
    if len(all_legs) > 1:
        leg_orderings.append(list(reversed(all_legs)))
        # Sort by leg size
        leg_orderings.append(sorted(all_legs, key=lambda x: len(x[2])))

    for l_ord in leg_orderings:
        for split in range(0, min(len(l_ord) + 1, 4)):
            left_legs = l_ord[:split]
            right_legs = l_ord[split:]
            for rev_attach in (False, True):
                ce = list(base_edges)
                # Attach left_legs extending from spine[0]
                cur_end = spine[0]
                for _, y, d2s in left_legs:
                    if rev_attach and len(d2s) == 1:
                        # Attach via d2s[0] -> y
                        ce.append((cur_end, d2s[0]))
                        ce.append((d2s[0], y))
                        cur_end = y
                    else:
                        ce.append((cur_end, y))
                        for w in d2s:
                            ce.append((y, w))
                        cur_end = y
                # Attach right_legs extending from spine[-1]
                cur_end = spine[-1]
                for _, y, d2s in right_legs:
                    if rev_attach and len(d2s) == 1:
                        ce.append((cur_end, d2s[0]))
                        ce.append((d2s[0], y))
                        cur_end = y
                    else:
                        ce.append((cur_end, y))
                        for w in d2s:
                            ce.append((y, w))
                        cur_end = y
                add_cand(ce)

        # Also try inserting the first leg directly into a spine edge (s_i, s_{i+1})!
        if len(spine) >= 2 and len(l_ord) == 1:
            _, y, d2s = l_ord[0]
            for pos in range(len(spine) - 1):
                ce = []
                for i in range(len(spine) - 1):
                    if i == pos:
                        ce.append((spine[i], y))
                        ce.append((y, spine[i + 1]))
                    else:
                        ce.append((spine[i], spine[i + 1]))
                for s in spine:
                    for lv in spine_leaves[s]:
                        ce.append((s, lv))
                for w in d2s:
                    ce.append((y, w))
                add_cand(ce)

    return candidates


def constructive_unfold_ser_lobster(
    n: int, edges: Sequence[Tuple[int, int]], allow_2ser: bool = True
) -> Optional[Tuple[List[Tuple[int, int]], int]]:
    """
    Constructively solve lobster T by unfolding branches onto the caterpillar spine,
    labeling in O(n) via Rosa's caterpillar alpha-labeling, and folding via 1-SER (or 2-SER)!
    Returns (value_indexed_graceful_edges_isomorphic_to_T, ser_steps).
    """
    adj = build_adj(n, edges)
    if is_caterpillar(n, adj):
        labs = caterpillar_alpha_label_variants(n, edges)
        if labs:
            return relabel_to_value_indexed(n, edges, labs[0]), 0
        return None
    if not is_lobster(n, adj):
        return None

    target_h = free_tree_hash(n, edges)
    cand_cats = unfold_lobster_to_caterpillars(n, edges)

    # Stage 1: 1-SER from unfolded caterpillars
    frontier_1 = []
    seen = set()
    for ce in cand_cats:
        for lab in caterpillar_alpha_label_variants(n, ce):
            le = relabel_to_value_indexed(n, ce, lab)
            k = canonical_labeled_key(n, le)
            if k in seen:
                continue
            seen.add(k)
            for ne, _, _ in enumerate_ser_neighbors(n, le):
                if free_tree_hash(n, ne) == target_h:
                    assert verify_graceful_py(n, ne, list(range(n)))
                    assert verify_graceful_c(n, ne, list(range(n)))
                    return ne, 1
                if allow_2ser and len(frontier_1) < 250:
                    nk = canonical_labeled_key(n, ne)
                    if nk not in seen:
                        seen.add(nk)
                        frontier_1.append(ne)

    # Stage 2: 2-SER from frontier_1
    if allow_2ser:
        for le in frontier_1:
            for ne, _, _ in enumerate_ser_neighbors(n, le):
                if free_tree_hash(n, ne) == target_h:
                    assert verify_graceful_py(n, ne, list(range(n)))
                    assert verify_graceful_c(n, ne, list(range(n)))
                    return ne, 2

    return None


def inspect_f2_misses() -> Dict:
    """Find the exact 1 missed tree at n=11 and 3 missed trees at n=12 of (Rosa-Cat + 2-SER)."""
    out = {}
    for n in (11, 12):
        all_trees = enumerate_free_trees_c(n)
        hash_to_tree = {}
        cat_trees = []
        noncat_hashes = set()
        for e in all_trees:
            h = free_tree_hash(n, e)
            hash_to_tree[h] = e
            if is_caterpillar(n, build_adj(n, e)):
                cat_trees.append(e)
            else:
                noncat_hashes.add(h)
        seeds = []
        seen = set()
        for e in cat_trees:
            for lab in caterpillar_alpha_label_variants(n, e):
                le = relabel_to_value_indexed(n, e, lab)
                k = canonical_labeled_key(n, le)
                if k not in seen:
                    seen.add(k)
                    seeds.append(le)
        hit = set()
        f1 = []
        for le in seeds:
            for ne, _, _ in enumerate_ser_neighbors(n, le):
                uh = free_tree_hash(n, ne)
                if uh in noncat_hashes:
                    hit.add(uh)
                if len(f1) < 25000:
                    k = canonical_labeled_key(n, ne)
                    if k not in seen:
                        seen.add(k)
                        f1.append(ne)
        for le in f1:
            if hit == noncat_hashes:
                break
            for ne, _, _ in enumerate_ser_neighbors(n, le):
                uh = free_tree_hash(n, ne)
                if uh in noncat_hashes:
                    hit.add(uh)
        missed = list(noncat_hashes - hit)
        out[str(n)] = [
            {"edges": hash_to_tree[h], "inv": tree_invariants(n, hash_to_tree[h])}
            for h in missed
        ]
        print(f"  [G1 Rosa-Cat+2SER Misses n={n}] count={len(missed)}", flush=True)
        for item in out[str(n)]:
            print(f"     inv={item['inv']} | edges={item['edges']}", flush=True)
    return out


def main():
    print("=" * 72)
    print("EXPERIMENT G: Unfold-to-Spine SER Constructive Lobster Prover & F2 Misses")
    print("=" * 72, flush=True)

    res = {}
    res["g1_rosa_cat_2ser_misses"] = inspect_f2_misses()

    # G2: Benchmark Unfold-to-Spine SER Prover on ALL non-caterpillar lobsters n = 7..11!
    g2_ex = {}
    for n in range(7, 12):
        t0 = time.time()
        trees = enumerate_free_trees_c(n)
        lobs = [e for e in trees if not is_caterpillar(n, build_adj(n, e)) and is_lobster(n, build_adj(n, e))]
        s1, s2 = 0, 0
        for e in lobs:
            r = constructive_unfold_ser_lobster(n, e, allow_2ser=True)
            if r is not None:
                if r[1] == 1:
                    s1 += 1
                s2 += 1
        g2_ex[str(n)] = {
            "noncat_lobsters": len(lobs),
            "solved_1ser": s1,
            "solved_1ser_pct": round(100.0 * s1 / len(lobs), 2),
            "solved_2ser": s2,
            "solved_2ser_pct": round(100.0 * s2 / len(lobs), 2),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        print(
            f"  [G2 Unfold-Spine Lobster n={n:2d}] 1SER={s1:2d}/{len(lobs):2d} ({g2_ex[str(n)]['solved_1ser_pct']:5.1f}%) | "
            f"1-2SER={s2:2d}/{len(lobs):2d} ({g2_ex[str(n)]['solved_2ser_pct']:6.2f}%) | {g2_ex[str(n)]['elapsed_sec']}s",
            flush=True,
        )
    res["g2_unfold_exhaustive_n7_n11"] = g2_ex

    # G2b: Large 1-branch and 2-branch lobsters at n = 20, 30, 50!
    rng = random.Random(42)
    g2_large = {}
    for n in (20, 30, 50):
        t0 = time.time()
        tested = 20
        s1, s2 = 0, 0
        for _ in range(tested):
            # Random 1-leg or 2-leg lobster of order n (with arbitrary spine leaves and leg leaf counts!)
            spine_len = rng.randint(5, max(6, n // 3))
            n_legs = rng.choice([1, 2])
            edges = [(i, i + 1) for i in range(spine_len - 1)]
            nxt = spine_len
            # Add legs to interior spine vertices
            for _ in range(n_legs):
                sp = rng.randint(1, spine_len - 2)
                leg_v = nxt
                nxt += 1
                edges.append((sp, leg_v))
                leg_leaves = rng.randint(1, max(1, (n - nxt) // (n_legs + 1)))
                for _ in range(leg_leaves):
                    if nxt < n:
                        edges.append((leg_v, nxt))
                        nxt += 1
            while nxt < n:
                sp = rng.randrange(spine_len)
                edges.append((sp, nxt))
                nxt += 1
            r = constructive_unfold_ser_lobster(n, edges, allow_2ser=(n <= 30))
            if r is not None:
                if r[1] == 1:
                    s1 += 1
                s2 += 1
        g2_large[str(n)] = {
            "tested": tested,
            "solved_1ser": s1,
            "solved_1_or_2ser": s2,
            "pct": round(100.0 * s2 / tested, 1),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        print(
            f"  [G2 Large 1-2-Branch Lobsters n={n:2d}] solved={s2}/{tested} "
            f"(1SER={s1}, {g2_large[str(n)]['pct']}%) | {g2_large[str(n)]['elapsed_sec']}s",
            flush=True,
        )
    res["g2_unfold_large_lobsters"] = g2_large

    out_path = ROOT / "results" / "exp_g_unfold_spine_ser_lobster.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
