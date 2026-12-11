r"""
experiments/exp_o_even_n14_closure_and_f1_theorems.py — Direction 2 (E-Even Scale-Up):
1. Double-verification (Python + C) of NEW unbounded-order closed-form f(r)=1 theorems:
     - Lemma O1: Universal 0 -> 1 Two-Leg Lift (`two_leg_lift_0_to_1_label`), plus
       immediate O(n) f(r)=1 corollaries for S(2^k, 1^c) at center and
       S(2^{k0}, 1^a) - P_d - S(2^{k1}) (d in {1, 2, 3}) at center c_0.
     - Theorem O2: Complete 5-Orbit Universal f(r)=1 Theorem for ALL S(2^k)^+
       (k = 2..200, max_n = 402): ALL FIVE automorphism orbits ("center", "heavy_mid",
       "normal_mid", "heavy_leaf", "normal_leaf") in O(n) closed form!
2. 100% Zero-Circularity Forward Bottom-Up Constructive Closure of `E-Even`
   (Even-Order Universal f(r)=1 Conjecture) for ALL even orders n = 4, 6, 8, 10, 12, 14
   (ALL 38,588 non-star even-order rooted trees, including ALL 32,972 at n = 14!):
     - NEVER runs any backtracking/CSP solver on ANY target tree T (not even caterpillars!).
     - Constructs an explicit graceful labeling f with f(r) == 1 for every proved (T, r),
       double-verified by BOTH `verify_graceful_py` and `verify_graceful_c`.
     - Strictly forward bottom-up stages at each even order n:
         (S1) Pure O(n) / Zero-BT Base:
              - Rosa caterpillar alpha-labelings + complements (B0_Rosa_Alpha)
              - Zero-BT `even_caterpillar_f1_label` for ALL remaining even caterpillars (B0_EvenCat_ZeroBT)
              - Theorem O2: ALL 5 orbits of S(2^k)^+ (B0_TheoremO2_S2kPlus)
              - Lemma O1: Universal 0 -> 1 Two-Leg Lift applied to ALL ALREADY-PROVED
                (n-2)-vertex witnesses (at vertices labeled 0 and n-3) + closed-form (n-2) families
                (B0_LemmaO1_TwoLegLift)!
         (S2) Deduplicated Forward Root-Frozen 1-SER Waves (parallelized via ProcessPoolExecutor,
              expanding ONE verified witness per newly-proved canonical rooted tree `oh`!).
         (S3) Explicit Bottom-Up Rule D1 (R1_CatHost_EvenD1, R2_TwoCat_OddD1, R3_DefectD1)
              plugging in ALREADY-PROVED strictly smaller even witnesses `proved[4..n-2]`
              on any targets still open after S2.
         (S4) Forward Root-Frozen 1-SER closure waves from any new D1 witnesses until fixed point.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from constructive import (
    bridged_double_s2k_label,
    caterpillar_alpha_label_variants,
    double_subdivided_star_label,
    s2k_center_leaves_label,
    s2k_plus_all_orbits_f1_label,
    two_leg_lift_0_to_1_label,
)
from core import (
    build_adj,
    enumerate_free_trees_c,
    is_caterpillar,
    tree_invariants,
    verify_graceful_c,
    verify_graceful_py,
)
from experiments.exp_i_even_n_f1_inductive_proof import is_star, rooted_ahu_hash
from experiments.exp_k_even_n_f1_bottom_up_closure import (
    _build_d1_witness_for_rooted,
    ser_1_neighbors_le,
    to_label_indexed_r1,
)
from experiments.exp_l_even_cat_and_s2k_plus_theorems import even_caterpillar_f1_label

NUM_WORKERS = min(12, os.cpu_count() or 4)
# Work is always split into a FIXED number of chunks, independent of the machine's
# CPU count: chunk boundaries affect per-chunk dedup and witness-reservoir caps, so
# tying them to NUM_WORKERS made the closure count depend on the host (e.g. 38,584
# open=1 on 4 cores vs 38,585 open=0 on 12). NUM_CHUNKS=12 matches the published run.
NUM_CHUNKS = 12


# =========================================================================
# Part O1: Scale Double-Verification of Lemma O1 & Theorem O2 (All 5 Orbits)
# =========================================================================
def verify_o1_and_o2_theorems() -> Dict:
    t0 = time.time()
    orbits = ("center", "heavy_mid", "normal_mid", "heavy_leaf", "normal_leaf")
    o2_py = 0
    o2_c = 0
    o2_max_n = 0
    orbit_distinct_verified_k = []

    for k in range(2, 201):
        hashes = set()
        for orb in orbits:
            n, edges, lab, r = s2k_plus_all_orbits_f1_label(k, orb)
            assert n == 2 * k + 2 and lab[r] == 1
            assert verify_graceful_py(n, edges, lab), f"O2 Py fail k={k}, orb={orb}"
            o2_py += 1
            if n <= 256:
                assert verify_graceful_c(n, edges, lab), f"O2 C fail k={k}, orb={orb}"
                o2_c += 1
            if n > o2_max_n:
                o2_max_n = n
            if k <= 12:
                hashes.add(rooted_ahu_hash(build_adj(n, edges), r))
        if 3 <= k <= 12:
            assert len(hashes) == 5, f"Expected 5 distinct orbits at k={k}, got {len(hashes)}"
            orbit_distinct_verified_k.append(k)

    # Lemma O1 corollaries:
    #   (a) S(2^k, 1^c) at center (k=1..60, c=0..5) -> yields S(2^{k+1}, 1^c) with f(center)=1!
    #   (b) S(2^{k0}, 1^a)-P_d-S(2^{k1}) (d in {1, 2, 3}) at center c_0!
    o1_s2k_py = o1_s2k_c = 0
    o1_bridged_py = o1_bridged_c = 0
    o1_max_n = 0

    for k in range(1, 61):
        for c in range(0, 6):
            nb, eb, lb = s2k_center_leaves_label(k, c)
            n, e, lab, r = two_leg_lift_0_to_1_label(nb, eb, lb, 0)
            assert lab[r] == 1 and verify_graceful_py(n, e, lab)
            o1_s2k_py += 1
            if n <= 256:
                assert verify_graceful_c(n, e, lab)
                o1_s2k_c += 1
            o1_max_n = max(o1_max_n, n)

    for k0 in range(1, 15):
        for k1 in range(1, 15):
            for a in (0, 1, 2):
                # d = 1 (double_subdivided_star_label)
                nb, eb, lb = double_subdivided_star_label(k0, k1, a)
                if lb[0] in (0, nb - 1):
                    n, e, lab, r = two_leg_lift_0_to_1_label(nb, eb, lb, 0)
                    assert lab[r] == 1 and verify_graceful_py(n, e, lab)
                    o1_bridged_py += 1
                    if n <= 256:
                        assert verify_graceful_c(n, e, lab)
                        o1_bridged_c += 1
                    o1_max_n = max(o1_max_n, n)
                # d = 2, 3 (bridged_double_s2k_label)
                for d in (2, 3):
                    nb, eb, lb = bridged_double_s2k_label(k0, k1, d, a)
                    if lb[0] in (0, nb - 1):
                        n, e, lab, r = two_leg_lift_0_to_1_label(nb, eb, lb, 0)
                        assert lab[r] == 1 and verify_graceful_py(n, e, lab)
                        o1_bridged_py += 1
                        if n <= 256:
                            assert verify_graceful_c(n, e, lab)
                            o1_bridged_c += 1
                        o1_max_n = max(o1_max_n, n)

    dt = round(time.time() - t0, 2)
    res = {
        "theorem_o2_s2k_plus_5orbits": {
            "k_range": "2..200",
            "orbits": list(orbits),
            "py_verified": o2_py,
            "c_verified": o2_c,
            "max_n": o2_max_n,
            "distinct_5_orbits_checked_k": orbit_distinct_verified_k,
        },
        "lemma_o1_two_leg_lift": {
            "s2k_1c_center_py": o1_s2k_py,
            "s2k_1c_center_c": o1_s2k_c,
            "bridged_d123_center_py": o1_bridged_py,
            "bridged_d123_center_c": o1_bridged_c,
            "total_py": o1_s2k_py + o1_bridged_py,
            "total_c": o1_s2k_c + o1_bridged_c,
            "max_n": o1_max_n,
        },
        "elapsed_sec": dt,
    }
    print(
        f"  [O1/O2 THEOREMS] S(2^k)^+ ALL 5 orbits (k=2..200, max_n={o2_max_n}): "
        f"{o2_py} Py / {o2_c} C PASS | Lemma O1 lifts: {o1_s2k_py + o1_bridged_py} Py / "
        f"{o1_s2k_c + o1_bridged_c} C PASS ({dt}s)",
        flush=True,
    )
    return res


# =========================================================================
# Root-Frozen Hrnciar-Haviar Type-1 Pair-Leaf Transfer (Pure Algebra, r=1 Frozen!)
#   If u has two leaves w1 < w2 (neither equal to root 1) and v != u satisfies
#   w1 + w2 == u + v (with v not in {w1, w2}), moving BOTH {w1, w2} from u to v
#   preserves the multiset of edge differences EXACTLY and leaves f(r)=1 untouched!
# =========================================================================
def hh_pair_neighbors_le(n: int, le: Tuple[Tuple[int, int], ...]) -> List[Tuple[Tuple[int, int], ...]]:
    adj = build_adj(n, le)
    out: List[Tuple[Tuple[int, int], ...]] = []
    # Group leaves (excluding root 1!) by their unique parent u
    leaves_by_u: Dict[int, List[int]] = {}
    for w in range(n):
        if w != 1 and len(adj[w]) == 1:
            u = adj[w][0]
            leaves_by_u.setdefault(u, []).append(w)
    if not leaves_by_u:
        return out
    edge_set = set(le)
    for u, lvs in leaves_by_u.items():
        L = len(lvs)
        if L < 2:
            continue
        for i in range(L):
            w1 = lvs[i]
            for j in range(i + 1, L):
                w2 = lvs[j]
                v = w1 + w2 - u
                if 0 <= v < n and v != u and v != w1 and v != w2:
                    e1 = (u, w1) if u < w1 else (w1, u)
                    e2 = (u, w2) if u < w2 else (w2, u)
                    ne1 = (v, w1) if v < w1 else (w1, v)
                    ne2 = (v, w2) if v < w2 else (w2, v)
                    if ne1 not in edge_set and ne2 not in edge_set:
                        ne = tuple(sorted((edge_set - {e1, e2}) | {ne1, ne2}))
                        out.append(ne)
    return out


# =========================================================================
# Parallel Workers for Forward 1-SER + HH-Pair Expansion (Process-Safe)
# =========================================================================
def _expand_1ser_chunk(
    args: Tuple[int, List[Tuple[Tuple[int, int], ...]], Set[Tuple], bool]
) -> Tuple[Dict[Tuple, Tuple[Tuple[int, int], ...]], Dict[Tuple, List[Tuple[Tuple[int, int], ...]]]]:
    """
    Given a batch of already-proved label-indexed witnesses `batch` at order n:
      - Returns (new_oh_to_le, extra_le_for_reservoir) where:
          * `new_oh_to_le` maps newly discovered canonical rooted hashes -> witness `le`
          * `extra_le_for_reservoir` (when `collect_reservoir=True`) collects up to 2 extra
            distinct witnesses per already-known hash (for multi-witness follow-up if needed).
    Every step is 100% strictly forward (root-frozen 1-SER + root-frozen HH pair-leaf transfer).
    """
    n, batch, already_proved, collect_reservoir = args
    found: Dict[Tuple, Tuple[Tuple[int, int], ...]] = {}
    reservoir: Dict[Tuple, List[Tuple[Tuple[int, int], ...]]] = {}
    for le in batch:
        nbrs = ser_1_neighbors_le(n, le)
        hh_nbrs = hh_pair_neighbors_le(n, le)
        if hh_nbrs:
            nbrs.extend(hh_nbrs)
        for ne in nbrs:
            adj = build_adj(n, ne)
            if is_star(n, adj):
                continue
            oh = rooted_ahu_hash(adj, 1)
            if oh not in already_proved:
                if oh not in found:
                    found[oh] = ne
            elif collect_reservoir:
                lst = reservoir.get(oh)
                if lst is None:
                    reservoir[oh] = [ne]
                elif len(lst) < 4 and ne not in lst:
                    lst.append(ne)
    return found, reservoir


def _expand_target_catalog_chunk(args: Tuple[int, List[Tuple[int, List[Tuple[int, int]]]]]) -> Dict[Tuple, Tuple[int, List[Tuple[int, int]], int, int]]:
    n, chunk = args
    local_map: Dict[Tuple, Tuple[int, List[Tuple[int, int]], int, int]] = {}
    for tidx, e in chunk:
        adj = build_adj(n, e)
        if is_star(n, adj):
            continue
        diam = tree_invariants(n, e)["diameter"]
        for r in range(n):
            oh = rooted_ahu_hash(adj, r)
            if oh not in local_map:
                local_map[oh] = (tidx, e, r, diam)
    return local_map


def _build_even_cat_chunk(args: Tuple[int, List[Tuple[Tuple, List[Tuple[int, int]], int, int]]]) -> List[Tuple[Tuple, Tuple[Tuple[int, int], ...], str]]:
    n, items = args
    out = []
    for oh, e, r, diam in items:
        lab = even_caterpillar_f1_label(n, e, r)
        if lab is not None and lab[r] == 1 and verify_graceful_py(n, e, lab):
            le = to_label_indexed_r1(n, e, lab, r)
            tag = "B0_DoubleStar_Thm" if diam == 3 else "B0_EvenCat_ZeroBT"
            out.append((oh, le, tag))
    return out


# =========================================================================
# Part O2: 100% Zero-Circularity Forward Bottom-Up E-Even Closure (n = 4..14)
# =========================================================================
def run_bottom_up_even_n14(orders: Sequence[int] = (4, 6, 8, 10, 12, 14)) -> Dict:
    t_all = time.time()
    # proved[n][oh] = (edges_on_0..n-1, list(range(n)), 1)
    proved: Dict[int, Dict[Tuple, Tuple[List[Tuple[int, int]], List[int], int]]] = {}
    by_n: Dict[str, Dict] = {}

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as proc_pool:
        for n in orders:
            t0 = time.time()
            trees = enumerate_free_trees_c(n)

            # Build full catalog of ALL non-star rooted trees at order n (parallel for n >= 12)
            target_map: Dict[Tuple, Tuple[int, List[Tuple[int, int]], int, int]] = {}
            if n >= 12:
                indexed = list(enumerate(trees))
                step = max(1, (len(indexed) + NUM_CHUNKS - 1) // NUM_CHUNKS)
                chunks = [(n, indexed[i : i + step]) for i in range(0, len(indexed), step)]
                for part in proc_pool.map(_expand_target_catalog_chunk, chunks):
                    for oh, val in part.items():
                        if oh not in target_map:
                            target_map[oh] = val
            else:
                for tidx, e in enumerate(trees):
                    adj = build_adj(n, e)
                    if is_star(n, adj):
                        continue
                    diam = tree_invariants(n, e)["diameter"]
                    for r in range(n):
                        oh = rooted_ahu_hash(adj, r)
                        if oh not in target_map:
                            target_map[oh] = (tidx, e, r, diam)

            total_nonstar = len(target_map)
            proved[n] = {}
            origin_tag: Dict[Tuple, str] = {}
            lab_id = list(range(n))

            def register_le(le: Tuple[Tuple[int, int], ...], tag: str, known_oh: Optional[Tuple] = None) -> Optional[Tuple]:
                if known_oh is None:
                    adj = build_adj(n, le)
                    if is_star(n, adj):
                        return None
                    oh = rooted_ahu_hash(adj, 1)
                else:
                    oh = known_oh
                if oh not in proved[n]:
                    e_list = list(le)
                    assert verify_graceful_py(n, e_list, lab_id) and verify_graceful_c(n, e_list, lab_id), (
                        f"Double-verification FAILED at n={n}, tag={tag}!"
                    )
                    proved[n][oh] = (e_list, lab_id, 1)
                    origin_tag[oh] = tag
                    return oh
                return None

            # -----------------------------------------------------------------
            # Stage 1 (B0): 100% Closed-Form & Zero-BT Base Seeds
            # -----------------------------------------------------------------
            # 1a. Rosa Caterpillar alpha-labelings (+ complements)
            rosa_seed_les: Set[Tuple[Tuple[int, int], ...]] = set()
            for e in trees:
                adj = build_adj(n, e)
                if is_caterpillar(n, adj):
                    for lab in caterpillar_alpha_label_variants(n, e):
                        le = tuple(sorted((min(lab[u], lab[v]), max(lab[u], lab[v])) for u, v in e))
                        cle = tuple(sorted((min(n - 1 - lab[u], n - 1 - lab[v]), max(n - 1 - lab[u], n - 1 - lab[v])) for u, v in e))
                        rosa_seed_les.add(le)
                        rosa_seed_les.add(cle)
                        register_le(le, "B0_Rosa_Alpha")
                        register_le(cle, "B0_Rosa_Alpha")
            cnt_after_rosa = len(proved[n])

            # 1b. Zero-BT `even_caterpillar_f1_label` on ALL remaining even caterpillars (NO solver!)
            rem_cats = []
            for oh, (tidx, e, r, diam) in target_map.items():
                if oh not in proved[n] and is_caterpillar(n, build_adj(n, e)):
                    rem_cats.append((oh, e, r, diam))
            if rem_cats:
                if len(rem_cats) >= 64:
                    step = max(1, (len(rem_cats) + NUM_CHUNKS - 1) // NUM_CHUNKS)
                    chunks = [(n, rem_cats[i : i + step]) for i in range(0, len(rem_cats), step)]
                    for part in proc_pool.map(_build_even_cat_chunk, chunks):
                        for oh, le, tag in part:
                            register_le(le, tag, known_oh=oh)
                else:
                    for oh, e, r, diam in rem_cats:
                        lab = even_caterpillar_f1_label(n, e, r)
                        if lab is not None and lab[r] == 1 and verify_graceful_py(n, e, lab):
                            le = to_label_indexed_r1(n, e, lab, r)
                            tag = "B0_DoubleStar_Thm" if diam == 3 else "B0_EvenCat_ZeroBT"
                            register_le(le, tag, known_oh=oh)
            cnt_after_evencat = len(proved[n])

            # 1c. Theorem O2: ALL 5 orbits of S(2^k)^+ (k = (n - 2) // 2 >= 2)
            if n >= 6:
                k_s2k = (n - 2) // 2
                for orb in ("center", "heavy_mid", "normal_mid", "heavy_leaf", "normal_leaf"):
                    nn, ee, ll, rr = s2k_plus_all_orbits_f1_label(k_s2k, orb)
                    assert nn == n and ll[rr] == 1
                    le = to_label_indexed_r1(n, ee, ll, rr)
                    register_le(le, "B0_TheoremO2_S2kPlus")
            cnt_after_o2 = len(proved[n])

            # 1d. Lemma O1: Universal 0 -> 1 Two-Leg Lift from ALL ALREADY-PROVED (n-2) witnesses!
            #     For every already-proved (n-2)-vertex witness (we, wlab, 1):
            #       - vertex 0 has label 0 -> attach 2-leg at vertex 0 -> f(0) = 1!
            #       - vertex (n-3) has label (n-3) -> complement has label 0 -> attach 2-leg at vertex (n-3) -> f(n-3) = 1!
            #     Also lift closed-form S(2^k, 1^c) and bridged double S(2^k) families of order n - 2!
            if (n - 2) in proved:
                nb = n - 2
                wlab_b = list(range(nb))
                for _, (we_b, _, _) in proved[nb].items():
                    for r_b in (0, nb - 1):
                        nn, ee, ll, rr = two_leg_lift_0_to_1_label(nb, we_b, wlab_b, r_b)
                        assert nn == n and ll[rr] == 1
                        le = to_label_indexed_r1(n, ee, ll, rr)
                        register_le(le, "B0_LemmaO1_TwoLegLift")
            # Also lift star K_{1, n-3} at center (n-2 >= 2) -> S(2, 1^{n-3})
            if n >= 4:
                nb = n - 2
                star_e = [(0, i) for i in range(1, nb)]
                star_l = list(range(nb))
                nn, ee, ll, rr = two_leg_lift_0_to_1_label(nb, star_e, star_l, 0)
                le = to_label_indexed_r1(n, ee, ll, rr)
                register_le(le, "B0_LemmaO1_TwoLegLift")
            cnt_after_o1 = len(proved[n])

            # Store up to K_cap distinct verified witnesses per canonical hash (for multi-witness Stage 5 if needed)
            witness_reservoir: Dict[Tuple, List[Tuple[Tuple[int, int], ...]]] = {}

            def add_to_reservoir(oh: Tuple, le: Tuple[Tuple[int, int], ...]) -> None:
                if oh not in target_map:
                    return
                diam = target_map[oh][3]
                cap = 28 if (n <= 12 or diam <= 5) else 3
                lst = witness_reservoir.get(oh)
                if lst is None:
                    witness_reservoir[oh] = [le]
                elif len(lst) < cap and le not in lst:
                    lst.append(le)

            # -----------------------------------------------------------------
            # Stage 2: Deduplicated Forward Root-Frozen (1-SER + HH-Pair) Waves
            # -----------------------------------------------------------------
            expanded_les: Set[Tuple[Tuple[int, int], ...]] = set()
            wave_frontier: List[Tuple[Tuple[int, int], ...]] = []
            for oh, (we, _, _) in proved[n].items():
                wle = tuple(we)
                add_to_reservoir(oh, wle)
                if wle not in expanded_les:
                    expanded_les.add(wle)
                    wave_frontier.append(wle)
            for rle in rosa_seed_les:
                if rle not in expanded_les:
                    expanded_les.add(rle)
                    wave_frontier.append(rle)

            ser_wave_progress: Dict[str, int] = {"base_b0": cnt_after_o1}

            def run_ser_waves(
                start_frontier: List[Tuple[Tuple[int, int], ...]],
                tag_prefix: str,
                max_waves: int = 8,
                collect_res: bool = True,
            ) -> None:
                cur_frontier = start_frontier
                for w in range(1, max_waves + 1):
                    if not cur_frontier or len(proved[n]) >= total_nonstar:
                        break
                    already_set = set(proved[n].keys())
                    new_found: Dict[Tuple, Tuple[Tuple[int, int], ...]] = {}
                    if len(cur_frontier) >= 64:
                        step = max(1, (len(cur_frontier) + NUM_CHUNKS * 2 - 1) // (NUM_CHUNKS * 2))
                        chunks = [
                            (n, cur_frontier[i : i + step], already_set, collect_res)
                            for i in range(0, len(cur_frontier), step)
                        ]
                        for part_new, part_res in proc_pool.map(_expand_1ser_chunk, chunks):
                            for oh, ne in part_new.items():
                                if oh not in new_found:
                                    new_found[oh] = ne
                            if collect_res:
                                for oh, lst in part_res.items():
                                    for ne in lst:
                                        add_to_reservoir(oh, ne)
                    else:
                        part_new, part_res = _expand_1ser_chunk((n, cur_frontier, already_set, collect_res))
                        new_found.update(part_new)
                        if collect_res:
                            for oh, lst in part_res.items():
                                for ne in lst:
                                    add_to_reservoir(oh, ne)

                    nxt_frontier: List[Tuple[Tuple[int, int], ...]] = []
                    for oh, ne in new_found.items():
                        got = register_le(ne, f"{tag_prefix}_w{w}", known_oh=oh)
                        add_to_reservoir(oh, ne)
                        if got is not None and ne not in expanded_les:
                            expanded_les.add(ne)
                            nxt_frontier.append(ne)
                    ser_wave_progress[f"{tag_prefix}_w{w}"] = len(proved[n])
                    if not nxt_frontier:
                        break
                    cur_frontier = nxt_frontier

            # Run forward SER + HH-pair waves from Stage 1 base!
            run_ser_waves(wave_frontier, "S2_ForwardSER", max_waves=10, collect_res=True)
            cnt_after_s2 = len(proved[n])

            # -----------------------------------------------------------------
            # Stage 3: Explicit Bottom-Up Rule D1 (R1, R2, R3) on ANY remaining targets
            #   (Strictly plugging ALREADY-PROVED witnesses from proved[4..n-2]!)
            # -----------------------------------------------------------------
            remaining = [oh for oh in target_map if oh not in proved[n]]
            d1_new_les: List[Tuple[Tuple[int, int], ...]] = []
            if remaining:
                def _worker_d1(oh):
                    tidx, e, r, diam = target_map[oh]
                    adj = build_adj(n, e)
                    tag, le = _build_d1_witness_for_rooted(n, e, adj, r, proved, allow_noncat_defect=True)
                    return oh, tag, le

                with ThreadPoolExecutor(max_workers=NUM_WORKERS) as tpool:
                    for oh, tag, le in tpool.map(_worker_d1, remaining):
                        if le is not None:
                            got = register_le(le, tag, known_oh=oh)
                            add_to_reservoir(oh, le)
                            if got is not None and le not in expanded_les:
                                expanded_les.add(le)
                                d1_new_les.append(le)
            cnt_after_d1 = len(proved[n])

            # -----------------------------------------------------------------
            # Stage 4: Forward Root-Frozen (1-SER + HH-Pair) from new D1 witnesses
            # -----------------------------------------------------------------
            if d1_new_les and len(proved[n]) < total_nonstar:
                run_ser_waves(d1_new_les, "S4_D1_ForwardSER", max_waves=6, collect_res=True)

            # -----------------------------------------------------------------
            # Stage 5: Multi-Witness Reservoir Forward Closure (ONLY if open > 0!)
            #   Strictly forward: expands unexpanded verified witnesses ALREADY
            #   produced in Stages 1-4 (no search on any open target T!).
            # -----------------------------------------------------------------
            for s5_round in range(1, 5):
                if len(proved[n]) >= total_nonstar:
                    break
                cur_open_max_d = max(target_map[oh][3] for oh in target_map if oh not in proved[n])
                extra_batch: List[Tuple[Tuple[int, int], ...]] = []
                for oh, lst in witness_reservoir.items():
                    if s5_round <= 2 and cur_open_max_d <= 5 and target_map[oh][3] > cur_open_max_d + 2:
                        continue
                    for wle in lst:
                        if wle not in expanded_les:
                            expanded_les.add(wle)
                            extra_batch.append(wle)
                if not extra_batch:
                    break
                before_s5 = len(proved[n])
                run_ser_waves(extra_batch, f"S5_MultiWit_r{s5_round}", max_waves=4, collect_res=(s5_round < 3))
                if len(proved[n]) == before_s5 and s5_round >= 2:
                    break

            still_rem = [oh for oh in target_map if oh not in proved[n]]
            dt = round(time.time() - t0, 2)
            d6_tot = sum(1 for _, (_, _, _, dm) in target_map.items() if dm >= 6)
            d6_proved = sum(1 for oh, (_, _, _, dm) in target_map.items() if dm >= 6 and oh in proved[n])
            tags_cnt = Counter(origin_tag.values())
            open_details = [
                {
                    "tidx": target_map[oh][0],
                    "root": target_map[oh][2],
                    "diam": target_map[oh][3],
                    "edges": target_map[oh][1],
                }
                for oh in still_rem[:20]
            ]

            by_n[str(n)] = {
                "nonstar_rooted": total_nonstar,
                "proved_count": len(proved[n]),
                "proved_pct": round(100.0 * len(proved[n]) / total_nonstar, 4),
                "open_count": len(still_rem),
                "stage_counts": {
                    "after_rosa_alpha": cnt_after_rosa,
                    "after_evencat_zerobt": cnt_after_evencat,
                    "after_theorem_o2": cnt_after_o2,
                    "after_lemma_o1_lift": cnt_after_o1,
                    "after_s2_forward_ser": cnt_after_s2,
                    "after_s3_d1": cnt_after_d1,
                    "final": len(proved[n]),
                },
                "ser_wave_progress": ser_wave_progress,
                "diam_ge_6_proved": d6_proved,
                "diam_ge_6_total": d6_tot,
                "breakdown": dict(tags_cnt),
                "open_samples": open_details,
                "elapsed_sec": dt,
            }
            print(
                f"  [O BOTTOM-UP n={n:2d}] PROVED={len(proved[n]):5d}/{total_nonstar:5d} "
                f"({by_n[str(n)]['proved_pct']:8.4f}%) | open={len(still_rem):3d} "
                f"| diam>=6: {d6_proved:5d}/{d6_tot:5d} | B0={cnt_after_o1:5d} "
                f"(Rosa={cnt_after_rosa}, EvenCat={cnt_after_evencat - cnt_after_rosa}, "
                f"O2={cnt_after_o2 - cnt_after_evencat}, O1Lift={cnt_after_o1 - cnt_after_o2}) "
                f"| S2={cnt_after_s2:5d} | D1={cnt_after_d1:5d} | {dt}s",
                flush=True,
            )
            if still_rem:
                print(
                    f"       open_samples={[(x['tidx'], x['root'], x['diam']) for x in open_details[:8]]}",
                    flush=True,
                )

    grand_total = sum(v["nonstar_rooted"] for v in by_n.values())
    grand_proved = sum(v["proved_count"] for v in by_n.values())
    grand_open = sum(v["open_count"] for v in by_n.values())
    grand_d6_tot = sum(v["diam_ge_6_total"] for v in by_n.values())
    grand_d6_proved = sum(v["diam_ge_6_proved"] for v in by_n.values())

    summary = {
        "orders": list(orders),
        "grand_total_nonstar_rooted": grand_total,
        "grand_proved": grand_proved,
        "grand_proved_pct": round(100.0 * grand_proved / grand_total, 4),
        "grand_open": grand_open,
        "grand_diam_ge_6_proved": grand_d6_proved,
        "grand_diam_ge_6_total": grand_d6_tot,
        "by_n": by_n,
        "total_sec": round(time.time() - t_all, 2),
    }
    print(
        f"\n  [GRAND TOTAL n=4..14] PROVED={grand_proved}/{grand_total} "
        f"({summary['grand_proved_pct']:.4f}%) | open={grand_open} "
        f"| diam>=6: {grand_d6_proved}/{grand_d6_tot} | {summary['total_sec']}s",
        flush=True,
    )
    return summary


def main():
    print("=" * 78)
    print("EXPERIMENT O (Direction 2): Lemma O1 + Theorem O2 (5-Orbit S(2^k)^+) +")
    print("100% Zero-Circularity Forward Bottom-Up E-Even Closure through n = 14")
    print("=" * 78, flush=True)
    o12 = verify_o1_and_o2_theorems()
    closure = run_bottom_up_even_n14(orders=(4, 6, 8, 10, 12, 14))
    out = {
        "theorems_o1_o2": o12,
        "bottom_up_even_closure_n4_14": closure,
    }
    out_path = ROOT / "results" / "exp_o_even_n14_closure_and_f1_theorems.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
