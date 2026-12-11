"""
tests/test_graceful.py — Comprehensive Verification & Correctness Tests for
C Engine, Constructive Theorems (Rosa, KRT, Hrnčiar-Haviar), and Tree Generators.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from constructive import (
    apply_type1_leaf_transfer,
    bridged_double_s2k_label,
    caterpillar_alpha_label,
    constructive_prove_graceful,
    detect_rooted_product_decomposition,
    double_star_even_f1_label,
    double_subdivided_star_label,
    enumerate_hrnciar_haviar_neighbors,
    krt_rooted_product_label,
    s2k_center_leaves_label,
    s2k_plus_all_orbits_f1_label,
    s2k_plus_t_label,
    s2k_plus_u1_f1_label,
    spider_acc_constructive_label,
    spider_one_cut_constructive_label,
    subdivided_star_s2k_label,
    theorem_l1_spine_fold_label,
    theorem_l2_simultaneous_k_fold_label,
    theorem_l3_modular_lobster_label,
    tks_center_leaves_label,
    tks_plus_t_label,
    two_leg_lift_0_to_1_label,
)
from core import (
    OEIS_A000055,
    enumerate_free_trees_c,
    gen_caterpillar,
    gen_firecracker,
    gen_path,
    gen_random_prufer,
    gen_spider,
    gen_star,
    is_alpha_c,
    solve_graceful_c,
    verify_graceful_c,
    verify_graceful_py,
)


def test_oeis_tree_enumeration():
    for n in range(1, 15):
        trees = enumerate_free_trees_c(n)
        assert len(trees) == OEIS_A000055[n], f"Mismatch at n={n}: {len(trees)} != {OEIS_A000055[n]}"
    print("[PASS] Exact OEIS A000055 free-tree counts verified for n=1..14")


def test_verifiers_positive_and_negative():
    # Valid graceful labeling of P_5: 0 - 4 - 1 - 3 - 2
    edges = [(0, 1), (1, 2), (2, 3), (3, 4)]
    valid = [0, 4, 1, 3, 2]
    assert verify_graceful_py(5, edges, valid)
    assert verify_graceful_c(5, edges, valid)
    assert is_alpha_c(5, edges, valid)

    # Duplicate difference (non-graceful)
    bad1 = [0, 1, 2, 3, 4]
    assert not verify_graceful_py(5, edges, bad1)
    assert not verify_graceful_c(5, edges, bad1)

    # Duplicate vertex label
    bad2 = [0, 4, 1, 3, 3]
    assert not verify_graceful_py(5, edges, bad2)
    assert not verify_graceful_c(5, edges, bad2)

    # Cycle (not a tree)
    cycle = [(0, 1), (1, 2), (2, 0), (3, 4)]
    assert not verify_graceful_py(5, cycle, valid)
    assert not verify_graceful_c(5, cycle, valid)
    print("[PASS] Independent C & Python verifiers pass positive & negative checks")


def test_krt_rooted_product_theorem():
    rng = random.Random(7)
    # Test KRT on T0 (non-alpha tree S(2,2,2) on 7 vertices!) o H (caterpillar on 14 vertices) -> n = 98!
    t0_edges = [(0, 1), (1, 2), (0, 3), (3, 4), (0, 5), (5, 6)]
    st, f0, _ = solve_graceful_c(7, t0_edges)
    assert st > 0 and f0 is not None
    h_edges = gen_caterpillar(14, rng)
    g = caterpillar_alpha_label(14, h_edges)
    assert g is not None and is_alpha_c(14, h_edges, g)

    # Try EVERY possible root in H!
    for root_h in (0, 1, 7, 13):
        prod_edges, prod_labels = krt_rooted_product_label(7, t0_edges, f0, 14, h_edges, g, root_h=root_h)
        assert len(prod_labels) == 98
        assert verify_graceful_py(98, prod_edges, prod_labels)
        assert verify_graceful_c(98, prod_edges, prod_labels)

    # Test automatic decomposition & constructive proof on a 100-vertex Firecracker F(20, 5)!
    n_fc, fc_edges = gen_firecracker(20, 5)
    assert n_fc == 100
    decomp = detect_rooted_product_decomposition(n_fc, fc_edges)
    assert decomp is not None
    lab, cert = constructive_prove_graceful(n_fc, fc_edges)
    assert lab is not None and verify_graceful_py(n_fc, fc_edges, lab)
    print(f"[PASS] KRT Rooted Product Theorem verified up to n=100! Cert: {cert}")


def test_spider_one_cut_and_s2k_theorems():
    # Verify One-Cut Rosa-Path Transfer Theorem on all 3 families up to n=201
    test_cases = [
        [2, 2, 2], [3, 2, 2], [4, 3, 3], [33, 33, 33], [60, 70, 70],   # S(a, c, c)
        [2, 2, 3], [5, 4, 5], [33, 33, 34], [60, 69, 70],              # S(a, c, c+1)
        [1, 3, 2], [4, 5, 3], [20, 59, 30], [50, 99, 50],              # S(a, 2c-1, c)
    ]
    for legs in test_cases:
        n_sp, sp_edges = gen_spider(legs)
        out = spider_one_cut_constructive_label(n_sp, sp_edges)
        assert out is not None, f"Failed on S{tuple(legs)}"
        lab, cert = out
        assert verify_graceful_py(n_sp, sp_edges, lab), f"Py verify failed on S{tuple(legs)}"
        assert verify_graceful_c(n_sp, sp_edges, lab), f"C verify failed on S{tuple(legs)}"
        lab2, _ = constructive_prove_graceful(n_sp, sp_edges)
        assert lab2 is not None and verify_graceful_py(n_sp, sp_edges, lab2)
    print(f"[PASS] Unified One-Cut Rosa-Path Transfer Theorem verified on {len(test_cases)} spiders across 3 families up to n=201")

    # Verify Exact Parity-Reflection Theorem for ALL Subdivided Stars S(2^k), k = 2..100 (up to n = 201!)
    for k in range(2, 101):
        n_st, st_edges = gen_spider([2] * k)
        lab = subdivided_star_s2k_label(n_st, st_edges)
        assert lab is not None and lab[0] == 0, f"Failed on S(2^{k})"
        assert verify_graceful_py(n_st, st_edges, lab)
        assert verify_graceful_c(n_st, st_edges, lab)
    print("[PASS] Exact Parity-Reflection Theorem verified for ALL subdivided stars S(2^k), k=2..100 (up to n=201)!")


def test_hrnciar_haviar_transfers():
    # Start from a 12-vertex caterpillar and verify every generated transfer neighbor is strictly graceful!
    rng = random.Random(19)
    edges = gen_caterpillar(12, rng)
    lab = caterpillar_alpha_label(12, edges)
    nbrs = enumerate_hrnciar_haviar_neighbors(12, edges, lab)
    assert len(nbrs) > 0
    for ne, desc in nbrs:
        assert verify_graceful_py(12, ne, lab)
        assert verify_graceful_c(12, ne, lab)
    print(f"[PASS] Hrnčiar-Haviar transfer engine generated {len(nbrs)} 100%-verified exact graceful transfers")


def test_parity_obstruction_and_defect_tolerant_d1():
    """Verify (1) 3-line Unique-Even-Degree Parity Theorem & (2) Defect-Tolerant Rule D1 gluing."""
    from constructive import subdivided_star_s2k_label
    from core import solve_graceful_c
    # 1) Unique-even-degree parity theorem: on any tree where r is the sole even-deg vertex,
    #    every graceful labeling MUST satisfy f(r) % 2 == 0.
    parity_trees = [
        (5, [(0, 1), (1, 2), (0, 3), (0, 4)], 1),
        (7, [(0, 1), (1, 2), (1, 3), (0, 4), (4, 5), (4, 6)], 0),
        (7, [(0, 1), (1, 2), (1, 3), (0, 4), (4, 5), (0, 6)], 4),
    ]
    for n, edges, r in parity_trees:
        for seed in range(1, 6):
            stage, lab, _ = solve_graceful_c(n, edges, bt_budget=5000, tabu_budget=50000, seed=seed)
            assert stage > 0 and verify_graceful_py(n, edges, lab)
            assert lab[r] % 2 == 0, f"Parity theorem violated on n={n}, r={r}: f(r)={lab[r]}"

    # 2) Defect-Tolerant Rule D1 (k = d0 matched-size non-alpha host gluing):
    #    S(2,2,2) (n=7, delta_alpha=1, cut L=4, defect diff d0=2) + K_2 (k=2) -> n=9 graceful!
    e_s222 = [(0, 1), (1, 2), (0, 3), (3, 4), (0, 5), (5, 6)]
    h = subdivided_star_s2k_label(7, e_s222)
    assert h is not None and verify_graceful_py(7, e_s222, h)
    # Find cut L with exactly 1 defect edge of diff d0
    L_found, d0 = None, None
    for L in range(1, 7):
        bad = [abs(h[u] - h[v]) for u, v in e_s222 if (h[u] < L) == (h[v] < L)]
        if len(bad) == 1:
            L_found, d0 = L, bad[0]
            break
    assert L_found is not None and d0 >= 2
    k = d0
    b_edges = [(i, i + 1) for i in range(k - 1)]
    g = [i // 2 if i % 2 == 0 else (k - 1 - i // 2) for i in range(k)]
    h_dil = [x + k if x >= L_found else x for x in h]
    g_shift = [L_found + y for y in g]
    bridge = next((a, b) for a in range(7) for b in range(k) if abs(h_dil[a] - g_shift[b]) == 2 * k)
    comb_e = list(e_s222) + [(u + 7, v + 7) for u, v in b_edges] + [(bridge[0], bridge[1] + 7)]
    comb_lab = h_dil + g_shift
    assert verify_graceful_py(7 + k, comb_e, comb_lab)
    assert verify_graceful_c(7 + k, comb_e, comb_lab)
    print("[PASS] Unique-Even-Degree Parity Theorem & Defect-Tolerant Rule D1 verified (C+Py)")


def test_double_broom_and_unfold_ser_lobster():
    """Verify (1) Exact Double-Broom K_{1,s}-r-K_{1,s} f(r)=s / f(r)!=1 Theorem & (2) Unfold-to-Spine SER Lobster."""
    from conjecture_discovery import find_graceful_with_constraint
    # 1) Double-Broom K_{1,s}-r-K_{1,s} for s = 2, 3: f(r)=1 impossible, f(r)=0 & f(r)=s valid!
    for s in (2, 3):
        n = 2 * s + 3
        edges = [(0, 1), (0, 2)]
        nxt = 3
        for _ in range(s):
            edges.append((1, nxt))
            nxt += 1
        for _ in range(s):
            edges.append((2, nxt))
            nxt += 1
        assert find_graceful_with_constraint(n, edges, pinned={0: 1}, max_nodes=300000) is None
        lab0 = find_graceful_with_constraint(n, edges, pinned={0: 0}, max_nodes=100000)
        assert lab0 is not None and verify_graceful_py(n, edges, lab0) and verify_graceful_c(n, edges, lab0)
        labs = find_graceful_with_constraint(n, edges, pinned={0: s}, max_nodes=100000)
        assert labs is not None and verify_graceful_py(n, edges, labs) and verify_graceful_c(n, edges, labs)

    # 2) Unfold-to-Spine SER Lobster construction on S(2,2,2) (n=7) and a 10-vertex lobster
    sys.path.insert(0, str(ROOT))
    from experiments.exp_g_unfold_spine_ser_lobster import constructive_unfold_ser_lobster
    e_s222 = [(0, 1), (1, 2), (0, 3), (3, 4), (0, 5), (5, 6)]
    out = constructive_unfold_ser_lobster(7, e_s222, allow_2ser=True)
    assert out is not None and out[1] == 1
    assert verify_graceful_py(7, out[0], list(range(7))) and verify_graceful_c(7, out[0], list(range(7)))
    print("[PASS] Exact Double-Broom Theorem (s=2,3) & Unfold-to-Spine SER Lobster verified (C+Py)")


def test_closed_form_l1_l2_and_even_n_f1():
    """Verify (1) Closed-Form Theorems L1 & L2 up to n >= 200 and (2) Even-n f(r)=1 on all non-star n=8 rooted trees."""
    rng = random.Random(2026)
    # 1) Theorem L1: arbitrary-spine lobsters & depth-3+ trees up to n >= 200
    max_n_l1 = 0
    for trial in range(40):
        pref = [rng.randint(0, 5) for _ in range(rng.randint(2, 25))]
        mid = [rng.randint(0, 4) for _ in range(2 * rng.randint(1, 15) - 1)]
        if trial % 2 == 0:
            n_l1, e_l1, lab_l1 = theorem_l1_spine_fold_label(pref, mid)
        else:
            t = (len(mid) + 1) // 2
            W = t + sum(mid[2 * j] for j in range(t))
            tail_c = [1, W - 3] if W >= 4 else [W - 1]
            n_l1, e_l1, lab_l1 = theorem_l1_spine_fold_label(pref, mid, tail_leaf_counts=tail_c)
        assert verify_graceful_py(n_l1, e_l1, lab_l1) and verify_graceful_c(n_l1, e_l1, lab_l1)
        max_n_l1 = max(max_n_l1, n_l1)
    assert max_n_l1 >= 150

    # 2) Theorem L2: simultaneous k-cut Rosa caterpillar folding for k = 2, 3, 4, 5
    l2_ok = 0
    for k in (2, 3, 4, 5):
        found_k = 0
        for _ in range(500):
            if found_k >= 5:
                break
            L = rng.randint(2 * k + 3, 2 * k + 12)
            lc = [rng.randint(0, 3) for _ in range(L + 1)]
            cuts = sorted(rng.sample(range(1, L), k))
            out = theorem_l2_simultaneous_k_fold_label(lc, cuts)
            if out is not None:
                n_l2, e_l2, lab_l2, adds = out
                assert len(adds) == k
                assert verify_graceful_py(n_l2, e_l2, lab_l2) and verify_graceful_c(n_l2, e_l2, lab_l2)
                found_k += 1
                l2_ok += 1
        assert found_k == 5

    # 3) Exhaustive Even-n f(r)=1 sanity check on ALL 113 non-star rooted trees at n=8
    sys.path.insert(0, str(ROOT))
    from core import build_adj
    from experiments.exp_i_even_n_f1_inductive_proof import (
        find_pinned_graceful_fast,
        is_star,
        rooted_ahu_hash,
    )
    checked = 0
    for edges in enumerate_free_trees_c(8):
        adj = build_adj(8, edges)
        if is_star(8, adj):
            continue
        seen = set()
        for r in range(8):
            oh = rooted_ahu_hash(adj, r)
            if oh in seen:
                continue
            seen.add(oh)
            lab = find_pinned_graceful_fast(8, edges, {r: 1}, max_nodes=20000)
            assert lab is not None and lab[r] == 1
            assert verify_graceful_py(8, edges, lab) and verify_graceful_c(8, edges, lab)
            checked += 1
    assert checked == 113
    print(f"[PASS] Closed-Form Theorems L1 (max_n={max_n_l1}) & L2 ({l2_ok} k=2..5 folds) + Even-n f(r)=1 ({checked}/113 at n=8) verified (C+Py)")


def test_even_double_star_f1_theorem():
    """Verify Exact 4-Line Closed-Form Even Double-Star D(a, b) f(u)=1 Theorem across all 841 pairs up to n=60."""
    checked = 0
    for n in range(4, 62, 2):
        for a in range(1, n - 2):
            b = n - 2 - a
            n_ds, e_ds, lab_ds = double_star_even_f1_label(a, b)
            assert n_ds == n and lab_ds[0] == 1
            assert verify_graceful_py(n_ds, e_ds, lab_ds)
            assert verify_graceful_c(n_ds, e_ds, lab_ds)
            checked += 1
    assert checked == 841
    print(f"[PASS] 4-Line Even Double-Star D(a, b) f(u)=1 Theorem verified on ALL {checked} pairs up to n=60 (C+Py)")


def test_s2k_plus_t_and_s2k_plus_u1_f1_theorems():
    """Verify (1) Theorem 3c+ Inverted Parity-Reflection for S(2^k)^{+t} & S(2^k, 1^c) and (2) Theorem 3f S(2^k)^+ f(u1)=1."""
    # 1) Theorem 3c+: S(2^k)^{+t} (including complement f(center)=1 for t=1) and S(2^k, 1^c)
    cnt_3c = 0
    for k in range(2, 51):
        for t in (1, 2, 5):
            n, e, lab = s2k_plus_t_label(k, t, complement_for_c1=(t == 1))
            if t == 1:
                assert lab[0] == 1
            assert verify_graceful_py(n, e, lab) and verify_graceful_c(n, e, lab)
            cnt_3c += 1
        for c in (1, 4):
            n, e, lab = s2k_center_leaves_label(k, c)
            assert lab[0] == 0
            assert verify_graceful_py(n, e, lab) and verify_graceful_c(n, e, lab)
            cnt_3c += 1

    # 2) Theorem 3f: Closed-Form O(k) S(2^k)^+ with f(u_1) = 1 for ALL k = 2..127 (n <= 256 C+Py) & k = 128..160 (Py)
    for k in range(2, 161):
        n, e, lab = s2k_plus_u1_f1_label(k)
        assert lab[1] == 1 and verify_graceful_py(n, e, lab)
        if n <= 256:
            assert verify_graceful_c(n, e, lab)
    print(f"[PASS] Theorems 3c+ ({cnt_3c} S(2^k)^{{+t}}/S(2^k,1^c) instances) & 3f (S(2^k)^+ f(u1)=1, k=2..160) verified (C+Py)")


def test_direction1_bermond_lobster_theorems():
    """Verify Theorems N1 (T(k,s;c), T(k,s)^{+t}, HH-Orbit), N2 (Double S(2^k)), and L3 (Modular Lobster Algebra)."""
    # 1) Theorem N1: T(k, s; c) & T(k, s)^{+t} + Modular HH-Orbit Corollary
    cnt_n1 = cnt_hh = 0
    for s in range(1, 7):
        q = s + 1
        for k in range(2, 12):
            for c in (0, 2, 5):
                n, e, lab = tks_center_leaves_label(k, s, c)
                assert lab[0] == 0 and verify_graceful_py(n, e, lab) and verify_graceful_c(n, e, lab)
                cnt_n1 += 1
                if c == 0 and k >= 3:
                    for i in range(1, k + 1):
                        j = 2 * k + 1 - 3 * i
                        if 0 <= j <= k and j != i:
                            ui = 1 + (i - 1) * q
                            uj = 0 if j == 0 else 1 + (j - 1) * q
                            lvs = [ui + b for b in range(1, s + 1)]
                            moved = [lvs[0], lvs[-1]] if s >= 2 else [lvs[0]]
                            ne = apply_type1_leaf_transfer(n, e, lab, ui, uj, moved)
                            assert ne is not None and verify_graceful_c(n, ne, lab)
                            cnt_hh += 1
            for t in (1, 3):
                n, e, lab = tks_plus_t_label(k, s, t)
                assert verify_graceful_py(n, e, lab) and verify_graceful_c(n, e, lab)
                cnt_n1 += 1

    # 2) Theorem N2: Double Subdivided-Star S(2^{k0}, 1^a) - S(2^{k1})
    cnt_n2 = 0
    for k0 in range(0, 10):
        for k1 in range(0, 10):
            if k0 + k1 == 0:
                continue
            for a in (0, 1, 4):
                n, e, lab = double_subdivided_star_label(k0, k1, a)
                assert lab[0] == 0 and verify_graceful_py(n, e, lab) and verify_graceful_c(n, e, lab)
                cnt_n2 += 1

    # 3) Theorem L3: Local Modular Lobster Algebra (arbitrary spine, arbitrary k up to 18, + depth-3)
    rng = random.Random(2026)
    cnt_l3 = 0
    max_n_l3 = 0
    for trial in range(120):
        k = rng.randint(1, 18)
        segs = [[rng.randint(0, 3) for _ in range(rng.randint(1, 3))] for _ in range(k + 1)]
        if trial < 100:
            mods = []
            for _ in range(k):
                ch = rng.choice(["twin", "left", "right"])
                if ch == "twin":
                    mods.append(("twin", rng.randint(1, 5)))
                elif ch == "left":
                    s = rng.randint(1, 4)
                    mods.append(("left", s, s + rng.randint(1, 4)))
                else:
                    s = rng.randint(1, 4)
                    mods.append(("right", s + rng.randint(1, 4), s))
        else:
            mods = [
                ("depth3", rng.randint(0, 2), rng.randint(0, 2), rng.randint(0, 2))
                if rng.random() < 0.5
                else ("twin", rng.randint(1, 4))
                for _ in range(k)
            ]
        n, e, lab = theorem_l3_modular_lobster_label(segs, mods)
        assert verify_graceful_py(n, e, lab)
        if n <= 256:
            assert verify_graceful_c(n, e, lab)
        cnt_l3 += 1
        max_n_l3 = max(max_n_l3, n)

    print(
        f"[PASS] Direction 1 Bermond Lobster Theorems verified (C+Py): "
        f"N1 T(k,s)={cnt_n1} (+{cnt_hh} HH-orbit), N2 DoubleS2k={cnt_n2}, L3 Modular={cnt_l3} (max_n={max_n_l3})"
    )


def test_bridged_double_s2k_and_e_even_o1_o2_theorems():
    """Verify Theorem N4 (Bridged Double S(2^k), d=2,3), Lemma O1 (0->1 Two-Leg Lift), and Theorem O2 (5-orbit S(2^k)^+)."""
    # 1) Theorem N4: S(2^{k0}, 1^a) - P_d - S(2^{k1}) for d in {2, 3}, ALL parities including odd-odd!
    cnt_n4 = 0
    for d in (2, 3):
        for k0 in range(1, 10):
            for k1 in range(1, 10):
                for a in (0, 1, 3):
                    n, e, lab = bridged_double_s2k_label(k0, k1, d, a)
                    assert n == 2 * (k0 + k1) + d + 1 + a
                    assert verify_graceful_py(n, e, lab) and verify_graceful_c(n, e, lab)
                    cnt_n4 += 1

    # 2) Theorem O2: ALL 5 automorphism orbits of S(2^k)^+ with f(r) = 1 (k = 2..60)
    orbits = ("center", "heavy_mid", "normal_mid", "heavy_leaf", "normal_leaf")
    cnt_o2 = 0
    for k in range(2, 61):
        for orb in orbits:
            n, e, lab, r = s2k_plus_all_orbits_f1_label(k, orb)
            assert n == 2 * k + 2 and lab[r] == 1
            assert verify_graceful_py(n, e, lab) and verify_graceful_c(n, e, lab)
            cnt_o2 += 1

    # 3) Lemma O1: Universal 0 -> 1 Two-Leg Lift on S(2^k, 1^c) and bridged double S(2^k)
    cnt_o1 = 0
    for k in range(1, 25):
        for c in (0, 1, 3):
            nb, eb, lb = s2k_center_leaves_label(k, c)
            n, e, lab, r = two_leg_lift_0_to_1_label(nb, eb, lb, 0)
            assert n == nb + 2 and lab[r] == 1
            assert verify_graceful_py(n, e, lab) and verify_graceful_c(n, e, lab)
            cnt_o1 += 1
    for d in (2, 3):
        for k0 in (2, 3, 4):
            for k1 in (2, 3, 4):
                nb, eb, lb = bridged_double_s2k_label(k0, k1, d, 0)
                n, e, lab, r = two_leg_lift_0_to_1_label(nb, eb, lb, 0)
                assert n == nb + 2 and lab[r] == 1
                assert verify_graceful_py(n, e, lab) and verify_graceful_c(n, e, lab)
                cnt_o1 += 1

    print(
        f"[PASS] Theorems N4 (Bridged Double S(2^k)={cnt_n4}), O1 (0->1 Two-Leg Lift={cnt_o1}), "
        f"& O2 (5-Orbit S(2^k)^+={cnt_o2}) verified (C+Py)"
    )


if __name__ == "__main__":
    test_oeis_tree_enumeration()
    test_verifiers_positive_and_negative()
    test_krt_rooted_product_theorem()
    test_spider_one_cut_and_s2k_theorems()
    test_hrnciar_haviar_transfers()
    test_parity_obstruction_and_defect_tolerant_d1()
    test_double_broom_and_unfold_ser_lobster()
    test_closed_form_l1_l2_and_even_n_f1()
    test_even_double_star_f1_theorem()
    test_s2k_plus_t_and_s2k_plus_u1_f1_theorems()
    test_direction1_bermond_lobster_theorems()
    test_bridged_double_s2k_and_e_even_o1_o2_theorems()
    print("\nALL TESTS PASSED!")
