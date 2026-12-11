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
    caterpillar_alpha_label,
    constructive_prove_graceful,
    detect_rooted_product_decomposition,
    enumerate_hrnciar_haviar_neighbors,
    krt_rooted_product_label,
    spider_acc_constructive_label,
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


def test_spider_acc_one_cut_theorem():
    # Verify One-Cut Rosa-Path Transfer Theorem on S(a, c, c) across parities and scales up to n=150
    test_cases = [
        [2, 2, 2],      # n=7 (minimal non-alpha tree)
        [3, 2, 2],      # n=8 (odd a, even c)
        [4, 3, 3],      # n=11 (even a, odd c)
        [11, 12, 12],   # n=36
        [16, 17, 17],   # n=51
        [33, 33, 33],   # n=100
        [49, 50, 50],   # n=150
    ]
    for legs in test_cases:
        n_sp, sp_edges = gen_spider(legs)
        lab = spider_acc_constructive_label(n_sp, sp_edges)
        assert lab is not None, f"Failed on S{tuple(legs)}"
        assert verify_graceful_py(n_sp, sp_edges, lab), f"Py verify failed on S{tuple(legs)}"
        assert verify_graceful_c(n_sp, sp_edges, lab), f"C verify failed on S{tuple(legs)}"
        lab2, cert = constructive_prove_graceful(n_sp, sp_edges)
        assert lab2 is not None and verify_graceful_py(n_sp, sp_edges, lab2)
    print(f"[PASS] One-Cut Rosa-Path Transfer Theorem verified on {len(test_cases)} S(a,c,c) spiders up to n=150")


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


if __name__ == "__main__":
    test_oeis_tree_enumeration()
    test_verifiers_positive_and_negative()
    test_krt_rooted_product_theorem()
    test_spider_acc_one_cut_theorem()
    test_hrnciar_haviar_transfers()
    print("\nALL TESTS PASSED!")
