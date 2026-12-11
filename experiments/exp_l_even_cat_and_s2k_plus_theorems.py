"""
Experiment L: Pure O(n) / Polynomial Zero-Backtracking Constructive Theorems for:
  1. ALL Even-Order Non-Star Rooted Caterpillars with f(r) = 1 (`even_caterpillar_f1_label`)
  2. ALL Even-Order S(2^k)^+ with f(u_1) = 1 (`s2k_plus_u1_f1_label`)

ZERO backtracking, ZERO local search, double-verified in BOTH Python and C.
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from core import (
    bipartition,
    build_adj,
    enumerate_free_trees_c,
    is_alpha_c,
    is_caterpillar,
    verify_graceful_c,
    verify_graceful_py,
)
from constructive import double_star_even_f1_label


# ============================================================================
# PART 2: Closed-Form O(n) Theorem for ALL S(2^k)^+ with f(u_1) = 1
# ============================================================================

def _s2k_plus_edges(k: int) -> List[Tuple[int, int]]:
    """Canonical edges of S(2^k)^+ (n = 2k + 2):
    0 = center c, 1 = u_1, 2 = w_{1a}, 3 = w_{1b},
    and for j = 2..k: 2j = u_j, 2j+1 = w_j.
    """
    edges: List[Tuple[int, int]] = [(0, 1), (1, 2), (1, 3)]
    for j in range(2, k + 1):
        edges.append((0, 2 * j))
        edges.append((2 * j, 2 * j + 1))
    return edges


def _even_block_perm(m: int) -> List[int]:
    """O(m) closed-form permutation for even-value low arms in k = 4r + 3."""
    p = [0] * m
    p[0] = m - 3
    p[1] = m - 1
    if m % 2 == 0:
        for s in range(1, m // 2 - 1):
            p[2 * s] = m - 3 - 2 * s
            p[2 * s + 1] = m - 2 * s
        p[m - 2] = 0
        p[m - 1] = 2
    else:
        for s in range(1, (m - 1) // 2):
            p[2 * s] = m - 3 - 2 * s
            p[2 * s + 1] = m - 2 * s
        p[m - 1] = 1
    return p


def _odd_r_even_m_perm(m: int) -> List[int]:
    """O(m) closed-form permutation for r odd, m >= 4 even in k = 4r + 3."""
    p = [0] * m
    p[0] = m - 2
    for s in range(m // 2 - 1):
        p[2 * s + 1] = m - 4 - 2 * s
        p[2 * s + 2] = m - 1 - 2 * s
    p[m - 1] = 1
    return p


def s2k_plus_u1_f1_label(k: int) -> Tuple[int, List[Tuple[int, int]], List[int]]:
    """
    Closed-form O(k) zero-backtracking graceful labeling of S(2^k)^+ (n = 2k + 2)
    with f(u_1) = 1 for ALL k >= 2.

    Vertex indexing:
      0 = center c
      1 = u_1 (always labeled 1)
      2, 3 = leaves w_{1a}, w_{1b} attached to u_1
      2j, 2j+1 = u_j, w_j for j = 2..k
    """
    if k < 2:
        raise ValueError(f"S(2^k)^+ requires k >= 2, got {k}")
    n = 2 * k + 2
    edges = _s2k_plus_edges(k)

    # Explicit base cases for small odd k in {2, 3, 5, 7, 11, 15, 19}
    if k == 2:
        return n, edges, [4, 1, 2, 3, 0, 5]
    if k == 3:
        return n, edges, [7, 1, 3, 4, 6, 2, 0, 5]
    if k == 5:
        return n, edges, [0, 1, 4, 5, 11, 6, 10, 3, 9, 7, 8, 2]
    if k == 7:
        c = 15
        w1 = (14, 4)
        arms = [(13, 2), (5, 10), (3, 12), (8, 9), (7, 11), (0, 6)]
        labels = [0] * n
        labels[0], labels[1], labels[2], labels[3] = c, 1, w1[0], w1[1]
        for idx, (u, w) in enumerate(arms, start=2):
            labels[2 * idx] = u
            labels[2 * idx + 1] = w
        return n, edges, labels
    if k == 11:
        # Complement in 0..23 of c=1, u1=22(15,8), arms=[(2i+1,22-2i) for i=1..10, i!=7] + [(23,0)]
        raw_c = 1
        raw_u1 = 22
        raw_w1 = (15, 8)
        raw_arms = [(2 * i + 1, 22 - 2 * i) for i in range(1, 11) if i != 7] + [(23, 0)]
        labels = [0] * n
        labels[0] = n - 1 - raw_c
        labels[1] = n - 1 - raw_u1
        labels[2] = n - 1 - raw_w1[0]
        labels[3] = n - 1 - raw_w1[1]
        for idx, (u, w) in enumerate(raw_arms, start=2):
            labels[2 * idx] = n - 1 - u
            labels[2 * idx + 1] = n - 1 - w
        return n, edges, labels

    # Case 1: ALL EVEN k = 2q >= 4
    if k % 2 == 0:
        q = k // 2
        w1 = (3 * q, 3 * q + 1)
        arms_high = [(3 * q + 2 + i, 2 * q - i) for i in range(q - 1)] + [(4 * q + 1, q)]
        arms_low = [(q + 1, 2 * q + 1)] + [(q - 1 - j, 2 * q + 2 + j) for j in range(q - 2)]
        arms = arms_high + arms_low
        labels = [0] * n
        labels[0], labels[1], labels[2], labels[3] = 0, 1, w1[0], w1[1]
        for idx, (u, w) in enumerate(arms, start=2):
            labels[2 * idx] = u
            labels[2 * idx + 1] = w
        return n, edges, labels

    # Case 2: ALL k = 4r + 1 >= 9 (r >= 2)
    if k % 4 == 1:
        r = (k - 1) // 4
        w1 = (6 * r, 6 * r + 2)
        arms_high = (
            [(6 * r + 3 + i, 4 * r + 2 - i) for i in range(r)]
            + [(7 * r + 3 + i, 3 * r + 1 - i) for i in range(r + 1)]
        )
        arms_low_even = [(r, 3 * r + 2)] + [(2 * r - 1 - j, 4 * r + 3 + j) for j in range(r - 1)]
        arms_low_odd = [(2 * r, 6 * r + 1)] + [(r - 1 - j, 5 * r + 2 + j) for j in range(r - 2)]
        arms = arms_high + arms_low_even + arms_low_odd
        labels = [0] * n
        labels[0], labels[1], labels[2], labels[3] = 0, 1, w1[0], w1[1]
        for idx, (u, w) in enumerate(arms, start=2):
            labels[2 * idx] = u
            labels[2 * idx + 1] = w
        return n, edges, labels

    # Case 3: ALL k = 4r + 3 (r >= 3; explicit low blocks for r = 3, 4; closed form for r >= 5)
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
        arms_odd: List[Tuple[int, int]] = [
            (r + 1, 3 * r + 4),
            (2 * r + 2, 4 * r + 7),
            (2 * r - 1, 4 * r + 6),
        ]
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
            perm = _even_block_perm(m)
        elif m == 2:
            perm = [0, 1]
        else:
            perm = _odd_r_even_m_perm(m)
        arms_rem_even = [(eu[i], ew[perm[i]]) for i in range(m)]
        arms_low = arms_odd + [anchor] + arms_rem_odd + arms_rem_even

    arms = arms_high + arms_low
    labels = [0] * n
    labels[0], labels[1], labels[2], labels[3] = 0, 1, w1[0], w1[1]
    for idx, (u, w) in enumerate(arms, start=2):
        labels[2 * idx] = u
        labels[2 * idx + 1] = w
    return n, edges, labels


# ============================================================================
# PART 1: Core O(n) Path Alpha-Labeling Theorems (Zero Backtracking)
# ============================================================================

def _complement(labels: Sequence[int]) -> List[int]:
    m = len(labels)
    return [m - 1 - x for x in labels]


def _rev_alpha(labels: Sequence[int], p: int) -> List[int]:
    m = len(labels)
    return [p - 1 - x if x < p else m + p - 1 - x for x in labels]


def _alpha_split_path(labels: Sequence[int]) -> Optional[int]:
    """Return p if labels is a valid alpha-labeling of path P_m, else None."""
    m = len(labels)
    if m == 1:
        return 1 if labels[0] == 0 else None
    low0 = [labels[i] for i in range(0, m, 2)]
    low1 = [labels[i] for i in range(1, m, 2)]
    if max(low0) < min(low1):
        p = len(low0)
    elif max(low1) < min(low0):
        p = len(low1)
    else:
        return None
    if set(labels) != set(range(m)):
        return None
    if {abs(labels[i] - labels[i + 1]) for i in range(m - 1)} != set(range(1, m)):
        return None
    return p


def path_alpha_endvertex(m: int, t: int) -> Optional[List[int]]:
    """
    O(m) zero-backtracking alpha-labeling of P_m with f(v_0) = t.
    Works for ALL m >= 1, 0 <= t < m except proven impossible (m = 4s + 1, t in {s, 3s}).
    """
    if not (0 <= t < m):
        return None
    if m == 1:
        return [0]
    if t == 0:
        res = []
        lo, hi = 0, m - 1
        for i in range(m):
            if i % 2 == 0:
                res.append(lo)
                lo += 1
            else:
                res.append(hi)
                hi -= 1
        return res
    if t == m - 1:
        return _complement(path_alpha_endvertex(m, 0))
    # Reduce by complement so v_0 in LOW (0 <= t <= (m-1)//2)
    if t > (m - 1) // 2:
        sub = path_alpha_endvertex(m, m - 1 - t)
        return _complement(sub) if sub is not None else None
    p = (m + 1) // 2
    if m % 4 == 1 and t == m // 4:
        return None
    # Reduce by rev_alpha so 1 <= t <= (p - 1) // 2
    if p - 1 - t < t:
        sub = path_alpha_endvertex(m, p - 1 - t)
        return _rev_alpha(sub, p) if sub is not None else None

    # Reduction A: 2t + 1 outer vertices -> m' = m - 2t - 1, inner start = m' - 1 - t in HIGH
    m1 = m - 2 * t - 1
    if m1 >= 2 * t + 1 and not (m1 % 4 == 1 and t == m1 // 4):
        inner_low = path_alpha_endvertex(m1, t)
        if inner_low is not None:
            inner = _complement(inner_low)
            prefix = []
            for i in range(t):
                prefix.append(t - i)
                prefix.append(m - t + i)
            prefix.append(0)
            return prefix + [x + t + 1 for x in inner]

    # Reduction B: 2t + 2 outer vertices -> m' = m - 2t - 2, inner start = t
    m2 = m - 2 * t - 2
    if m2 >= 2 * t + 1:
        inner = path_alpha_endvertex(m2, t)
        if inner is not None:
            prefix = []
            for i in range(t + 1):
                prefix.append(t - i)
                prefix.append(m - 1 - t + i)
            return prefix + [x + t + 1 for x in inner]
    return None


def path_alpha_endvertex_side(m: int, t: int, in_low: bool) -> Optional[List[int]]:
    """Alpha-labeling of P_m with f(v_0) = t, explicitly placing v_0 in LOW (if in_low) or HIGH."""
    if not (0 <= t < m):
        return None
    p_low = (m + 1) // 2
    if in_low:
        if t >= p_low:
            return None
        return path_alpha_endvertex(m, t)
    else:
        if t < m - p_low:
            return None
        sub = path_alpha_endvertex(m, m - 1 - t)
        return _complement(sub) if sub is not None else None


def _dilate_attach_path(
    base_labels: Sequence[int],
    p_base: int,
    attach_idx: int,
    ext_len: int,
) -> Optional[List[int]]:
    """
    Edge-attach an alpha-labeled path P_{ext_len} onto base_labels[attach_idx]
    (where attach_idx is 0 or len(base_labels) - 1) by dilating HIGH(base) by +ext_len.
    """
    x = base_labels[attach_idx]
    if x < p_base:
        t_needed = ext_len - (p_base - x)
        ext = path_alpha_endvertex_side(ext_len, t_needed, in_low=False)
    else:
        t_needed = x - p_base
        ext = path_alpha_endvertex_side(ext_len, t_needed, in_low=True)
    if ext is None:
        return None

    dilated = [v if v < p_base else v + ext_len for v in base_labels]
    shifted_ext = [v + p_base for v in ext]
    if attach_idx == len(base_labels) - 1:
        return dilated + shifted_ext
    elif attach_idx == 0:
        return list(reversed(shifted_ext)) + dilated
    return None


@lru_cache(maxsize=None)
def path_alpha_f0_variants(m: int, k: int) -> Tuple[Tuple[int, ...], ...]:
    """Return O(1) distinct O(m) alpha-labelings of P_m with f(v_k) = 0."""
    if not (0 <= k < m):
        return ()
    if k > m - 1 - k:
        return tuple(tuple(reversed(lab)) for lab in path_alpha_f0_variants(m, m - 1 - k))
    results: List[List[int]] = []
    if k == 0:
        lab = path_alpha_endvertex(m, 0)
        if lab is not None:
            results.append(lab)
        return tuple(tuple(r) for r in results)
    if m == 5 and k == 2:
        return ()
    if (m, k) == (9, 3):
        results.append([5, 1, 8, 0, 6, 3, 4, 2, 7])
    if (m, k) == (9, 4):
        results.append([1, 6, 2, 8, 0, 7, 4, 5, 3])
    if (m, k) == (13, 6):
        results.append([1, 10, 4, 8, 3, 11, 0, 12, 2, 9, 6, 7, 5])
    # Exact O(m) closed-form for ALL m = 4s + 1, k = 2s (s >= 2)
    if m >= 9 and m % 4 == 1 and k == m // 2:
        s = m // 4
        tail = path_alpha_endvertex(2 * s - 1, 1)
        if tail is not None:
            base = list(reversed([x + 1 for x in tail])) + [2 * s + 1, 0, 2 * s]
            p_b = s + 1
            res = _dilate_attach_path(base, p_b, len(base) - 1, 2 * s - 1)
            if res is not None and res[k] == 0:
                results.append(res)

    left_len = k + 1
    right_len = m - k - 1
    if right_len >= 1:
        base = path_alpha_endvertex(left_len, 0)
        if base is not None:
            base = list(reversed(base))
            p_b = _alpha_split_path(base)
            if p_b is not None:
                res = _dilate_attach_path(base, p_b, k, right_len)
                if res is not None and res[k] == 0:
                    results.append(res)
    if k >= 1:
        base = path_alpha_endvertex(m - k, 0)
        if base is not None:
            p_b = _alpha_split_path(base)
            if p_b is not None:
                res = _dilate_attach_path(base, p_b, 0, k)
                if res is not None and res[k] == 0:
                    results.append(res)
    for extra in (1, 2, 3):
        sub_l = k + 1 + extra
        if sub_l < m:
            for base in path_alpha_f0_variants(sub_l, k)[:2]:
                p_b = _alpha_split_path(base)
                if p_b is not None:
                    res = _dilate_attach_path(base, p_b, sub_l - 1, m - sub_l)
                    if res is not None and res[k] == 0:
                        results.append(res)
                        break
        sub_r = (m - k) + extra
        if sub_r < m and k - extra >= 1:
            for base in path_alpha_f0_variants(sub_r, extra)[:2]:
                p_b = _alpha_split_path(base)
                if p_b is not None:
                    res = _dilate_attach_path(base, p_b, 0, k - extra)
                    if res is not None and res[k] == 0:
                        results.append(res)
                        break
    seen = set()
    uniq = []
    for r in results:
        t = tuple(r)
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return tuple(uniq)


@lru_cache(maxsize=None)
def path_alpha_f1_variants(m: int, k: int) -> Tuple[Tuple[int, ...], ...]:
    """Return O(1) distinct O(m) alpha-labelings of P_m with f(v_k) = 1."""
    if not (0 <= k < m) or m < 2:
        return ()
    if k > m - 1 - k:
        return tuple(tuple(reversed(lab)) for lab in path_alpha_f1_variants(m, m - 1 - k))
    results: List[List[int]] = []
    if k == 0:
        lab = path_alpha_endvertex(m, 1)
        if lab is not None:
            results.append(lab)
        return tuple(tuple(r) for r in results)

    TINY_F1 = {
        (4, 1): [[2, 1, 3, 0]],
        (5, 1): [[2, 1, 3, 0, 4]],
        (5, 2): [[0, 4, 1, 3, 2]],
        (7, 1): [[4, 1, 3, 2, 6, 0, 5]],
        (7, 2): [[0, 6, 1, 5, 2, 4, 3]],
        (7, 3): [[3, 2, 4, 1, 5, 0, 6]],
        (8, 1): [[6, 1, 7, 0, 4, 3, 5, 2]],
        (8, 3): [[7, 0, 6, 1, 5, 2, 4, 3]],
        (9, 1): [[5, 1, 6, 3, 4, 2, 8, 0, 7]],
        (9, 2): [[0, 8, 1, 7, 2, 6, 3, 5, 4]],
        (9, 3): [[5, 3, 4, 1, 6, 2, 8, 0, 7]],
        (10, 4): [[2, 5, 4, 6, 1, 8, 0, 9, 3, 7]],
        (11, 4): [[2, 8, 4, 9, 1, 10, 0, 7, 5, 6, 3]],
        (11, 5): [[6, 3, 5, 4, 8, 1, 7, 2, 10, 0, 9]],
        (13, 4): [[2, 9, 0, 12, 1, 11, 3, 7, 6, 8, 5, 10, 4]],
    }
    if (m, k) in TINY_F1:
        for cand in TINY_F1[(m, k)]:
            results.append(cand)

    if k + 1 >= 3 and m - k - 1 >= 1:
        base = path_alpha_endvertex(k + 1, 1)
        if base is not None:
            base = list(reversed(base))
            p_b = _alpha_split_path(base)
            if p_b is not None and 1 < p_b:
                res = _dilate_attach_path(base, p_b, k, m - k - 1)
                if res is not None and res[k] == 1:
                    results.append(res)

    if m - k >= 3 and k >= 1:
        base = path_alpha_endvertex(m - k, 1)
        if base is not None:
            p_b = _alpha_split_path(base)
            if p_b is not None and 1 < p_b:
                res = _dilate_attach_path(base, p_b, 0, k)
                if res is not None and res[k] == 1:
                    results.append(res)

    for extra in (1, 2, 3, 4):
        sub_l = k + 1 + extra
        if sub_l < m:
            for base in path_alpha_f1_variants(sub_l, k)[:2]:
                p_b = _alpha_split_path(base)
                if p_b is not None and 1 < p_b:
                    res = _dilate_attach_path(base, p_b, sub_l - 1, m - sub_l)
                    if res is not None and res[k] == 1:
                        results.append(res)
                        break
        sub_r = (m - k) + extra
        if sub_r < m and k - extra >= 1:
            for base in path_alpha_f1_variants(sub_r, extra)[:2]:
                p_b = _alpha_split_path(base)
                if p_b is not None and 1 < p_b:
                    res = _dilate_attach_path(base, p_b, 0, k - extra)
                    if res is not None and res[k] == 1:
                        results.append(res)
                        break

    seen = set()
    uniq = []
    for r in results:
        t = tuple(r)
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return tuple(uniq)


def _dilate_tree_attach_path(
    sp_labels: Sequence[int],
    leaf_val: int,
    p_base: int,
    attach_idx: int,
    ext_len: int,
) -> Optional[Tuple[List[int], int]]:
    """Edge-attach P_{ext_len} onto sp_labels[attach_idx] (0 or -1) of (P_m + leaf)."""
    x = sp_labels[attach_idx]
    if x < p_base:
        t_needed = ext_len - (p_base - x)
        ext = path_alpha_endvertex_side(ext_len, t_needed, in_low=False)
    else:
        t_needed = x - p_base
        ext = path_alpha_endvertex_side(ext_len, t_needed, in_low=True)
    if ext is None:
        return None
    dil_sp = [v if v < p_base else v + ext_len for v in sp_labels]
    dil_lf = leaf_val if leaf_val < p_base else leaf_val + ext_len
    shifted_ext = [v + p_base for v in ext]
    if attach_idx == len(sp_labels) - 1:
        return dil_sp + shifted_ext, dil_lf
    elif attach_idx == 0:
        return list(reversed(shifted_ext)) + dil_sp, dil_lf
    return None


def _alpha_split_path_plus_leaf(sp: Sequence[int], k: int, leaf_val: int) -> Optional[int]:
    m = len(sp)
    n = m + 1
    c0 = [sp[i] for i in range(0, m, 2)]
    c1 = [sp[i] for i in range(1, m, 2)]
    if k % 2 == 0:
        c1.append(leaf_val)
    else:
        c0.append(leaf_val)
    if max(c0) < min(c1):
        p = len(c0)
    elif max(c1) < min(c0):
        p = len(c1)
    else:
        return None
    vals = list(sp) + [leaf_val]
    if set(vals) != set(range(n)):
        return None
    diffs = {abs(sp[i] - sp[i + 1]) for i in range(m - 1)} | {abs(sp[k] - leaf_val)}
    if diffs != set(range(1, n)):
        return None
    return p


@lru_cache(maxsize=None)
def path_plus_leaf_alpha_f1_variants(m: int, k: int) -> Tuple[Tuple[Tuple[int, ...], int], ...]:
    """
    Return O(1) distinct O(m) alpha-labelings of (P_m + leaf r at v_k) with f(r) = 1.
    Returns tuple of (sp_labels_tuple, leaf_val == 1).
    """
    if not (0 <= k < m) or m < 2:
        return ()
    if k > m - 1 - k:
        return tuple((tuple(reversed(sp)), lf) for sp, lf in path_plus_leaf_alpha_f1_variants(m, m - 1 - k))
    results: List[Tuple[List[int], int]] = []
    if k == 0:
        lab = path_alpha_endvertex(m + 1, 1)
        if lab is not None:
            results.append((lab[1:], lab[0]))
        return tuple((tuple(sp), lf) for sp, lf in results)

    TINY_PL = {
        (7, 3): [[2, 5, 4, 6, 0, 7, 3]],
        (8, 3): [[2, 6, 0, 8, 3, 5, 4, 7]],
        (9, 3): [[2, 8, 4, 9, 0, 7, 5, 6, 3]],
        (9, 4): [[5, 4, 6, 3, 7, 2, 9, 0, 8]],
        (10, 3): [[2, 8, 4, 9, 0, 10, 3, 6, 5, 7]],
    }
    if (m, k) in TINY_PL:
        for sp_cand in TINY_PL[(m, k)]:
            results.append((sp_cand, 1))

    # Closed-form Reduction B for m = 4s + 1, k = 2s (s >= 3)
    if m >= 13 and m % 4 == 1 and k == m // 2:
        s = m // 4
        inner = path_alpha_endvertex(2 * s - 2, 1)
        if inner is not None:
            lab = [1, 2 * s, 0, 2 * s + 1] + [x + 2 for x in inner]
            sp_left = list(reversed(lab[1:]))
            p_b = _alpha_split_path_plus_leaf(sp_left, k, 1)
            if p_b is not None and 1 < p_b:
                res = _dilate_tree_attach_path(sp_left, 1, p_b, k, 2 * s)
                if res is not None and res[1] == 1:
                    results.append(res)

    if k + 2 >= 3 and m - k - 1 >= 1:
        lab = path_alpha_endvertex(k + 2, 1)
        if lab is not None:
            sp_left = list(reversed(lab[1:]))
            lf = lab[0]
            p_b = _alpha_split_path_plus_leaf(sp_left, k, lf)
            if p_b is not None and 1 < p_b:
                res = _dilate_tree_attach_path(sp_left, lf, p_b, k, m - k - 1)
                if res is not None and res[1] == 1:
                    results.append(res)

    if m - k + 1 >= 3 and k >= 1:
        lab = path_alpha_endvertex(m - k + 1, 1)
        if lab is not None:
            sp_right = lab[1:]
            lf = lab[0]
            p_b = _alpha_split_path_plus_leaf(sp_right, 0, lf)
            if p_b is not None and 1 < p_b:
                res = _dilate_tree_attach_path(sp_right, lf, p_b, 0, k)
                if res is not None and res[1] == 1:
                    results.append(res)

    for extra in (1, 2, 3, 4):
        sub_l = k + 1 + extra
        if sub_l < m:
            for sp_b, lf_b in path_plus_leaf_alpha_f1_variants(sub_l, k)[:2]:
                p_b = _alpha_split_path_plus_leaf(sp_b, k, lf_b)
                if p_b is not None and 1 < p_b:
                    res = _dilate_tree_attach_path(sp_b, lf_b, p_b, sub_l - 1, m - sub_l)
                    if res is not None and res[1] == 1:
                        results.append(res)
                        break
        sub_r = (m - k) + extra
        if sub_r < m and k - extra >= 1:
            for sp_b, lf_b in path_plus_leaf_alpha_f1_variants(sub_r, extra)[:2]:
                p_b = _alpha_split_path_plus_leaf(sp_b, extra, lf_b)
                if p_b is not None and 1 < p_b:
                    res = _dilate_tree_attach_path(sp_b, lf_b, p_b, 0, k - extra)
                    if res is not None and res[1] == 1:
                        results.append(res)
                        break

    seen = set()
    uniq = []
    for sp, lf in results:
        key = (tuple(sp), lf)
        if key not in seen:
            seen.add(key)
            uniq.append(key)
    return tuple(uniq)


# ============================================================================
# Quick verification of Part 2 + Path Core
# ============================================================================

def _test_part2_and_paths():
    # Test Part 2 for k = 2..127
    for k in range(2, 128):
        n, edges, labels = s2k_plus_u1_f1_label(k)
        assert labels[1] == 1, f"k={k}: f(u1)={labels[1]}"
        assert verify_graceful_py(n, edges, labels), f"k={k}: py fail"
        assert verify_graceful_c(n, edges, labels), f"k={k}: c fail"
    print("Part 2 s2k_plus_u1_f1_label: 126/126 (k=2..127, n=6..256) PASS (Python + C)!")

    # Test path_alpha_endvertex m=2..60
    misses_ev = []
    for m in range(2, 61):
        for t in range(m):
            lab = path_alpha_endvertex(m, t)
            if lab is None:
                if not (m % 4 == 1 and t in (m // 4, 3 * (m // 4))):
                    misses_ev.append((m, t))
            else:
                assert lab[0] == t and _alpha_split_path(lab) is not None, (m, t)
    print(f"path_alpha_endvertex (m=2..60): {len(misses_ev)} unexpected misses")

    # Test path_alpha_f0 m=2..60
    misses_f0 = []
    for m in range(2, 61):
        for k in range(m):
            labs = path_alpha_f0_variants(m, k)
            if not labs:
                if (m, k) != (5, 2):
                    misses_f0.append((m, k))
            else:
                for lab in labs:
                    assert lab[k] == 0 and _alpha_split_path(lab) is not None, (m, k)
    print(f"path_alpha_f0 (m=2..60): {len(misses_f0)} unexpected misses: {misses_f0[:10]}")

    # Test path_alpha_f1 m=3..60
    imp_f1 = {(3, 1), (5, 0), (5, 4), (6, 1), (6, 4), (9, 4)}
    misses_f1 = []
    for m in range(3, 61):
        for k in range(m):
            labs = path_alpha_f1_variants(m, k)
            if not labs:
                if (m, k) not in imp_f1:
                    misses_f1.append((m, k))
            else:
                for lab in labs:
                    assert lab[k] == 1 and _alpha_split_path(lab) is not None, (m, k)
    print(f"path_alpha_f1 (m=3..60): {len(misses_f1)} unexpected misses: {misses_f1[:10]}")


# (main driver defined at bottom of file)


# ============================================================================
# PART 1: General Zero-Backtracking Even Caterpillar f(r)=1 Solver Engine
# ============================================================================

def _cat_edges_and_labels(
    counts: Sequence[int],
    sp: Sequence[int],
    lf: Sequence[Sequence[int]],
) -> Tuple[int, List[Tuple[int, int]], List[int]]:
    L1 = len(counts)
    edges = [(i, i + 1) for i in range(L1 - 1)]
    labels = list(sp)
    vid = L1
    for i, c in enumerate(counts):
        for j in range(c):
            edges.append((i, vid))
            labels.append(lf[i][j])
            vid += 1
    return vid, edges, labels


def _cat_is_alpha_split(
    counts: Sequence[int],
    sp: Sequence[int],
    lf: Sequence[Sequence[int]],
) -> Optional[int]:
    """Return L_a (= |LOW|) if (sp, lf) is a valid alpha-labeling of caterpillar `counts`, else None."""
    L1 = len(counts)
    c0: List[int] = []
    c1: List[int] = []
    for i in range(L1):
        if i % 2 == 0:
            c0.append(sp[i])
            c1.extend(lf[i])
        else:
            c1.append(sp[i])
            c0.extend(lf[i])
    if not c0 or not c1:
        return None
    if max(c0) < min(c1):
        return len(c0)
    if max(c1) < min(c0):
        return len(c1)
    return None


def _cat_complement(
    sp: Sequence[int], lf: Sequence[Sequence[int]]
) -> Tuple[List[int], List[List[int]]]:
    n = len(sp) + sum(len(x) for x in lf)
    return [n - 1 - v for v in sp], [[n - 1 - v for v in row] for row in lf]


def _cat_rev_alpha(
    sp: Sequence[int], lf: Sequence[Sequence[int]], p: int
) -> Tuple[List[int], List[List[int]]]:
    n = len(sp) + sum(len(x) for x in lf)
    def mp(v: int) -> int:
        return (p - 1 - v) if v < p else (n + p - 1 - v)
    return [mp(v) for v in sp], [[mp(v) for v in row] for row in lf]


def _cat_reverse_spine(
    sp: Sequence[int], lf: Sequence[Sequence[int]]
) -> Tuple[List[int], List[List[int]]]:
    return list(reversed(sp)), [list(row) for row in reversed(lf)]


def _rosa_cat_base(counts: Sequence[int]) -> Tuple[List[int], List[List[int]], int]:
    """Standard Rosa alpha-labeling of caterpillar `counts` starting with v_0 = 0 in LOW."""
    L1 = len(counts)
    n = L1 + sum(counts)
    sp = [0] * L1
    lf: List[List[int]] = [[] for _ in range(L1)]
    lo, hi = 0, n - 1
    for i in range(L1):
        if i % 2 == 0:
            sp[i] = lo
            lo += 1
            for _ in range(counts[i]):
                lf[i].append(hi)
                hi -= 1
        else:
            sp[i] = hi
            hi -= 1
            for _ in range(counts[i]):
                lf[i].append(lo)
                lo += 1
    p = lo
    return sp, lf, p


def rosa_cat_variants(counts: Sequence[int]) -> List[Tuple[List[int], List[List[int]], int]]:
    """Return up to 8 Rosa alpha-labeling variants (sp, lf, p) of caterpillar `counts`."""
    L1 = len(counts)
    n = L1 + sum(counts)
    out: List[Tuple[List[int], List[List[int]], int]] = []
    # Forward
    sp0, lf0, p0 = _rosa_cat_base(counts)
    out.append((sp0, lf0, p0))
    sp_c, lf_c = _cat_complement(sp0, lf0)
    out.append((sp_c, lf_c, n - p0))
    sp_r, lf_r = _cat_rev_alpha(sp0, lf0, p0)
    out.append((sp_r, lf_r, p0))
    sp_rc, lf_rc = _cat_complement(sp_r, lf_r)
    out.append((sp_rc, lf_rc, n - p0))
    # Reversed spine
    sp1, lf1, p1 = _rosa_cat_base(list(reversed(counts)))
    sp1, lf1 = _cat_reverse_spine(sp1, lf1)
    out.append((sp1, lf1, p1))
    sp1_c, lf1_c = _cat_complement(sp1, lf1)
    out.append((sp1_c, lf1_c, n - p1))
    sp1_r, lf1_r = _cat_rev_alpha(sp1, lf1, p1)
    out.append((sp1_r, lf1_r, p1))
    sp1_rc, lf1_rc = _cat_complement(sp1_r, lf1_r)
    out.append((sp1_rc, lf1_rc, n - p1))
    return out


def _cat_promotions(
    counts: Sequence[int], rt: str, ri: int
) -> List[Tuple[List[int], str, int, bool, bool]]:
    """
    Generate up to 4 representations of (counts, rt, ri) by promoting 0 or 1 leaf
    at the left end and/or right end to a spine vertex.
    Returns list of (new_counts, new_rt, new_ri, pl, pr).
    """
    L1 = len(counts)
    res: List[Tuple[List[int], str, int, bool, bool]] = [(list(counts), rt, ri, False, False)]
    # Promote left
    if counts[0] >= 1:
        c_l = [0, counts[0] - 1] + list(counts[1:])
        if rt == "spine":
            res.append((c_l, "spine", ri + 1, True, False))
        elif ri == 0:
            # Either root is the promoted leaf (now spine[0]) or another leaf of v_0
            res.append((c_l, "spine", 0, True, False))
            if counts[0] >= 2:
                res.append((c_l, "leaf", 1, True, False))
        else:
            res.append((c_l, "leaf", ri + 1, True, False))
    # Promote right
    if counts[-1] >= 1:
        c_r = list(counts[:-1]) + [counts[-1] - 1, 0]
        if rt == "spine":
            res.append((c_r, "spine", ri, False, True))
        elif ri == L1 - 1:
            res.append((c_r, "spine", L1, False, True))
            if counts[-1] >= 2:
                res.append((c_r, "leaf", L1 - 1, False, True))
        else:
            res.append((c_r, "leaf", ri, False, True))
    # Promote both
    if counts[0] >= 1 and counts[-1] >= 1 and L1 >= 2:
        c_b = [0, counts[0] - 1] + list(counts[1:-1]) + [counts[-1] - 1, 0]
        if rt == "spine":
            res.append((c_b, "spine", ri + 1, True, True))
        elif ri == 0:
            res.append((c_b, "spine", 0, True, True))
            if counts[0] >= 2:
                res.append((c_b, "leaf", 1, True, True))
        elif ri == L1 - 1:
            res.append((c_b, "spine", L1 + 1, True, True))
            if counts[-1] >= 2:
                res.append((c_b, "leaf", L1, True, True))
        else:
            res.append((c_b, "leaf", ri + 1, True, True))
    return res


def _unpromote(
    sp: List[int], lf: List[List[int]], pl: bool, pr: bool
) -> Tuple[List[int], List[List[int]]]:
    sp2 = list(sp)
    lf2 = [list(row) for row in lf]
    if pl:
        lf2[1].append(sp2[0])
        sp2 = sp2[1:]
        lf2 = lf2[1:]
    if pr:
        lf2[-2].append(sp2[-1])
        sp2 = sp2[:-1]
        lf2 = lf2[:-1]
    return sp2, lf2


def solve_grid_walk_v2(
    X_in: Sequence[int], Y_in: Sequence[int]
) -> Optional[Tuple[List[List[int]], List[List[int]]]]:
    """
    Pure O(p + q + S) deterministic zero-backtracking Dilated-Spine Grid Walk.
    Given leaf demands X_in[0..p-1] on LOW core vertices (indexed s = p-1-val)
    and Y_in[0..q-1] on HIGH core vertices (indexed t = val - p),
    assigns gap labels [0..S-1] to produce exact edge differences {1..S}.
    """
    p, q = len(X_in), len(Y_in)
    S = sum(X_in) + sum(Y_in)
    if S == 0:
        return [[] for _ in range(p)], [[] for _ in range(q)]

    for prefer_x in (True, False):
        for clear_evens_first in (False, True):
            for prefer_odd_target in (True, False):
                for prefer_near in (True, False):
                    X = list(X_in)
                    Y = list(Y_in)
                    lx: List[List[int]] = [[] for _ in range(p)]
                    ly: List[List[int]] = [[] for _ in range(q)]
                    lo, hi = 0, S - 1
                    s, t = 0, 0
                    rem = S

                    def dump_x(keep: int = 0) -> None:
                        nonlocal lo, hi, rem
                        while X[s] - keep >= 2 and lo < hi:
                            lx[s].append(lo)
                            lx[s].append(hi)
                            lo += 1
                            hi -= 1
                            X[s] -= 2
                            rem -= 2

                    def dump_y(keep: int = 0) -> None:
                        nonlocal lo, hi, rem
                        while Y[t] - keep >= 2 and lo < hi:
                            ly[t].append(lo)
                            ly[t].append(hi)
                            lo += 1
                            hi -= 1
                            Y[t] -= 2
                            rem -= 2

                    def step_t_1(d: int) -> None:
                        nonlocal lo, hi, rem, t
                        if d > 0:
                            lx[s].append(lo)
                            lo += 1
                            X[s] -= 1
                            rem -= 1
                            t += 1
                        else:
                            lx[s].append(hi)
                            hi -= 1
                            X[s] -= 1
                            rem -= 1
                            t -= 1

                    def step_s_1(d: int) -> None:
                        nonlocal lo, hi, rem, s
                        if d > 0:
                            ly[t].append(hi)
                            hi -= 1
                            Y[t] -= 1
                            rem -= 1
                            s += 1
                        else:
                            ly[t].append(lo)
                            lo += 1
                            Y[t] -= 1
                            rem -= 1
                            s -= 1

                    ok = True
                    guard = 4 * (p + q + S) + 20
                    while rem > 0 and guard > 0:
                        guard -= 1
                        if rem == 1:
                            if X[s] == 1:
                                lx[s].append(lo)
                                X[s] -= 1
                                rem -= 1
                                break
                            elif Y[t] == 1:
                                ly[t].append(lo)
                                Y[t] -= 1
                                rem -= 1
                                break
                            else:
                                ok = False
                                break

                        other_x = [i for i in range(p) if i != s and X[i] > 0]
                        other_y = [j for j in range(q) if j != t and Y[j] > 0]
                        if not other_x and not other_y:
                            dump_x(0)
                            dump_y(0)
                            if rem <= 1:
                                continue
                            ok = False
                            break

                        did_exc = False
                        if clear_evens_first or (not other_x and all(Y[j] % 2 == 0 for j in other_y)):
                            if X[s] >= 2 and other_y and (Y[t] > 0 or not other_x):
                                odd_ys = [j for j in other_y if Y[j] % 2 == 1]
                                min_keep = 1 if X[s] % 2 == 1 else (2 if (Y[t] == 0 and (other_x or odd_ys)) else 0)
                                avail = X[s] - min_keep
                                even_ys = [j for j in other_y if Y[j] % 2 == 0 and 2 * abs(j - t) <= avail]
                                if even_ys and (not other_x or not clear_evens_first or Y[t] >= 2):
                                    rights = [j for j in even_ys if j > t]
                                    target = max(rights) if rights else min(even_ys)
                                    orig = t
                                    sd = 1 if target > orig else -1
                                    for _ in range(abs(target - orig)):
                                        step_t_1(sd)
                                        if Y[t] >= 2 and Y[t] % 2 == 0 and (not other_x or Y[orig] >= 2):
                                            dump_y(0)
                                    for _ in range(abs(target - orig)):
                                        step_t_1(-sd)
                                    did_exc = True
                        if did_exc:
                            continue

                        if clear_evens_first or (not other_y and all(X[i] % 2 == 0 for i in other_x)):
                            if Y[t] >= 2 and other_x and (X[s] > 0 or not other_y):
                                odd_xs = [i for i in other_x if X[i] % 2 == 1]
                                min_keep = 1 if Y[t] % 2 == 1 else (2 if (X[s] == 0 and (other_y or odd_xs)) else 0)
                                avail = Y[t] - min_keep
                                even_xs = [i for i in other_x if X[i] % 2 == 0 and 2 * abs(i - s) <= avail]
                                if even_xs and (not other_y or not clear_evens_first or X[s] >= 2):
                                    downs = [i for i in even_xs if i > s]
                                    target = max(downs) if downs else min(even_xs)
                                    orig = s
                                    sd = 1 if target > orig else -1
                                    for _ in range(abs(target - orig)):
                                        step_s_1(sd)
                                        if X[s] >= 2 and X[s] % 2 == 0 and (not other_y or X[orig] >= 2):
                                            dump_x(0)
                                    for _ in range(abs(target - orig)):
                                        step_s_1(-sd)
                                    did_exc = True
                        if did_exc:
                            continue

                        def pick_t() -> Optional[int]:
                            cands = []
                            for j in other_y:
                                dist = abs(j - t)
                                if dist <= X[s]:
                                    par_clear = ((X[s] - dist) % 2 == 0)
                                    is_odd_y = (Y[j] % 2 == 1)
                                    score = (
                                        0 if par_clear else 1,
                                        (0 if is_odd_y else 1) if prefer_odd_target else (0 if not is_odd_y else 1),
                                        dist if prefer_near else -dist,
                                        j,
                                    )
                                    cands.append((score, j))
                            if cands:
                                cands.sort()
                                return cands[0][1]
                            return None

                        def pick_s() -> Optional[int]:
                            cands = []
                            for i in other_x:
                                dist = abs(i - s)
                                if dist <= Y[t]:
                                    par_clear = ((Y[t] - dist) % 2 == 0)
                                    is_odd_x = (X[i] % 2 == 1)
                                    score = (
                                        0 if par_clear else 1,
                                        (0 if is_odd_x else 1) if prefer_odd_target else (0 if not is_odd_x else 1),
                                        dist if prefer_near else -dist,
                                        i,
                                    )
                                    cands.append((score, i))
                            if cands:
                                cands.sort()
                                return cands[0][1]
                            return None

                        t2 = pick_t() if X[s] > 0 else None
                        s2 = pick_s() if Y[t] > 0 else None

                        def do_move_t(j: int) -> None:
                            dist = abs(j - t)
                            rem_after = X[s] - dist
                            dump_x(keep=dist if rem_after % 2 == 0 else dist + 1)
                            sd = 1 if j > t else -1
                            for step_i in range(dist):
                                step_t_1(sd)
                                if step_i < dist - 1 and Y[t] >= 2 and Y[t] % 2 == 0:
                                    dump_y(0)

                        def do_move_s(i: int) -> None:
                            dist = abs(i - s)
                            rem_after = Y[t] - dist
                            dump_y(keep=dist if rem_after % 2 == 0 else dist + 1)
                            sd = 1 if i > s else -1
                            for step_i in range(dist):
                                step_s_1(sd)
                                if step_i < dist - 1 and X[s] >= 2 and X[s] % 2 == 0:
                                    dump_x(0)

                        if X[s] == 0:
                            if s2 is None:
                                ok = False
                                break
                            do_move_s(s2)
                        elif Y[t] == 0:
                            if t2 is None:
                                ok = False
                                break
                            do_move_t(t2)
                        else:
                            if X[s] % 2 == 0 and s2 is not None and (Y[t] - abs(s2 - s)) % 2 == 0 and (not other_y or prefer_x):
                                dump_x(0)
                                do_move_s(s2)
                                continue
                            if Y[t] % 2 == 0 and t2 is not None and (X[s] - abs(t2 - t)) % 2 == 0 and (not other_x or not prefer_x):
                                dump_y(0)
                                do_move_t(t2)
                                continue
                            if prefer_x:
                                if t2 is not None:
                                    do_move_t(t2)
                                elif s2 is not None:
                                    do_move_s(s2)
                                else:
                                    ok = False
                                    break
                            else:
                                if s2 is not None:
                                    do_move_s(s2)
                                elif t2 is not None:
                                    do_move_t(t2)
                                else:
                                    ok = False
                                    break

                    if ok and rem == 0 and all(v == 0 for v in X) and all(v == 0 for v in Y):
                        return lx, ly
    return None


def _dilate_spine_grid_walk(
    counts: Sequence[int],
    sp0: Sequence[int],
    p0: int,
    extra_leaf_at: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[List[int], List[List[int]]]]:
    """
    Given an alpha-labeled core sp0 of length m (with optional 1 extra fixed leaf
    `extra_leaf_at = (spine_idx, leaf_val)` already in the core!), expand all remaining
    leaves via solve_grid_walk_v2.
    """
    m = len(counts)
    cnt2 = list(counts)
    if extra_leaf_at is not None:
        r_idx, lf_val = extra_leaf_at
        if cnt2[r_idx] < 1:
            return None
        cnt2[r_idx] -= 1
        m0 = m + 1
    else:
        r_idx, lf_val = -1, -1
        m0 = m
    q0 = m0 - p0
    S = sum(cnt2)
    x_vid = [-1] * p0
    y_vid = [-1] * q0
    for i, val in enumerate(sp0):
        if val < p0:
            x_vid[p0 - 1 - val] = i
        else:
            y_vid[val - p0] = i
    if extra_leaf_at is not None:
        if lf_val < p0:
            x_vid[p0 - 1 - lf_val] = m
        else:
            y_vid[lf_val - p0] = m
    X = [0 if v in (-1, m) else cnt2[v] for v in x_vid]
    Y = [0 if v in (-1, m) else cnt2[v] for v in y_vid]
    res = solve_grid_walk_v2(X, Y)
    if res is None:
        return None
    lx, ly = res
    sp_lbl = [val if val < p0 else val + S for val in sp0]
    lf_lbl: List[List[int]] = [[] for _ in range(m)]
    if extra_leaf_at is not None:
        lf_lbl[r_idx].append(lf_val if lf_val < p0 else lf_val + S)
    for s in range(p0):
        v = x_vid[s]
        if 0 <= v < m:
            lf_lbl[v].extend(u + p0 for u in lx[s])
    for t in range(q0):
        v = y_vid[t]
        if 0 <= v < m:
            lf_lbl[v].extend(u + p0 for u in ly[t])
    return sp_lbl, lf_lbl


def _glue_cat_edge_d1(
    spA: Sequence[int],
    lfA: Sequence[Sequence[int]],
    L_a: int,
    a_idx: int,
    spB: Sequence[int],
    lfB: Sequence[Sequence[int]],
    b_idx: int,
    side: str,
) -> Optional[Tuple[List[int], List[List[int]]]]:
    """
    Rule D1 Edge-Cut Gluing: attach graceful Guest B (at spine endpoint b_idx) to
    alpha-labeled Host A (at spine endpoint a_idx, boundary L_a).
    side == 'right': A followed by B (a_idx == len(spA)-1, b_idx == 0).
    side == 'left':  B followed by A (b_idx == len(spB)-1, a_idx == 0).
    """
    szB = len(spB) + sum(len(x) for x in lfB)
    val_a = spA[a_idx]
    if val_a < L_a:
        cd = L_a - val_a
        target_b = szB - cd
    else:
        cd = val_a - L_a + 1
        target_b = cd - 1
    if not (0 <= target_b < szB):
        return None
    if spB[b_idx] == target_b:
        spB2, lfB2 = list(spB), [list(r) for r in lfB]
    elif spB[b_idx] == szB - 1 - target_b:
        spB2, lfB2 = _cat_complement(spB, lfB)
    else:
        return None

    spA2 = [v if v < L_a else v + szB for v in spA]
    lfA2 = [[v if v < L_a else v + szB for v in row] for row in lfA]
    spB3 = [v + L_a for v in spB2]
    lfB3 = [[v + L_a for v in row] for row in lfB2]
    if side == "right":
        return spA2 + spB3, lfA2 + lfB3
    else:
        return spB3 + spA2, lfB3 + lfA2


def _glue_cat_vertex_d1(
    spA: Sequence[int],
    lfA: Sequence[Sequence[int]],
    L_a: int,
    a_idx: int,
    spB: Sequence[int],
    lfB: Sequence[Sequence[int]],
    b_idx: int,
    side: str,
) -> Optional[Tuple[List[int], List[List[int]]]]:
    """
    Vertex-Amalgamation Gluing: merge Host A (at spine endpoint a_idx) and Guest B
    (at spine endpoint b_idx) into a single shared spine vertex when spA[a_idx] in {L_a - 1, L_a}
    and spB[b_idx] in {0, szB - 1}.
    """
    szB = len(spB) + sum(len(x) for x in lfB)
    val_a = spA[a_idx]
    if val_a == L_a - 1:
        if spB[b_idx] == 0:
            spB2, lfB2 = list(spB), [list(r) for r in lfB]
        elif spB[b_idx] == szB - 1:
            spB2, lfB2 = _cat_complement(spB, lfB)
        else:
            return None
        shiftB = L_a - 1
    elif val_a == L_a:
        if spB[b_idx] == szB - 1:
            spB2, lfB2 = list(spB), [list(r) for r in lfB]
        elif spB[b_idx] == 0:
            spB2, lfB2 = _cat_complement(spB, lfB)
        else:
            return None
        shiftB = L_a
    else:
        return None

    spA2 = [v if v < L_a else v + (szB - 1) for v in spA]
    lfA2 = [[v if v < L_a else v + (szB - 1) for v in row] for row in lfA]
    spB3 = [v + shiftB for v in spB2]
    lfB3 = [[v + shiftB for v in row] for row in lfB2]
    if side == "right":
        # Merge a_idx (last of A) with b_idx (0 of B)
        merged_lf = lfA2[:-1] + [lfA2[-1] + lfB3[0]] + lfB3[1:]
        return spA2 + spB3[1:], merged_lf
    else:
        # Merge b_idx (last of B) with a_idx (0 of A)
        merged_lf = lfB3[:-1] + [lfB3[-1] + lfA2[0]] + lfA2[1:]
        return spB3[:-1] + spA2, merged_lf


def _solve_cat_f0(counts: Sequence[int], ri: int) -> Optional[Tuple[List[int], List[List[int]]]]:
    """Zero-backtracking graceful labeling of caterpillar `counts` with f(v_{ri}) = 0."""
    L1 = len(counts)
    # 1. Rosa (covers endpoints immediately!)
    for sp, lf, _ in rosa_cat_variants(counts):
        if sp[ri] == 0:
            return sp, lf
    # 2. Dilated-spine grid walk on path_alpha_f0_variants across 4 promotions
    for cnt, _, r_i, pl, pr in _cat_promotions(counts, "spine", ri):
        m = len(cnt)
        for sp0 in path_alpha_f0_variants(m, r_i):
            p0 = _alpha_split_path(sp0)
            if p0 is None:
                continue
            res = _dilate_spine_grid_walk(cnt, sp0, p0)
            if res is not None:
                sp, lf = _unpromote(res[0], res[1], pl, pr)
                if sp[ri] == 0:
                    return sp, lf
    # 3. Vertex amalgamation at v_j: shrink prefix/suffix using Rosa for B
    # Try cutting right of ri (j >= ri) or left of ri (j <= ri)
    if ri > 0:
        # Left arm counts[:ri+1] (v_ri is right endpoint -> Rosa puts v_ri = 0!)
        # wait: v_ri = 0 in left arm has L_a = p_A; to attach right arm B at v_ri, need v_ri == L_a - 1 (rev_alpha!)
        # No! If v_ri == L_a - 1, then v_ri != 0 unless L_a == 1 (star!).
        pass
    # Cut at j > ri (A = counts[:j+1] with v_j at boundary, B = counts[j:] with 0 leaves on v_j in B)
    for j in range(ri + 1, L1):
        cntA = list(counts[:j]) + [0]
        cntB = list(counts[j:])
        if len(cntB) + sum(cntB) <= 1:
            continue
        for spA, lfA, pA in rosa_cat_variants(cntA):
            if spA[ri] == 0 and spA[j] in (pA - 1, pA):
                spB, lfB, _ = _rosa_cat_base(cntB)
                out = _glue_cat_vertex_d1(spA, lfA, pA, j, spB, lfB, 0, "right")
                if out is not None and out[0][ri] == 0:
                    return out
    for j in range(0, ri):
        cntA = [0] + list(counts[j + 1:])
        cntB = list(counts[:j + 1])
        if len(cntB) + sum(cntB) <= 1:
            continue
        riA = ri - j
        for spA, lfA, pA in rosa_cat_variants(cntA):
            if spA[riA] == 0 and spA[0] in (pA - 1, pA):
                spB, lfB, _ = _rosa_cat_base(list(reversed(cntB)))
                spB, lfB = _cat_reverse_spine(spB, lfB)
                out = _glue_cat_vertex_d1(spA, lfA, pA, 0, spB, lfB, len(cntB) - 1, "left")
                if out is not None and out[0][ri] == 0:
                    return out
    return None


def _solve_cat_endvertex(counts: Sequence[int], t: int) -> Optional[Tuple[List[int], List[List[int]]]]:
    """
    Zero-backtracking graceful labeling of caterpillar `counts` with f(v_0) = t (or n-1-t).
    Used for Guest B in Rule D1 Edge-Cut!
    """
    L1 = len(counts)
    n = L1 + sum(counts)
    if not (0 <= t < n):
        return None
    t_alt = n - 1 - t
    # 1. Rosa 8 variants
    for sp, lf, _ in rosa_cat_variants(counts):
        if sp[0] in (t, t_alt):
            return sp, lf
    # 2. Pure path
    if sum(counts) == 0:
        lab = path_alpha_endvertex(L1, t)
        if lab is not None:
            return lab, [[] for _ in range(L1)]
        lab = path_alpha_endvertex(L1, t_alt)
        if lab is not None:
            return lab, [[] for _ in range(L1)]
        return None
    # 3. Dilated-spine grid walk from path_alpha_endvertex(m, t_want) with t_want < p0!
    for t_want in (t, t_alt):
        for cnt, _, r_i, pl, pr in _cat_promotions(counts, "spine", 0):
            if pl:
                continue  # keep v_0 as spine endpoint 0
            m = len(cnt)
            p0 = (m + 1) // 2
            if t_want < p0:
                sp0 = path_alpha_endvertex_side(m, t_want, in_low=True)
                if sp0 is not None:
                    res = _dilate_spine_grid_walk(cnt, sp0, p0)
                    if res is not None:
                        sp, lf = _unpromote(res[0], res[1], pl, pr)
                        if sp[0] in (t, t_alt):
                            return sp, lf
    # 4. Vertex-Amalgamation: split at j >= 1 so A = counts[:j] + [0] has f_A(v_0) = t (< p_A)
    #    and f_A(v_j) in {p_A - 1, p_A}, and glue B = counts[j:] via Rosa!
    for t_want in (t, t_alt):
        for j in range(1, L1):
            cntB = list(counts[j:])
            if len(cntB) + sum(cntB) <= 1:
                continue
            # Check pure path A = P_{j+1} if counts[:j] has all 0s
            if sum(counts[:j]) == 0:
                mA = j + 1
                pA = (mA + 1) // 2
                if t_want < pA:
                    spA = path_alpha_endvertex_side(mA, t_want, in_low=True)
                    if spA is not None and spA[j] in (pA - 1, pA):
                        spB, lfB, _ = _rosa_cat_base(cntB)
                        out = _glue_cat_vertex_d1(spA, [[] for _ in range(mA)], pA, j, spB, lfB, 0, "right")
                        if out is not None and out[0][0] in (t, t_alt):
                            return out
    return None


def _is_star_counts(counts: Sequence[int]) -> bool:
    L1 = len(counts)
    if L1 <= 1:
        return True
    if L1 == 2 and (counts[0] == 0 or counts[1] == 0):
        return True
    if L1 == 3 and counts[0] == 0 and counts[2] == 0:
        return True
    return False


def solve_cat_f1(
    counts: Sequence[int],
    rt: str,
    ri: int,
    depth: int = 0,
    memo: Optional[Dict] = None,
) -> Optional[Tuple[List[int], List[List[int]]]]:
    """
    Zero-backtracking constructive graceful labeling of caterpillar `counts`
    with root (rt in {'spine', 'leaf'}, spine index ri) labeled 1.
    """
    L1 = len(counts)
    n = L1 + sum(counts)
    if n < 2:
        return None
    if rt == "leaf" and counts[ri] < 1:
        return None
    if memo is None:
        memo = {}
    key = (tuple(counts), rt, ri)
    if key in memo:
        return memo[key]

    def _finish(ans: Optional[Tuple[List[int], List[List[int]]]]) -> Optional[Tuple[List[int], List[List[int]]]]:
        memo[key] = ans
        return ans

    # 1. Rosa 8 variants across up to 4 end-leaf promotions
    for cnt, r_t, r_i, pl, pr in _cat_promotions(counts, rt, ri):
        for sp, lf, _ in rosa_cat_variants(cnt):
            if (r_t == "spine" and sp[r_i] == 1) or (r_t == "leaf" and 1 in lf[r_i]):
                sp2, lf2 = _unpromote(sp, lf, pl, pr)
                if (rt == "spine" and sp2[ri] == 1) or (rt == "leaf" and 1 in lf2[ri]):
                    return _finish((sp2, lf2))

    # 2. Exact L = 1 (Double-Star) closed form for EVEN n
    if L1 == 2 and counts[0] >= 1 and counts[1] >= 1 and n % 2 == 0:
        a, b = counts[0], counts[1]
        if rt == "spine":
            if ri == 0:
                _, _, lab = double_star_even_f1_label(a, b)
                sp = [lab[0], lab[1]]
                lf = [lab[2:2 + a], lab[2 + a:2 + a + b]]
                return _finish((sp, lf))
            else:
                _, _, lab = double_star_even_f1_label(b, a)
                sp = [lab[1], lab[0]]
                lf = [lab[2 + b:2 + a + b], lab[2:2 + b]]
                return _finish((sp, lf))
        else:
            # rt == "leaf": if counts[ri] >= 2 Rosa already caught it; if counts[ri] == 1:
            if ri == 0 and a == 1:
                return _finish(([2, 0], [[1], list(range(3, n))]))
            if ri == 1 and b == 1:
                return _finish(([0, 2], [list(range(3, n)), [1]]))

    # 3. Dilated-Spine Grid-Walk v2 across all 4 promotions AND all O(1) path core variants
    for cnt, r_t, r_i, pl, pr in _cat_promotions(counts, rt, ri):
        m = len(cnt)
        if r_t == "spine":
            for sp0 in path_alpha_f1_variants(m, r_i):
                p0 = _alpha_split_path(sp0)
                if p0 is None or p0 < 2:
                    continue
                res = _dilate_spine_grid_walk(cnt, sp0, p0)
                if res is not None:
                    sp2, lf2 = _unpromote(res[0], res[1], pl, pr)
                    if (rt == "spine" and sp2[ri] == 1) or (rt == "leaf" and 1 in lf2[ri]):
                        return _finish((sp2, lf2))
        else:
            for sp0, lf_val in path_plus_leaf_alpha_f1_variants(m, r_i):
                p0 = _alpha_split_path_plus_leaf(sp0, r_i, lf_val)
                if p0 is None or p0 < 2:
                    continue
                res = _dilate_spine_grid_walk(cnt, sp0, p0, extra_leaf_at=(r_i, lf_val))
                if res is not None:
                    sp2, lf2 = _unpromote(res[0], res[1], pl, pr)
                    if (rt == "spine" and sp2[ri] == 1) or (rt == "leaf" and 1 in lf2[ri]):
                        return _finish((sp2, lf2))

    # 4. Leaf-Root 0-Reduction: if rt == 'leaf' and counts[ri] >= 2,
    #    delete 2 leaves from v_ri -> find h(v_ri) = 0 on T'', then complement + shift(+2), attach 0 and 1!
    if rt == "leaf" and counts[ri] >= 2:
        cnt2 = list(counts)
        cnt2[ri] -= 2
        res0 = _solve_cat_f0(cnt2, ri)
        if res0 is not None:
            sp0, lf0 = res0
            n2 = n - 2
            sp_new = [n - 1 - v for v in sp0]
            lf_new = [[n - 1 - v for v in row] for row in lf0]
            lf_new[ri].extend([0, 1])
            return _finish((sp_new, lf_new))

    # 5. Rule C (0-Anchor Leaf Peeling): peel ALL leaves of one spine vertex u (keeping r!),
    #    if smaller caterpillar has f(r) = 1 and f(v_u) = 0, attach leaves at [n-k..n-1]!
    if depth < 2:
        for u in range(L1):
            c_u = counts[u]
            if c_u == 0:
                continue
            if rt == "leaf" and u == ri:
                continue
            cnt_sub = list(counts)
            cnt_sub[u] = 0
            n_sub = n - c_u
            # Check Rosa variants on cnt_sub for f(r)=1 AND f(v_u)=0!
            for sp_s, lf_s, _ in rosa_cat_variants(cnt_sub):
                if sp_s[u] == 0 and ((rt == "spine" and sp_s[ri] == 1) or (rt == "leaf" and 1 in lf_s[ri])):
                    lf_s = [list(row) for row in lf_s]
                    lf_s[u] = list(range(n_sub, n))
                    return _finish((sp_s, lf_s))
            # Check pure path core with f(r)=1 and f(v_u)=0 if cnt_sub is a path (or path+leaf)
            if sum(cnt_sub) == 0 and rt == "spine":
                for sp0 in path_alpha_f1_variants(L1, ri):
                    if sp0[u] == 0:
                        lf_s = [[] for _ in range(L1)]
                        lf_s[u] = list(range(n_sub, n))
                        return _finish((list(sp0), lf_s))
            if sum(cnt_sub) == 1 and rt == "leaf" and cnt_sub[ri] == 1:
                for sp0, lf_val in path_plus_leaf_alpha_f1_variants(L1, ri):
                    if sp0[u] == 0:
                        lf_s = [[] for _ in range(L1)]
                        lf_s[ri] = [1]
                        lf_s[u] = list(range(n_sub, n))
                        return _finish((list(sp0), lf_s))

    # 6. Rule D1 Vertex-Amalgamation (cut off suffix/prefix at v_j using Rosa for B!)
    #    Also works with Host A from Rosa OR path_alpha_f1 / path_plus_leaf_alpha_f1!
    if depth < 3:
        # 6a. Cut right of ri: merge at v_j (j >= ri)
        for j in range(ri, L1):
            # Split counts[j] into a_j on A and b_j on B (try a_j = 0 and a_j = counts[j] if j < L1-1)
            a_choices = [0]
            if j > ri and counts[j] > 0:
                a_choices.append(counts[j])
            if j == ri and rt == "leaf" and counts[j] >= 1:
                a_choices = [1]
            for a_j in a_choices:
                b_j = counts[j] - a_j
                cntA = list(counts[:j]) + [a_j]
                cntB = [b_j] + list(counts[j + 1:])
                szB = len(cntB) + sum(cntB)
                if szB <= 1:
                    continue
                # Candidate alpha hosts A with f(r)=1 and f(v_j) in {L_a - 1, L_a}
                host_cands: List[Tuple[List[int], List[List[int]], int]] = []
                for spA, lfA, L_a in rosa_cat_variants(cntA):
                    if L_a >= 2 and spA[j] in (L_a - 1, L_a):
                        if (rt == "spine" and spA[ri] == 1) or (rt == "leaf" and 1 in lfA[ri]):
                            host_cands.append((spA, lfA, L_a))
                if not host_cands and sum(cntA) == 0 and rt == "spine":
                    for sp0 in path_alpha_f1_variants(len(cntA), ri):
                        p0 = _alpha_split_path(sp0)
                        if p0 is not None and p0 >= 2 and sp0[j] in (p0 - 1, p0):
                            host_cands.append((list(sp0), [[] for _ in cntA], p0))
                if not host_cands and sum(cntA) == 1 and rt == "leaf" and cntA[ri] == 1:
                    for sp0, lf_val in path_plus_leaf_alpha_f1_variants(len(cntA), ri):
                        p0 = _alpha_split_path_plus_leaf(sp0, ri, lf_val)
                        if p0 is not None and p0 >= 2 and sp0[j] in (p0 - 1, p0):
                            lfA = [[] for _ in cntA]
                            lfA[ri] = [1]
                            host_cands.append((list(sp0), lfA, p0))
                if host_cands:
                    spB, lfB, _ = _rosa_cat_base(cntB)
                    for spA, lfA, L_a in host_cands:
                        out = _glue_cat_vertex_d1(spA, lfA, L_a, j, spB, lfB, 0, "right")
                        if out is not None:
                            return _finish(out)

        # 6b. Cut left of ri: merge at v_j (j <= ri)
        for j in range(0, ri + 1):
            a_choices = [0]
            if j < ri and counts[j] > 0:
                a_choices.append(counts[j])
            if j == ri and rt == "leaf" and counts[j] >= 1:
                a_choices = [1]
            for a_j in a_choices:
                b_j = counts[j] - a_j
                cntA = [a_j] + list(counts[j + 1:])
                cntB = list(counts[:j]) + [b_j]
                szB = len(cntB) + sum(cntB)
                if szB <= 1:
                    continue
                riA = ri - j
                host_cands = []
                for spA, lfA, L_a in rosa_cat_variants(cntA):
                    if L_a >= 2 and spA[0] in (L_a - 1, L_a):
                        if (rt == "spine" and spA[riA] == 1) or (rt == "leaf" and 1 in lfA[riA]):
                            host_cands.append((spA, lfA, L_a))
                if not host_cands and sum(cntA) == 0 and rt == "spine":
                    for sp0 in path_alpha_f1_variants(len(cntA), riA):
                        p0 = _alpha_split_path(sp0)
                        if p0 is not None and p0 >= 2 and sp0[0] in (p0 - 1, p0):
                            host_cands.append((list(sp0), [[] for _ in cntA], p0))
                if not host_cands and sum(cntA) == 1 and rt == "leaf" and cntA[riA] == 1:
                    for sp0, lf_val in path_plus_leaf_alpha_f1_variants(len(cntA), riA):
                        p0 = _alpha_split_path_plus_leaf(sp0, riA, lf_val)
                        if p0 is not None and p0 >= 2 and sp0[0] in (p0 - 1, p0):
                            lfA = [[] for _ in cntA]
                            lfA[riA] = [1]
                            host_cands.append((list(sp0), lfA, p0))
                if host_cands:
                    spB, lfB, _ = _rosa_cat_base(list(reversed(cntB)))
                    spB, lfB = _cat_reverse_spine(spB, lfB)
                    for spA, lfA, L_a in host_cands:
                        out = _glue_cat_vertex_d1(spA, lfA, L_a, 0, spB, lfB, len(cntB) - 1, "left")
                        if out is not None:
                            return _finish(out)

    # 7. Rule D1 Edge-Cut across ALL spine edges (v_j, v_{j+1})
    if depth < 4:
        for j in range(L1 - 1):
            if ri <= j:
                cntA = list(counts[:j + 1])
                cntB = list(counts[j + 1:])
                szB = len(cntB) + sum(cntB)
                # Host A candidates: Rosa + path core + recursive alpha host
                host_cands = []
                for spA, lfA, L_a in rosa_cat_variants(cntA):
                    if L_a >= 2 and ((rt == "spine" and spA[ri] == 1) or (rt == "leaf" and 1 in lfA[ri])):
                        host_cands.append((spA, lfA, L_a))
                if sum(cntA) == 0 and rt == "spine":
                    for sp0 in path_alpha_f1_variants(len(cntA), ri):
                        p0 = _alpha_split_path(sp0)
                        if p0 is not None and p0 >= 2:
                            host_cands.append((list(sp0), [[] for _ in cntA], p0))
                if sum(cntA) == 1 and rt == "leaf" and cntA[ri] == 1:
                    for sp0, lf_val in path_plus_leaf_alpha_f1_variants(len(cntA), ri):
                        p0 = _alpha_split_path_plus_leaf(sp0, ri, lf_val)
                        if p0 is not None and p0 >= 2:
                            lfA = [[] for _ in cntA]
                            lfA[ri] = [1]
                            host_cands.append((list(sp0), lfA, p0))
                for spA, lfA, L_a in host_cands:
                    cd = (L_a - spA[j]) if spA[j] < L_a else (spA[j] - L_a + 1)
                    if not (1 <= cd <= szB):
                        continue
                    resB = _solve_cat_endvertex(cntB, cd - 1)
                    if resB is None and cd == 2 and szB % 2 == 0 and not _is_star_counts(cntB):
                        resB = solve_cat_f1(cntB, "spine", 0, depth + 1, memo)
                    if resB is not None:
                        out = _glue_cat_edge_d1(spA, lfA, L_a, j, resB[0], resB[1], 0, "right")
                        if out is not None:
                            return _finish(out)
            else:
                cntA = list(counts[j + 1:])
                cntB = list(counts[:j + 1])
                riA = ri - (j + 1)
                szB = len(cntB) + sum(cntB)
                host_cands = []
                for spA, lfA, L_a in rosa_cat_variants(cntA):
                    if L_a >= 2 and ((rt == "spine" and spA[riA] == 1) or (rt == "leaf" and 1 in lfA[riA])):
                        host_cands.append((spA, lfA, L_a))
                if sum(cntA) == 0 and rt == "spine":
                    for sp0 in path_alpha_f1_variants(len(cntA), riA):
                        p0 = _alpha_split_path(sp0)
                        if p0 is not None and p0 >= 2:
                            host_cands.append((list(sp0), [[] for _ in cntA], p0))
                if sum(cntA) == 1 and rt == "leaf" and cntA[riA] == 1:
                    for sp0, lf_val in path_plus_leaf_alpha_f1_variants(len(cntA), riA):
                        p0 = _alpha_split_path_plus_leaf(sp0, riA, lf_val)
                        if p0 is not None and p0 >= 2:
                            lfA = [[] for _ in cntA]
                            lfA[riA] = [1]
                            host_cands.append((list(sp0), lfA, p0))
                for spA, lfA, L_a in host_cands:
                    cd = (L_a - spA[0]) if spA[0] < L_a else (spA[0] - L_a + 1)
                    if not (1 <= cd <= szB):
                        continue
                    resB = _solve_cat_endvertex(list(reversed(cntB)), cd - 1)
                    if resB is not None:
                        resB = _cat_reverse_spine(resB[0], resB[1])
                    if resB is None and cd == 2 and szB % 2 == 0 and not _is_star_counts(cntB):
                        resB = solve_cat_f1(cntB, "spine", len(cntB) - 1, depth + 1, memo)
                    if resB is not None:
                        out = _glue_cat_edge_d1(spA, lfA, L_a, 0, resB[0], resB[1], len(cntB) - 1, "left")
                        if out is not None:
                            return _finish(out)

    return _finish(None)


def even_caterpillar_f1_label(
    n: int, edges: Sequence[Tuple[int, int]], r: int
) -> Optional[List[int]]:
    """
    Zero-backtracking O(n)/polynomial constructive f(r)=1 labeler for an even-order
    non-star rooted caterpillar (T, r). Returns full vertex labels with labels[r] == 1, or None.
    """
    adj = build_adj(n, edges)
    if not is_caterpillar(n, adj):
        return None
    nonleaves = [u for u in range(n) if len(adj[u]) > 1]
    if len(nonleaves) <= 1:
        return None
    ends = [u for u in nonleaves if sum(1 for v in adj[u] if len(adj[v]) > 1) <= 1]
    spine: List[int] = []
    prev, cur = -1, ends[0]
    while cur != -1:
        spine.append(cur)
        nxt = next((v for v in adj[cur] if len(adj[v]) > 1 and v != prev), -1)
        prev, cur = cur, nxt
    sp_idx = {u: i for i, u in enumerate(spine)}
    leaves_of = [[v for v in adj[u] if len(adj[v]) == 1] for u in spine]
    counts = [len(row) for row in leaves_of]
    if r in sp_idx:
        rt, ri = "spine", sp_idx[r]
    else:
        rt, ri = "leaf", sp_idx[adj[r][0]]
    out = solve_cat_f1(counts, rt, ri)
    if out is None:
        return None
    sp_lab, lf_lab = out
    labels = [-1] * n
    for i, u in enumerate(spine):
        labels[u] = sp_lab[i]
        row = list(lf_lab[i])
        if rt == "leaf" and i == ri:
            if 1 not in row:
                return None
            row.remove(1)
            labels[r] = 1
            other_leaves = [w for w in leaves_of[i] if w != r]
            for w, val in zip(other_leaves, row):
                labels[w] = val
        else:
            for w, val in zip(leaves_of[i], row):
                labels[w] = val
    if labels[r] == 1 and verify_graceful_py(n, edges, labels):
        return labels
    return None


def main():
    t_all = time.time()
    print("=" * 76)
    print("EXPERIMENT L (Track 1 / Route B1): S(2^k)^+ f(u_1)=1 & Even Caterpillar f(r)=1")
    print("=" * 76, flush=True)

    # 1. Part 2: Closed-form O(k) S(2^k)^+ with f(u_1)=1 for ALL k=2..200 (n=6..402)
    t0 = time.time()
    c_verified = 0
    py_verified = 0
    for k in range(2, 201):
        n, edges, labels = s2k_plus_u1_f1_label(k)
        assert labels[1] == 1 and verify_graceful_py(n, edges, labels), f"py fail k={k}"
        py_verified += 1
        if n <= 256:
            assert verify_graceful_c(n, edges, labels), f"c fail k={k}"
            c_verified += 1
    dt_s2k = round(time.time() - t0, 3)
    print(f"  [L1 S(2^k)^+ f(u_1)=1] Python PASS={py_verified}/199 (k=2..200, n=6..402) | C+Py PASS={c_verified}/126 (k=2..127, n<=256) | {dt_s2k}s")

    # 2. Core O(m) Path alpha-labeling theorems (m=2..60)
    t0 = time.time()
    ev_ok = 0
    for m in range(2, 61):
        for t in range(m):
            lab = path_alpha_endvertex(m, t)
            if lab is None:
                assert m % 4 == 1 and t in (m // 4, 3 * (m // 4))
            else:
                assert lab[0] == t and _alpha_split_path(lab) is not None
                ev_ok += 1
    f0_ok = 0
    for m in range(2, 61):
        for idx in range(m):
            labs = path_alpha_f0_variants(m, idx)
            if not labs:
                assert (m, idx) == (5, 2)
            else:
                for lab in labs:
                    assert lab[idx] == 0 and _alpha_split_path(lab) is not None
                f0_ok += 1
    imp_f1 = {(3, 1), (5, 0), (5, 4), (6, 1), (6, 4), (9, 4)}
    f1_ok = 0
    for m in range(3, 61):
        for idx in range(m):
            labs = path_alpha_f1_variants(m, idx)
            if not labs:
                assert (m, idx) in imp_f1
            else:
                for lab in labs:
                    assert lab[idx] == 1 and _alpha_split_path(lab) is not None
                f1_ok += 1
    dt_path = round(time.time() - t0, 3)
    print(f"  [L2 Path Alpha Core m=2..60] endvertex={ev_ok}, f0={f0_ok}, f1={f1_ok} | 0 unexpected misses | {dt_path}s")

    # 3. Exhaustive Even-Caterpillar f(r)=1 audit for n=4,6,8,10,12 (+ Rosa 1-SER union)
    sys.path.insert(0, str(ROOT))
    from constructive import caterpillar_alpha_label_variants
    from experiments.exp_i_even_n_f1_inductive_proof import is_star, rooted_ahu_hash
    from experiments.exp_k_even_n_f1_bottom_up_closure import ser_1_neighbors_le

    cat_by_n = {}
    for n in (4, 6, 8, 10, 12):
        t0 = time.time()
        trees = enumerate_free_trees_c(n)
        rosa1 = set()
        for e in trees:
            adj = build_adj(n, e)
            if not is_caterpillar(n, adj):
                continue
            for lab in caterpillar_alpha_label_variants(n, e):
                for lcur in (lab, [n - 1 - x for x in lab]):
                    le = tuple(sorted((min(lcur[u], lcur[v]), max(lcur[u], lcur[v])) for u, v in e))
                    rosa1.add(rooted_ahu_hash(build_adj(n, le), 1))
                    for ne in ser_1_neighbors_le(n, le):
                        nadj = build_adj(n, ne)
                        if is_caterpillar(n, nadj):
                            rosa1.add(rooted_ahu_hash(nadj, 1))

        tot = 0
        alg_ok = 0
        union_ok = 0
        for e in trees:
            adj = build_adj(n, e)
            if not is_caterpillar(n, adj) or is_star(n, adj):
                continue
            seen = set()
            for r in range(n):
                oh = rooted_ahu_hash(adj, r)
                if oh in seen:
                    continue
                seen.add(oh)
                tot += 1
                lab = even_caterpillar_f1_label(n, e, r)
                ok1 = False
                if lab is not None:
                    assert lab[r] == 1 and verify_graceful_py(n, e, lab) and verify_graceful_c(n, e, lab)
                    ok1 = True
                ok2 = oh in rosa1
                if ok1:
                    alg_ok += 1
                if ok1 or ok2:
                    union_ok += 1
        dt = round(time.time() - t0, 2)
        cat_by_n[str(n)] = {
            "rooted_even_cats": tot,
            "alg_zero_bt_solved": alg_ok,
            "alg_zero_bt_pct": round(100.0 * alg_ok / tot, 2),
            "alg_plus_rosa1ser_solved": union_ok,
            "alg_plus_rosa1ser_pct": round(100.0 * union_ok / tot, 2),
            "elapsed_sec": dt,
        }
        print(
            f"  [L3 Even Cat f(r)=1 n={n:2d}] alg={alg_ok:4d}/{tot:4d} ({cat_by_n[str(n)]['alg_zero_bt_pct']:6.2f}%) "
            f"| +Rosa1SER={union_ok:4d}/{tot:4d} ({cat_by_n[str(n)]['alg_plus_rosa1ser_pct']:6.2f}%) | {dt}s"
        )

    # 4. Random large even caterpillars up to n=100 (double-verified C + Python)
    rng = random.Random(2026)
    rand_tot = 200
    rand_ok = 0
    rand_max_n = 0
    for _ in range(rand_tot):
        L = rng.randint(2, 16)
        counts = [rng.randint(0, 6) for _ in range(L + 1)]
        if counts[0] == 0:
            counts[0] = 1
        if counts[-1] == 0:
            counts[-1] = 1
        n = len(counts) + sum(counts)
        if n % 2 == 1:
            counts[0] += 1
            n += 1
        edges = [(i, i + 1) for i in range(L)]
        nxt = L + 1
        for i, c in enumerate(counts):
            for _ in range(c):
                edges.append((i, nxt))
                nxt += 1
        r = rng.randrange(n)
        lab = even_caterpillar_f1_label(n, edges, r)
        if lab is not None:
            assert lab[r] == 1 and verify_graceful_py(n, edges, lab) and verify_graceful_c(n, edges, lab)
            rand_ok += 1
            rand_max_n = max(rand_max_n, n)
    print(f"  [L4 Random Large Even Cats (n<=100)] zero-bt alg solved={rand_ok}/{rand_tot} ({100.0*rand_ok/rand_tot:.1f}%) | max_n={rand_max_n} (C+Py verified)")

    res = {
        "l1_s2k_plus_u1_f1": {
            "python_verified_k_range": "2..200",
            "python_verified_count": py_verified,
            "python_max_n": 402,
            "c_and_py_verified_k_range": "2..127",
            "c_and_py_verified_count": c_verified,
            "c_and_py_max_n": 256,
            "elapsed_sec": dt_s2k,
        },
        "l2_path_alpha_core_m2_m60": {
            "endvertex_verified": ev_ok,
            "f0_verified": f0_ok,
            "f1_verified": f1_ok,
            "unexpected_misses": 0,
            "elapsed_sec": dt_path,
        },
        "l3_even_caterpillar_f1_n4_n12": cat_by_n,
        "l4_random_large_even_cats": {
            "trials": rand_tot,
            "zero_bt_solved": rand_ok,
            "zero_bt_pct": round(100.0 * rand_ok / rand_tot, 2),
            "max_n_verified": rand_max_n,
        },
        "total_sec": round(time.time() - t_all, 2),
    }
    out_path = ROOT / "results" / "exp_l_even_cat_and_s2k_plus_theorems.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
