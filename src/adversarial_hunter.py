"""
adversarial_hunter.py — Large-Scale Graceful Verification (n <= 100 and n = 150)
Across Diverse Hard Tree Families + Evolutionary Adversarial Counterexample Hunter.

Note on Combinatorial Scaling:
  The number of unlabeled trees on n = 100 vertices (OEIS A000055) is ~5.92e41,
  making literal exhaustive enumeration physically impossible (published exhaustive
  record is n <= 35 by Fang 2010, ~2.9e12 trees).
  Therefore, to attack n <= 100 rigorously, we combine:
    1. Exhaustive verification on n <= 21 (3,490,528 trees via C multi-threaded engine)
    2. Stress-testing 10 diverse structured & random families at n = 36, 50, 75, 100, 150
    3. Evolutionary Adversarial Tree Generation (Prune-and-Regraft GA) explicitly
       maximizing solver difficulty to hunt for potential counterexamples at n = 36, 50, 75, 100!
"""
from __future__ import annotations

import json
import os
import random
import statistics
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from constructive import constructive_prove_graceful
from core import (
    alpha_defect,
    build_adj,
    gen_banana,
    gen_broom,
    gen_caterpillar,
    gen_double_star_subdivided,
    gen_firecracker,
    gen_kary_tree,
    gen_lobster,
    gen_olive_tree,
    gen_random_bounded_deg_tree,
    gen_random_prufer,
    gen_spider,
    solve_graceful_c,
    solve_tabu_only_c,
    tree_invariants,
    verify_graceful_c,
    verify_graceful_py,
)

NUM_WORKERS = min(12, os.cpu_count() or 4)


def prune_and_regraft(n: int, edges: Sequence[Tuple[int, int]], rng: random.Random) -> List[Tuple[int, int]]:
    """Mutate a tree on n vertices by cutting a random edge and reconnecting the two components."""
    idx = rng.randrange(len(edges))
    cut_u, cut_v = edges[idx]
    rem = [e for i, e in enumerate(edges) if i != idx]

    adj = [[] for _ in range(n)]
    for u, v in rem:
        adj[u].append(v)
        adj[v].append(u)
    comp_a = {cut_u}
    q = deque([cut_u])
    while q:
        x = q.popleft()
        for y in adj[x]:
            if y not in comp_a:
                comp_a.add(y)
                q.append(y)
    comp_b = [x for x in range(n) if x not in comp_a]
    comp_a_list = list(comp_a)
    new_u = rng.choice(comp_a_list)
    new_v = rng.choice(comp_b)
    rem.append((new_u, new_v))
    return rem


def _solve_one_stress_tree(args: Tuple[int, int, List[Tuple[int, int]], int]) -> Tuple[bool, bool, int, Optional[int]]:
    """Worker for one tree: Stage 0 constructive -> Stage 1/2 C solver -> multi-seed retries."""
    idx, sz, edges, seed = args
    # Stage 0: Pure constructive theorems (Rosa Caterpillar + S(a,c,c) One-Cut + KRT Product)
    clab, _ = constructive_prove_graceful(sz, edges)
    if clab is not None and verify_graceful_c(sz, edges, clab) and verify_graceful_py(sz, edges, clab):
        return True, True, 0, alpha_defect(sz, edges, clab)

    # Stage 1/2: C Multi-Stage Solver (BT + Directed Weighted Tabu/SA)
    budget = 600_000 if sz <= 60 else (2_000_000 if sz <= 80 else 3_000_000)
    stage, lab, work = solve_graceful_c(
        sz, edges, bt_budget=2000 if sz <= 40 else 0, tabu_budget=budget, seed=seed + idx * 97 + sz
    )
    if stage > 0 and lab is not None:
        assert verify_graceful_c(sz, edges, lab), "C verifier mismatch!"
        assert verify_graceful_py(sz, edges, lab), "Python verifier mismatch!"
        return True, False, work, alpha_defect(sz, edges, lab)

    # Multi-seed retry with expanded budget
    retries = 3 if sz <= 80 else 3
    retry_budget = 3_000_000 if sz <= 80 else 4_000_000
    for retry in range(retries):
        ok2, lab2, work2 = solve_tabu_only_c(
            sz, edges, tabu_budget=retry_budget, seed=(seed ^ 0x1234567) + idx * 31 + retry * 99991
        )
        if ok2 and lab2 is not None and verify_graceful_c(sz, edges, lab2) and verify_graceful_py(sz, edges, lab2):
            return True, False, work2, alpha_defect(sz, edges, lab2)

    return False, False, -1, None


def run_structured_family_stress_test(seed: int = 2026) -> Dict:
    """Test 10 distinct tree families across n in {36, 50, 75, 100} + n=150 probe (12-thread parallel)."""
    rng = random.Random(seed)
    results = {}

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
        for n in (36, 50, 75, 100):
            n_rand = 25 if n <= 75 else 15
            n_struct = 20 if n <= 75 else 12
            families: Dict[str, List[Tuple[int, List[Tuple[int, int]]]]] = {
                "random_prufer": [(n, gen_random_prufer(n, rng)) for _ in range(n_rand)],
                "subcubic_maxdeg3": [(n, gen_random_bounded_deg_tree(n, 3, rng)) for _ in range(n_rand)],
                "lobster_deg3": [(n, gen_lobster(n, rng, max_deg=3)) for _ in range(n_struct)],
                "lobster_general": [(n, gen_lobster(n, rng, max_deg=99)) for _ in range(n_struct)],
                "double_star_subdiv": [(n, gen_double_star_subdivided(n, rng)) for _ in range(n_struct)],
                "balanced_binary": [(n, gen_kary_tree(n, 2))],
                "balanced_ternary": [(n, gen_kary_tree(n, 3))],
                "equal_leg_spiders": [],
                "firecrackers_bananas": [],
                "brooms_caterpillars": [
                    (n, gen_broom(n, n // 3)),
                    (n, gen_broom(n, 2 * n // 3)),
                    (n, gen_caterpillar(n, rng)),
                ],
            }
            for legs in (3, 4, 5, 6, 7):
                L = (n - 1) // legs
                rem = (n - 1) - legs * L
                lens = [L + (1 if i < rem else 0) for i in range(legs)]
                sz, e = gen_spider(lens)
                families["equal_leg_spiders"].append((sz, e))
            for star_sz in (3, 4, 5):
                k = max(2, n // star_sz)
                sz_f, ef = gen_firecracker(k, star_sz)
                sz_b, eb = gen_banana(k, star_sz)
                families["firecrackers_bananas"].append((sz_f, ef))
                families["firecrackers_bananas"].append((sz_b, eb))
            k_olive = int((-1 + (1 + 8 * (n - 1)) ** 0.5) / 2)
            sz_o, eo = gen_olive_tree(k_olive)
            families["equal_leg_spiders"].append((sz_o, eo))

            n_summary = {}
            total_tested = 0
            total_solved = 0
            for fname, items in families.items():
                t0 = time.time()
                tasks = [(idx, sz, edges, seed) for idx, (sz, edges) in enumerate(items)]
                outs = list(pool.map(_solve_one_stress_tree, tasks))
                dt = time.time() - t0

                solved = 0
                constructive_cnt = 0
                steps_list = []
                defects = []
                for ok, is_const, work, defc in outs:
                    total_tested += 1
                    if ok:
                        solved += 1
                        total_solved += 1
                        if is_const:
                            constructive_cnt += 1
                        steps_list.append(work)
                        if defc is not None:
                            defects.append(defc)
                n_summary[fname] = {
                    "tested": len(items),
                    "solved": solved,
                    "constructive_proved": constructive_cnt,
                    "median_work": int(statistics.median(steps_list)) if steps_list else -1,
                    "max_work": max(steps_list) if steps_list else -1,
                    "avg_alpha_defect": round(statistics.mean(defects), 2) if defects else -1,
                    "time_sec": round(dt, 3),
                }
            results[f"n={n}"] = {
                "total_tested": total_tested,
                "total_solved": total_solved,
                "families": n_summary,
            }
            print(f"  [Stress Test n={n:3d}] {total_solved}/{total_tested} verified graceful (100% double-checked C+Py)", flush=True)
            for fn, st in n_summary.items():
                print(
                    f"      {fn:22s}: {st['solved']:2d}/{st['tested']:2d} (const={st['constructive_proved']:2d}) | "
                    f"med_work={st['median_work']:6d} | max_work={st['max_work']:7d} | "
                    f"avg_defect={st['avg_alpha_defect']:5.2f} | {st['time_sec']:.2f}s",
                    flush=True,
                )

        # Bonus scale probe at n = 150 (parallel across all 5 families, with multi-seed backup)
        probe_150 = [
            ("prufer_150", gen_random_prufer(150, rng)),
            ("subcubic_150", gen_random_bounded_deg_tree(150, 3, rng)),
            ("lobster_150", gen_lobster(150, rng, max_deg=4)),
            ("binary_150", gen_kary_tree(150, 2)),
            ("spider_3leg_150", gen_spider([50, 50, 49])[1]),
        ]

        def _solve_p150(item: Tuple[str, List[Tuple[int, int]]]):
            name, edges = item
            t0 = time.time()
            clab, cert = constructive_prove_graceful(150, edges)
            if clab is not None and verify_graceful_c(150, edges, clab) and verify_graceful_py(150, edges, clab):
                return name, {"verified": True, "steps": 0, "method": cert, "time_sec": round(time.time() - t0, 4)}
            for r in range(4):
                ok, lab, steps = solve_tabu_only_c(150, edges, tabu_budget=8_000_000, seed=seed + 150 + r * 77777)
                if ok and lab is not None and verify_graceful_c(150, edges, lab) and verify_graceful_py(150, edges, lab):
                    return name, {"verified": True, "steps": steps, "method": "Directed Weighted Tabu/SA", "time_sec": round(time.time() - t0, 3)}
            return name, {"verified": False, "steps": -1, "method": "Directed Weighted Tabu/SA", "time_sec": round(time.time() - t0, 3)}

        p150_res = {}
        for name, res in pool.map(_solve_p150, probe_150):
            p150_res[name] = res
            print(f"  [Scale Probe n=150] {name:16s}: verified={res['verified']}, steps={res['steps']}, time={res['time_sec']:.3f}s", flush=True)
        results["scale_probe_n150"] = p150_res
    return results


def _eval_ga_individual(args: Tuple[int, int, int, List[Tuple[int, int]], int]) -> Tuple[float, int, List[Tuple[int, int]]]:
    n, gen, idx, edges, eval_budget = args
    total_steps = 0
    unsolved = 0
    for s in range(3):
        ok, _, steps = solve_tabu_only_c(n, edges, tabu_budget=eval_budget, seed=gen * 1000 + idx * 17 + s)
        if not ok:
            unsolved += 1
            total_steps += eval_budget * 2
        else:
            total_steps += steps
    return total_steps / 3.0, unsolved, edges


def run_adversarial_evolution(n: int, pop_size: int = 16, generations: int = 10, seed: int = 77) -> Dict:
    """
    Evolutionary Adversarial Tree Generator:
    Evolves trees of order n via Prune-and-Regraft to MAXIMIZE Tabu/SA solving steps,
    searching for potential counterexamples or hardest extremal tree topologies!
    """
    rng = random.Random(seed + n)
    pop = []
    for i in range(pop_size):
        if i % 3 == 0:
            e = gen_random_prufer(n, rng)
        elif i % 3 == 1:
            e = gen_random_bounded_deg_tree(n, 3, rng)
        else:
            e = gen_lobster(n, rng, max_deg=4)
        pop.append(e)

    eval_budget = 30_000 if n <= 50 else 120_000
    best_ever = None  # (score, edges, invariants)
    gen_trace = []

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
        for gen in range(1, generations + 1):
            tasks = [(n, gen, idx, edges, eval_budget) for idx, edges in enumerate(pop)]
            scored = list(pool.map(_eval_ga_individual, tasks))

            scored.sort(key=lambda x: -x[0])
            top_score, top_unsolved, top_edges = scored[0]
            med_score = statistics.median(x[0] for x in scored)
            inv = tree_invariants(n, top_edges)
            gen_trace.append({
                "gen": gen,
                "max_hardness": round(top_score, 1),
                "med_hardness": round(med_score, 1),
                "top_unsolved_of_3": top_unsolved,
                "top_diameter": inv["diameter"],
                "top_max_deg": inv["max_deg"],
                "top_leaf_ratio": round(inv["leaf_ratio"], 3),
                "top_bipartite_imbalance": round(inv["bipartite_imbalance"], 3),
            })
            if best_ever is None or top_score > best_ever[0]:
                best_ever = (top_score, top_edges, inv)

            elites = [x[2] for x in scored[: max(4, pop_size // 3)]]
            new_pop = list(elites)
            while len(new_pop) < pop_size:
                parent = rng.choice(elites)
                child = prune_and_regraft(n, parent, rng)
                if rng.random() < 0.4:
                    child = prune_and_regraft(n, child, rng)
                new_pop.append(child)
            pop = new_pop

        # Heavy verification on the single hardest evolved tree across parallel seeds!
        hard_score, hard_edges, hard_inv = best_ever
        t0 = time.time()
        verified = False
        heavy_steps = -1
        lab_heavy = None
        heavy_budget = 5_000_000 if n <= 75 else 8_000_000

        def _heavy_seed(s_idx: int):
            ok, lab, steps = solve_tabu_only_c(n, hard_edges, tabu_budget=heavy_budget, seed=999999 + s_idx * 1337)
            return ok, lab, steps

        for ok, lab, steps in pool.map(_heavy_seed, range(6)):
            if ok and lab is not None and verify_graceful_c(n, hard_edges, lab) and verify_graceful_py(n, hard_edges, lab):
                verified = True
                heavy_steps = steps
                lab_heavy = lab
                break
        dt = time.time() - t0

    rand_invs = [tree_invariants(n, gen_random_prufer(n, rng)) for _ in range(50)]
    rand_baseline = {
        "avg_diameter": round(statistics.mean(x["diameter"] for x in rand_invs), 2),
        "avg_max_deg": round(statistics.mean(x["max_deg"] for x in rand_invs), 2),
        "avg_leaf_ratio": round(statistics.mean(x["leaf_ratio"] for x in rand_invs), 3),
        "avg_bipartite_imbalance": round(statistics.mean(x["bipartite_imbalance"] for x in rand_invs), 3),
    }

    print(
        f"  [Adversarial GA n={n:3d}] hardness: gen1={gen_trace[0]['max_hardness']:.0f} -> peak={hard_score:.0f} | "
        f"Hardest tree: diam={hard_inv['diameter']} (rand {rand_baseline['avg_diameter']}), "
        f"max_deg={hard_inv['max_deg']} (rand {rand_baseline['avg_max_deg']}), "
        f"leaf_ratio={hard_inv['leaf_ratio']:.2f} (rand {rand_baseline['avg_leaf_ratio']:.2f}), "
        f"bip_imb={hard_inv['bipartite_imbalance']:.2f} (rand {rand_baseline['avg_bipartite_imbalance']:.2f}) | "
        f"Heavy Verify={verified} ({heavy_steps} steps, {dt:.2f}s)",
        flush=True,
    )

    return {
        "n": n,
        "generations": gen_trace,
        "hardest_tree_invariants": hard_inv,
        "random_baseline_invariants": rand_baseline,
        "hardest_tree_edges": hard_edges,
        "heavy_verification": {
            "verified_graceful": verified,
            "steps": heavy_steps,
            "time_sec": round(dt, 3),
            "alpha_defect": alpha_defect(n, hard_edges, lab_heavy) if verified else None,
        },
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["stress", "ga", "all"], default="all")
    args = parser.parse_args()

    out_path = Path(__file__).resolve().parent.parent / "results" / "adversarial_n100.json"
    data = json.loads(out_path.read_text()) if out_path.exists() else {}

    t0 = time.time()
    if args.mode in ("stress", "all"):
        print("=== Running Structured & Random Tree Stress Test (n = 36, 50, 75, 100, 150) ===", flush=True)
        data["structured_stress_test"] = run_structured_family_stress_test(seed=2026)
        data["stress_elapsed_sec"] = round(time.time() - t0, 2)
        out_path.write_text(json.dumps(data, indent=2))
        print(f"Saved stress test results to {out_path} in {time.time()-t0:.2f}s", flush=True)

    if args.mode in ("ga", "all"):
        t1 = time.time()
        print("\n=== Running Evolutionary Adversarial Counterexample Hunter (n = 36, 50, 75, 100) ===", flush=True)
        adv = {}
        for n in (36, 50, 75, 100):
            gens = 10 if n <= 50 else 7
            pop_sz = 16 if n <= 50 else 12
            adv[f"n={n}"] = run_adversarial_evolution(n=n, pop_size=pop_sz, generations=gens, seed=77)
        data["adversarial_evolution"] = adv
        data["ga_elapsed_sec"] = round(time.time() - t1, 2)
        data["elapsed_sec"] = round(data.get("stress_elapsed_sec", 0.0) + data["ga_elapsed_sec"], 2)
        out_path.write_text(json.dumps(data, indent=2))
        print(f"\nSaved adversarial GA results to {out_path} in {time.time()-t1:.2f}s", flush=True)
