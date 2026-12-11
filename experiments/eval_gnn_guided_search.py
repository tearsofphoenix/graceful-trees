"""
experiments/eval_gnn_guided_search.py — Evaluates our trained Tree-GNN + RL policy
inside an AlphaZero-style Neural-Guided Backtracking Search (strictly capped node
budgets: 50, 200, 500 nodes) vs Random-Order and Heuristic-Order Backtracking on
unseen non-caterpillar trees (n=14, 18, 22).
"""
from __future__ import annotations

import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from core import verify_graceful_py
from gnn_rl import (
    ConstructiveGracefulEnv,
    GracefulTreeGNN,
    TreeInstance,
    build_training_and_eval_sets,
)


@torch.no_grad()
def guided_backtrack(
    ti: TreeInstance,
    mode: str,
    max_nodes: int,
    model: Optional[GracefulTreeGNN] = None,
    rng: Optional[random.Random] = None,
) -> Tuple[bool, int]:
    """
    Backtracking search with fixed node budget `max_nodes`, ordering legal candidates
    by:
      - 'random': uniform random permutation
      - 'heuristic': largest unused edge difference first
      - 'gnn': trained GracefulTreeGNN policy logits!
    Returns (solved, nodes_visited).
    """
    env = ConstructiveGracefulEnv(ti, root_label=0)
    nodes = [0]

    def dfs() -> bool:
        if env.step_idx == ti.n:
            return verify_graceful_py(ti.n, ti.edges, env.labels)
        nodes[0] += 1
        if nodes[0] > max_nodes:
            return False

        if mode == "gnn":
            node_x, cand_x, cands, v_cur, p_cur = env.get_state_tensors()
            if not cands:
                return False
            logits, _ = model(node_x, ti.adj_norm, cand_x, v_cur, p_cur)
            order_idx = torch.argsort(logits, descending=True).tolist()
            ordered = [cands[i] for i in order_idx]
        else:
            cands = env.legal_candidates()
            if not cands:
                return False
            if mode == "random":
                ordered = list(cands)
                rng.shuffle(ordered)
            else:  # heuristic
                lp = env.labels[ti.parent[ti.order[env.step_idx]]]
                ordered = sorted(
                    cands,
                    key=lambda x: -(x[1] + (0.01 * x[0] if lp <= ti.m / 2.0 else 0.01 * (ti.m - x[0]))),
                )

        v = ti.order[env.step_idx]
        for val, d in ordered:
            env.labels[v] = val
            env.used_l[val] = True
            env.used_d[d] = True
            env.step_idx += 1
            if dfs():
                return True
            env.step_idx -= 1
            env.used_d[d] = False
            env.used_l[val] = False
            env.labels[v] = -1
            if nodes[0] > max_nodes:
                return False
        return False

    ok = dfs()
    return ok, nodes[0]


def main():
    t0 = time.time()
    _, eval_sets = build_training_and_eval_sets(seed=42)
    model = GracefulTreeGNN(hidden=64, layers=3)
    ckpt = ROOT / "results" / "graceful_gnn_rl.pt"
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()

    rng = random.Random(2026)
    results = {}
    print("=== Neural-Guided Backtracking Search vs Heuristic & Random (Fixed Node Budget) ===")
    for suite_name, n_eval, budget in (
        ("unseen_n14_noncat", 100, 150),
        ("zeroshot_n18", 58, 250),
        ("zeroshot_n22", 50, 300),
    ):
        suite = eval_sets[suite_name][:n_eval]
        row = {"count": len(suite), "node_budget": budget}
        for mode in ("random", "heuristic", "gnn"):
            solved = 0
            nodes_list = []
            for ti in suite:
                ok, nd = guided_backtrack(ti, mode, max_nodes=budget, model=model, rng=rng)
                if ok:
                    solved += 1
                nodes_list.append(nd)
            row[mode] = {
                "solved": solved,
                "solve_pct": round(100.0 * solved / len(suite), 1),
                "avg_nodes": round(statistics.mean(nodes_list), 1),
            }
        results[suite_name] = row
        print(
            f"  {suite_name:18s} (B={budget:3d}): "
            f"Rand={row['random']['solve_pct']:5.1f}% (avg {row['random']['avg_nodes']:5.1f} nd) | "
            f"Heur={row['heuristic']['solve_pct']:5.1f}% (avg {row['heuristic']['avg_nodes']:5.1f} nd) | "
            f"GNN-RL={row['gnn']['solve_pct']:5.1f}% (avg {row['gnn']['avg_nodes']:5.1f} nd)"
        )

    out_path = ROOT / "results" / "gnn_guided_search.json"
    out_path.write_text(json.dumps({"results": results, "elapsed_sec": round(time.time() - t0, 2)}, indent=2))
    print(f"Saved to {out_path} in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
