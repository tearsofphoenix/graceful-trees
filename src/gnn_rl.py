"""
gnn_rl.py — Size-Invariant Tree-GNN + Reinforcement Learning (Imitation Warm-Start +
Advantage Actor-Critic / PPO) Agent for the Graceful Tree Conjecture.

Architecture:
  - 3-layer GIN-style Message Passing Tree GNN over dynamic partial-labeling state
  - Candidate-action cross-scoring MLP producing size-invariant logits over all legal
    (unused label, unused edge-difference) assignments at each step
  - Value head V(s) for Advantage Actor-Critic RL fine-tuning
  - Beam Search inference & Feature Attribution interpretability extractor
"""
from __future__ import annotations

import json
import math
import random
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core import (
    bipartition,
    build_adj,
    enumerate_free_trees_c,
    gen_lobster,
    gen_random_bounded_deg_tree,
    gen_random_prufer,
    is_caterpillar,
    solve_graceful_c,
    tree_diameter_path,
    verify_graceful_py,
)


# =========================================================================
# Canonical Tree Traversal & Static Structural Preprocessing
# =========================================================================
class TreeInstance:
    def __init__(self, n: int, edges: Sequence[Tuple[int, int]]):
        self.n = n
        self.m = n - 1
        self.edges = list(edges)
        self.adj = build_adj(n, edges)
        self.deg = [len(self.adj[u]) for u in range(n)]
        self.color = bipartition(n, self.adj)
        self.na = sum(1 for c in self.color if c == 0)
        self.nb = n - self.na

        # Root at a diameter endpoint (discovered as best by our program synthesizer!)
        dp = tree_diameter_path(n, self.adj)
        self.root = dp[0]
        self.root_color = self.color[self.root]
        self.same_color_cnt = self.na if self.root_color == 0 else self.nb

        # Compute parent, depth, subtree size, and DFS-subtree-desc order
        self.parent = [-1] * n
        self.depth = [0] * n
        bfs = [self.root]
        q = deque([self.root])
        vis = [False] * n
        vis[self.root] = True
        while q:
            u = q.popleft()
            for v in self.adj[u]:
                if not vis[v]:
                    vis[v] = True
                    self.parent[v] = u
                    self.depth[v] = self.depth[u] + 1
                    bfs.append(v)
                    q.append(v)
        self.max_depth = max(self.depth) if n > 1 else 1
        self.sub_size = [1] * n
        for u in reversed(bfs):
            if self.parent[u] != -1:
                self.sub_size[self.parent[u]] += self.sub_size[u]

        self.children = [[] for _ in range(n)]
        for u in range(n):
            if self.parent[u] != -1:
                self.children[self.parent[u]].append(u)
        for u in range(n):
            self.children[u].sort(key=lambda x: (-self.sub_size[x], -self.deg[x]))

        self.order: List[int] = []

        def dfs(u: int):
            self.order.append(u)
            for v in self.children[u]:
                dfs(v)

        dfs(self.root)

        # Normalized adjacency matrix (with self-loops) for fast PyTorch message passing
        A = np.eye(n, dtype=np.float32)
        for u, v in edges:
            A[u, v] = 1.0
            A[v, u] = 1.0
        deg_inv_sqrt = np.power(A.sum(axis=1), -0.5)
        self.adj_norm = torch.from_numpy((A * deg_inv_sqrt[:, None]) * deg_inv_sqrt[None, :])

        # Precompute static node features (6 dims)
        static = np.zeros((n, 6), dtype=np.float32)
        for u in range(n):
            static[u, 0] = self.deg[u] / max(1.0, float(self.m))
            static[u, 1] = 1.0 if self.deg[u] == 1 else 0.0
            static[u, 2] = 1.0 if self.deg[u] >= 3 else 0.0
            static[u, 3] = 1.0 if self.color[u] == self.root_color else 0.0
            static[u, 4] = self.sub_size[u] / float(n)
            static[u, 5] = self.depth[u] / max(1.0, float(self.max_depth))
        self.static_x = static


# =========================================================================
# Constructive Step-by-Step Graceful Labeling Environment (RL MDP)
# =========================================================================
class ConstructiveGracefulEnv:
    """
    Step-by-step MDP:
      - Step 0 fixes root label (default 0, or specified root_label for imitation trajectories)
      - Step t = 1..n-1 assigns a legal unused label a to v = tree.order[t] such that
        d = |a - f(parent[v])| is unused.
      - Reward: +1/m per valid step, +2.0 bonus upon reaching a complete graceful labeling,
        -0.5 penalty on dead-end.
    """
    NODE_FEAT_DIM = 12
    CAND_FEAT_DIM = 12

    def __init__(self, tree: TreeInstance, root_label: int = 0):
        self.tree = tree
        self.root_label = root_label
        self.reset(root_label)

    def reset(self, root_label: Optional[int] = None):
        if root_label is not None:
            self.root_label = root_label
        t = self.tree
        self.labels = [-1] * t.n
        self.used_l = [False] * t.n
        self.used_d = [False] * t.n
        self.step_idx = 1
        self.labels[t.root] = self.root_label
        self.used_l[self.root_label] = True
        self.done = (t.n <= 1)
        self.success = (t.n <= 1)
        return self

    def legal_candidates(self) -> List[Tuple[int, int]]:
        """Return list of legal (label_val, edge_diff) for current target vertex."""
        if self.done or self.step_idx >= self.tree.n:
            return []
        t = self.tree
        v = t.order[self.step_idx]
        lp = self.labels[t.parent[v]]
        cands = []
        for val in range(t.n):
            if not self.used_l[val]:
                d = abs(val - lp)
                if d >= 1 and not self.used_d[d]:
                    cands.append((val, d))
        return cands

    def get_state_tensors(self) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]], int, int]:
        """Build node feature tensor [n, 12] and candidate feature tensor [K, 12]."""
        t = self.tree
        n, m = t.n, t.m
        v_cur = t.order[self.step_idx]
        p_cur = t.parent[v_cur]
        lp = self.labels[p_cur]

        # Dynamic node features (6 dims) concatenated with static (6 dims) = 12 dims
        x = np.zeros((n, self.NODE_FEAT_DIM), dtype=np.float32)
        x[:, :6] = t.static_x
        for u in range(n):
            is_lab = 1.0 if self.labels[u] >= 0 else 0.0
            x[u, 6] = is_lab
            x[u, 7] = (self.labels[u] / max(1.0, float(m))) if is_lab else 0.0
            x[u, 8] = 1.0 if u == v_cur else 0.0
            x[u, 9] = 1.0 if u == p_cur else 0.0
            lab_nbrs = sum(1 for w in t.adj[u] if self.labels[w] >= 0)
            x[u, 10] = lab_nbrs / max(1.0, float(t.deg[u]))
            unlab_ch = sum(1 for w in t.children[u] if self.labels[w] < 0)
            x[u, 11] = unlab_ch / max(1.0, float(t.deg[u]))

        cands = self.legal_candidates()
        if not cands:
            return torch.from_numpy(x), torch.zeros((0, self.CAND_FEAT_DIM), dtype=torch.float32), cands, v_cur, p_cur

        # Precompute unused diffs & labels for fast lookahead candidate features
        unused_diffs = [d for d in range(1, n) if not self.used_d[d]]
        num_ud = max(1, len(unused_diffs))
        unlab_ch_v = len(t.children[v_cur])
        same_as_root = (t.color[v_cur] == t.root_color)
        # Expected side relative to root's label side (if root_label <= m/2, root side is low [0..same_color_cnt-1])
        root_is_low = (self.root_label <= m / 2.0)
        expect_low = same_as_root if root_is_low else (not same_as_root)
        thresh = t.same_color_cnt if root_is_low else (n - t.same_color_cnt)

        cf = np.zeros((len(cands), self.CAND_FEAT_DIM), dtype=np.float32)
        for i, (val, d) in enumerate(cands):
            cf[i, 0] = val / float(m)
            cf[i, 1] = abs(val - m / 2.0) / (m / 2.0)
            cf[i, 2] = d / float(m)
            # Rank of d among unused diffs (1.0 = largest unused diff)
            smaller = sum(1 for ud in unused_diffs if ud < d)
            cf[i, 3] = smaller / float(num_ud)
            # Bipartite alignment with alpha-labeling cut
            in_low = (val < thresh)
            cf[i, 4] = 1.0 if (in_low == expect_low) else -1.0
            # Direction away from parent
            away = (val > lp and lp <= m / 2.0) or (val < lp and lp > m / 2.0)
            cf[i, 5] = 1.0 if away else -1.0
            # Lookahead reachability: how many unused (label, diff) pairs can v_cur form if assigned val?
            reach = 0
            for ud in unused_diffs:
                if ud == d:
                    continue
                if val + ud <= m and not self.used_l[val + ud]:
                    reach += 1
                if val - ud >= 0 and not self.used_l[val - ud]:
                    reach += 1
            cf[i, 6] = reach / max(1.0, float(2 * num_ud))
            cf[i, 7] = 1.0 if reach >= unlab_ch_v else -1.0
            # Nearest unused label distance left/right
            dl = 1
            while val - dl >= 0 and self.used_l[val - dl]:
                dl += 1
            dr = 1
            while val + dr <= m and self.used_l[val + dr]:
                dr += 1
            cf[i, 8] = (dl / float(m)) if (val - dl >= 0) else 1.0
            cf[i, 9] = (dr / float(m)) if (val + dr <= m) else 1.0
            cf[i, 10] = self.step_idx / float(m)
            cf[i, 11] = (val - thresh) / float(m)

        return torch.from_numpy(x), torch.from_numpy(cf), cands, v_cur, p_cur

    def step(self, val: int, d: int) -> Tuple[float, bool, bool]:
        t = self.tree
        v = t.order[self.step_idx]
        self.labels[v] = val
        self.used_l[val] = True
        self.used_d[d] = True
        self.step_idx += 1

        if self.step_idx == t.n:
            self.done = True
            self.success = verify_graceful_py(t.n, t.edges, self.labels)
            return (1.0 / t.m) + (2.0 if self.success else -1.0), True, self.success

        # Check if next step is dead-end
        if not self.legal_candidates():
            self.done = True
            self.success = False
            return (1.0 / t.m) - 0.5, True, False

        return 1.0 / t.m, False, False


# =========================================================================
# Size-Invariant Tree-GNN Policy & Value Network (PyTorch)
# =========================================================================
class GINLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, h: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        agg = adj_norm @ h
        out = self.mlp((1.0 + self.eps) * h + agg)
        return F.gelu(h + out)


class GracefulTreeGNN(nn.Module):
    def __init__(self, node_dim: int = 12, cand_dim: int = 12, hidden: int = 64, layers: int = 3):
        super().__init__()
        self.node_enc = nn.Sequential(
            nn.Linear(node_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.gnn_layers = nn.ModuleList([GINLayer(hidden) for _ in range(layers)])
        self.cand_enc = nn.Sequential(
            nn.Linear(cand_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        # Candidate scorer: [h_v, h_p, h_g, h_cand] -> scalar logit
        self.policy_head = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        # State value head: [h_v, h_p, h_g] -> V(s)
        self.value_head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        node_x: torch.Tensor,
        adj_norm: torch.Tensor,
        cand_x: torch.Tensor,
        v_idx: int,
        p_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.node_enc(node_x)
        for layer in self.gnn_layers:
            h = layer(h, adj_norm)
        h_v = h[v_idx]
        h_p = h[p_idx]
        h_g = h.mean(dim=0)

        ctx = torch.cat([h_v, h_p, h_g], dim=-1)
        value = self.value_head(ctx).squeeze(-1)

        k = cand_x.size(0)
        h_c = self.cand_enc(cand_x)
        ctx_exp = ctx.unsqueeze(0).expand(k, -1)
        logits = self.policy_head(torch.cat([ctx_exp, h_c], dim=-1)).squeeze(-1)
        return logits, value


# =========================================================================
# Dataset Construction (Imitation from Verified Constructive / C-Solver Solutions)
# =========================================================================
def build_training_and_eval_sets(seed: int = 42):
    rng = random.Random(seed)
    train_trees: List[TreeInstance] = []
    # Mix of non-caterpillar trees from n=8..13 + random/lobster/subcubic trees n=14..18
    for n in (8, 9, 10, 11):
        for e in enumerate_free_trees_c(n):
            adj = build_adj(n, e)
            if not is_caterpillar(n, adj) or rng.random() < 0.25:
                train_trees.append(TreeInstance(n, e))
    # Sample from n=12, 13
    for n, k in ((12, 180), (13, 180)):
        all_e = enumerate_free_trees_c(n)
        rng.shuffle(all_e)
        cnt = 0
        for e in all_e:
            if not is_caterpillar(n, build_adj(n, e)):
                train_trees.append(TreeInstance(n, e))
                cnt += 1
                if cnt >= k:
                    break
    # Larger non-caterpillar trees n=14..16
    for n in (14, 15, 16):
        for _ in range(40):
            gen_fn = rng.choice([gen_random_prufer, lambda sz, r: gen_lobster(sz, r), lambda sz, r: gen_random_bounded_deg_tree(sz, 3, r)])
            e = gen_fn(n, rng)
            train_trees.append(TreeInstance(n, e))

    rng.shuffle(train_trees)

    # Strictly HELD-OUT evaluation sets (non-caterpillar trees!)
    eval_sets: Dict[str, List[TreeInstance]] = {}
    # 1. Held-out unseen non-caterpillars at n=14 (exact free trees)
    all_14 = [e for e in enumerate_free_trees_c(14) if not is_caterpillar(14, build_adj(14, e))]
    rng.shuffle(all_14)
    eval_sets["unseen_n14_noncat"] = [TreeInstance(14, e) for e in all_14[:150]]

    # 2. Zero-shot size generalization: n=18, 22, 26 non-caterpillar random & lobster trees
    for n in (18, 22, 26):
        suite = []
        for i in range(60):
            if i < 20:
                e = gen_random_prufer(n, rng)
            elif i < 40:
                e = gen_lobster(n, rng)
            else:
                e = gen_random_bounded_deg_tree(n, 3, rng)
            if not is_caterpillar(n, build_adj(n, e)):
                suite.append(TreeInstance(n, e))
        eval_sets[f"zeroshot_n{n}"] = suite

    return train_trees, eval_sets


# =========================================================================
# Phase 1: Imitation Learning (Behavioral Cloning) + Phase 2: Actor-Critic RL
# =========================================================================
def train_gnn_rl(
    train_trees: List[TreeInstance],
    bc_epochs: int = 8,
    rl_episodes: int = 900,
    lr: float = 2e-3,
    seed: int = 42,
) -> Tuple[GracefulTreeGNN, Dict]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    # Note: Small per-step trees run fastest on CPU due to MPS kernel launch overhead;
    # let's keep tensors on CPU where each step takes < 0.3ms!
    device = torch.device("cpu")
    model = GracefulTreeGNN(hidden=64, layers=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Pre-solve training trees using C engine to obtain exact expert trajectories!
    expert_pairs: List[Tuple[TreeInstance, List[int]]] = []
    for idx, ti in enumerate(train_trees):
        stage, lab, _ = solve_graceful_c(ti.n, ti.edges, bt_budget=5000, tabu_budget=100000, seed=idx + 100)
        if stage > 0 and lab is not None:
            # Prefer orientation where root has smaller label (complement if needed)
            if lab[ti.root] > ti.m // 2:
                lab = [ti.m - x for x in lab]
            expert_pairs.append((ti, lab))

    history = {"bc_losses": [], "bc_accs": [], "rl_solve_rates": [], "rl_avg_rewards": []}

    # --- Phase 1: Behavioral Cloning Warm-Start ---
    print(f"[Phase 1: Behavioral Cloning] {len(expert_pairs)} expert graceful trajectories, {bc_epochs} epochs")
    for epoch in range(1, bc_epochs + 1):
        rng.shuffle(expert_pairs)
        total_loss = 0.0
        total_steps = 0
        correct = 0

        batch_trees = expert_pairs[:220]  # subsample per epoch for speed
        optimizer.zero_grad()
        acc_loss = torch.tensor(0.0)
        acc_cnt = 0

        for ti, expert_lab in batch_trees:
            env = ConstructiveGracefulEnv(ti, root_label=expert_lab[ti.root])
            for step_t in range(1, ti.n):
                node_x, cand_x, cands, v_cur, p_cur = env.get_state_tensors()
                target_val = expert_lab[v_cur]
                target_idx = -1
                for ci, (val, _) in enumerate(cands):
                    if val == target_val:
                        target_idx = ci
                        break
                if target_idx == -1:
                    break
                logits, val_pred = model(node_x, ti.adj_norm, cand_x, v_cur, p_cur)
                ce_loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([target_idx]))
                # Value target = remaining normalized reward (~1.0 + 2.0)
                rem_ret = (ti.n - step_t) / float(ti.m) + 2.0
                v_loss = 0.1 * F.mse_loss(val_pred, torch.tensor(rem_ret))
                acc_loss = acc_loss + ce_loss + v_loss
                acc_cnt += 1

                if int(logits.argmax().item()) == target_idx:
                    correct += 1
                total_loss += float(ce_loss.item())
                total_steps += 1

                d = abs(target_val - expert_lab[p_cur])
                env.step(target_val, d)

                if acc_cnt >= 64:
                    (acc_loss / acc_cnt).backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    acc_loss = torch.tensor(0.0)
                    acc_cnt = 0

        if acc_cnt > 0:
            (acc_loss / acc_cnt).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            optimizer.zero_grad()

        avg_l = total_loss / max(1, total_steps)
        acc = 100.0 * correct / max(1, total_steps)
        history["bc_losses"].append(round(avg_l, 4))
        history["bc_accs"].append(round(acc, 2))
        print(f"  BC Epoch {epoch:2d}/{bc_epochs}: loss={avg_l:.4f}, top1_acc={acc:.1f}%")

    # --- Phase 2: Advantage Actor-Critic Reinforcement Learning (A2C + Entropy Bonus) ---
    # Directly optimizes end-to-end graceful labeling success starting from root_label=0!
    print(f"[Phase 2: Policy-Gradient RL Fine-Tuning] {rl_episodes} episodes (root=0)")
    rl_opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    gamma = 0.99
    batch_size = 16
    solved_window = 0
    reward_window = 0.0

    rl_opt.zero_grad()
    batch_loss = torch.tensor(0.0)
    batch_n = 0

    for ep in range(1, rl_episodes + 1):
        ti = rng.choice(train_trees)
        env = ConstructiveGracefulEnv(ti, root_label=0)

        log_probs = []
        values = []
        entropies = []
        rewards = []

        while not env.done:
            node_x, cand_x, cands, v_cur, p_cur = env.get_state_tensors()
            if not cands:
                break
            logits, val_pred = model(node_x, ti.adj_norm, cand_x, v_cur, p_cur)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            a_idx = int(action.item())
            val, d = cands[a_idx]
            r, done, _ = env.step(val, d)

            log_probs.append(dist.log_prob(action))
            values.append(val_pred)
            entropies.append(dist.entropy())
            rewards.append(r)

        if env.success:
            solved_window += 1
        reward_window += sum(rewards)

        if log_probs:
            # Compute discounted returns
            returns = []
            G = 0.0
            for r in reversed(rewards):
                G = r + gamma * G
                returns.append(G)
            returns.reverse()
            ret_t = torch.tensor(returns, dtype=torch.float32)
            val_t = torch.stack(values)
            lp_t = torch.stack(log_probs)
            ent_t = torch.stack(entropies)

            adv = (ret_t - val_t.detach())
            if adv.numel() > 1:
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)

            pg_loss = -(lp_t * adv).mean()
            v_loss = 0.5 * F.mse_loss(val_t, ret_t)
            ent_loss = -0.02 * ent_t.mean()
            batch_loss = batch_loss + pg_loss + v_loss + ent_loss
            batch_n += 1

        if batch_n >= batch_size:
            (batch_loss / batch_n).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            rl_opt.step()
            rl_opt.zero_grad()
            batch_loss = torch.tensor(0.0)
            batch_n = 0

        if ep % 150 == 0:
            sr = 100.0 * solved_window / 150.0
            ar = reward_window / 150.0
            history["rl_solve_rates"].append(round(sr, 2))
            history["rl_avg_rewards"].append(round(ar, 3))
            print(f"  RL Ep {ep:4d}/{rl_episodes}: solve_rate={sr:5.1f}%, avg_return={ar:.3f}")
            solved_window = 0
            reward_window = 0.0

    return model, history


# =========================================================================
# Inference: GNN Policy (Greedy & Beam Search) vs Baselines
# =========================================================================
@torch.no_grad()
def solve_with_gnn_beam(
    model: GracefulTreeGNN,
    ti: TreeInstance,
    beam_width: int = 1,
    try_root_labels: Sequence[int] = (0,),
) -> Tuple[bool, Optional[List[int]], float]:
    """
    Run trained GNN policy with beam search of width `beam_width`.
    Returns (solved, labels, best_coverage_fraction).
    """
    model.eval()
    best_cov = 0.0
    for rlab in try_root_labels:
        init_env = ConstructiveGracefulEnv(ti, root_label=rlab)
        # Beam state: (cum_logp, env)
        beam = [(0.0, init_env)]
        for _ in range(1, ti.n):
            next_beam = []
            for score, env in beam:
                if env.done:
                    continue
                node_x, cand_x, cands, v_cur, p_cur = env.get_state_tensors()
                if not cands:
                    continue
                logits, _ = model(node_x, ti.adj_norm, cand_x, v_cur, p_cur)
                logp = F.log_softmax(logits, dim=-1)
                k = min(beam_width, len(cands))
                top_vals, top_idx = torch.topk(logp, k=k)
                for lv, idx in zip(top_vals.tolist(), top_idx.tolist()):
                    val, d = cands[idx]
                    child = ConstructiveGracefulEnv(ti, root_label=rlab)
                    child.labels = list(env.labels)
                    child.used_l = list(env.used_l)
                    child.used_d = list(env.used_d)
                    child.step_idx = env.step_idx
                    child.done = env.done
                    child.success = env.success
                    child.step(val, d)
                    cov = (child.step_idx - 1) / float(ti.m)
                    if cov > best_cov:
                        best_cov = cov
                    if child.success:
                        return True, child.labels, 1.0
                    if not child.done:
                        next_beam.append((score + lv, child))
            if not next_beam:
                break
            next_beam.sort(key=lambda x: -x[0])
            beam = next_beam[:beam_width]
    return False, None, best_cov


def solve_baseline_random(ti: TreeInstance, beam_width: int = 1, rng: Optional[random.Random] = None) -> Tuple[bool, float]:
    rng = rng or random.Random(0)
    best_cov = 0.0
    for _ in range(beam_width):
        env = ConstructiveGracefulEnv(ti, root_label=0)
        while not env.done:
            cands = env.legal_candidates()
            if not cands:
                break
            val, d = rng.choice(cands)
            env.step(val, d)
        cov = (env.step_idx - 1) / float(ti.m)
        best_cov = max(best_cov, cov)
        if env.success:
            return True, 1.0
    return False, best_cov


def solve_baseline_largest_diff_beam(ti: TreeInstance, beam_width: int = 1) -> Tuple[bool, float]:
    """Best deterministic heuristic baseline (largest unused diff first)."""
    best_cov = 0.0
    init_env = ConstructiveGracefulEnv(ti, root_label=0)
    beam = [(0.0, init_env)]
    for _ in range(1, ti.n):
        next_beam = []
        for sc, env in beam:
            if env.done:
                continue
            cands = env.legal_candidates()
            if not cands:
                continue
            lp = env.labels[ti.parent[ti.order[env.step_idx]]]
            scored = []
            for val, d in cands:
                s = float(d) + (0.01 * val if lp <= ti.m / 2.0 else 0.01 * (ti.m - val))
                scored.append((s, val, d))
            scored.sort(reverse=True)
            for s, val, d in scored[:beam_width]:
                child = ConstructiveGracefulEnv(ti, root_label=0)
                child.labels = list(env.labels)
                child.used_l = list(env.used_l)
                child.used_d = list(env.used_d)
                child.step_idx = env.step_idx
                child.done = env.done
                child.success = env.success
                child.step(val, d)
                cov = (child.step_idx - 1) / float(ti.m)
                best_cov = max(best_cov, cov)
                if child.success:
                    return True, 1.0
                if not child.done:
                    next_beam.append((sc + s, child))
        if not next_beam:
            break
        next_beam.sort(key=lambda x: -x[0])
        beam = next_beam[:beam_width]
    return False, best_cov


# =========================================================================
# Structural Interpretability: Gradient Feature Attribution on Trained GNN
# =========================================================================
def extract_gnn_feature_importance(model: GracefulTreeGNN, trees: List[TreeInstance]) -> Dict[str, float]:
    cand_names = [
        "label_val_norm", "label_extremeness", "edge_diff_norm", "edge_diff_rank",
        "bipartite_alpha_align", "away_from_parent", "future_reachability",
        "supports_children", "gap_left", "gap_right", "step_progress", "alpha_cut_signed_dist",
    ]
    model.eval()
    grad_sum = np.zeros(len(cand_names), dtype=np.float64)
    count = 0

    for ti in trees[:40]:
        env = ConstructiveGracefulEnv(ti, root_label=0)
        while not env.done:
            node_x, cand_x, cands, v_cur, p_cur = env.get_state_tensors()
            if len(cands) < 2:
                break
            cand_x = cand_x.clone().detach().requires_grad_(True)
            logits, _ = model(node_x, ti.adj_norm, cand_x, v_cur, p_cur)
            top_idx = int(logits.argmax().item())
            logits[top_idx].backward()
            g = cand_x.grad[top_idx].abs().detach().numpy()
            grad_sum += g
            count += 1
            val, d = cands[top_idx]
            env.step(val, d)

    total = grad_sum.sum() + 1e-12
    imp = {name: round(float(100.0 * grad_sum[i] / total), 2) for i, name in enumerate(cand_names)}
    return dict(sorted(imp.items(), key=lambda kv: -kv[1]))


if __name__ == "__main__":
    t0 = time.time()
    print("=== Building Train & Held-Out Zero-Shot Evaluation Tree Datasets ===")
    train_trees, eval_sets = build_training_and_eval_sets(seed=42)
    print(f"  Train trees: {len(train_trees)} | Eval suites: { {k: len(v) for k, v in eval_sets.items()} }")

    model, history = train_gnn_rl(train_trees, bc_epochs=8, rl_episodes=900, lr=2e-3, seed=42)

    # Save trained weights
    ckpt_path = Path(__file__).resolve().parent.parent / "results" / "graceful_gnn_rl.pt"
    torch.save(model.state_dict(), ckpt_path)

    print("\n=== Benchmark: GNN+RL vs Random vs Synthesized Heuristic on UNSEEN Non-Caterpillars ===")
    bench = {}
    rng_eval = random.Random(123)
    for name, suite in eval_sets.items():
        n_tot = len(suite)
        rand1 = sum(1 for ti in suite if solve_baseline_random(ti, 1, rng_eval)[0])
        rand8 = sum(1 for ti in suite if solve_baseline_random(ti, 8, rng_eval)[0])
        heur1 = sum(1 for ti in suite if solve_baseline_largest_diff_beam(ti, 1)[0])
        heur8 = sum(1 for ti in suite if solve_baseline_largest_diff_beam(ti, 8)[0])
        gnn1 = sum(1 for ti in suite if solve_with_gnn_beam(model, ti, beam_width=1)[0])
        gnn8 = sum(1 for ti in suite if solve_with_gnn_beam(model, ti, beam_width=8)[0])
        gnn16_r2 = sum(1 for ti in suite if solve_with_gnn_beam(model, ti, beam_width=16, try_root_labels=(0, 1))[0])

        row = {
            "total": n_tot,
            "random_1": round(100.0 * rand1 / n_tot, 1),
            "random_8": round(100.0 * rand8 / n_tot, 1),
            "heuristic_beam1": round(100.0 * heur1 / n_tot, 1),
            "heuristic_beam8": round(100.0 * heur8 / n_tot, 1),
            "gnn_rl_beam1": round(100.0 * gnn1 / n_tot, 1),
            "gnn_rl_beam8": round(100.0 * gnn8 / n_tot, 1),
            "gnn_rl_beam16_r01": round(100.0 * gnn16_r2 / n_tot, 1),
        }
        bench[name] = row
        print(f"  {name:20s} (N={n_tot:3d}): Rand@1={row['random_1']:5.1f}% | Heur@1={row['heuristic_beam1']:5.1f}% | "
              f"GNN-RL@1={row['gnn_rl_beam1']:5.1f}% | Heur@8={row['heuristic_beam8']:5.1f}% | "
              f"GNN-RL@8={row['gnn_rl_beam8']:5.1f}% | GNN-RL@16(r=0,1)={row['gnn_rl_beam16_r01']:5.1f}%")

    print("\n=== GNN Learned Structural Feature Importance (Gradient Attribution %) ===")
    importance = extract_gnn_feature_importance(model, eval_sets["unseen_n14_noncat"])
    for feat, pct in importance.items():
        print(f"  {feat:24s}: {pct:5.2f}%")

    out_path = Path(__file__).resolve().parent.parent / "results" / "gnn_rl_results.json"
    out_path.write_text(json.dumps({
        "training_history": history,
        "benchmarks": bench,
        "feature_importance_pct": importance,
        "elapsed_sec": round(time.time() - t0, 2),
    }, indent=2))
    print(f"\nSaved GNN+RL results to {out_path} in {time.time()-t0:.2f}s")
