"""
Generic tabular Q-learning parameter search over a discretized N-dimensional
grid. Mirrors the MDP formulation DRL-DBSCAN / AR-DBSCAN use for their
per-agent parameter search (state = current grid position, action = move
+/-1 along one dimension or STOP, reward = a weakly-supervised external
clustering index evaluated after taking the action), but with tabular
Q-learning as the (much cheaper, still genuinely RL) policy optimizer
instead of the paper's Actor-Critic/TD3 network. This keeps the
"agent learns to navigate the parameter space via RL" mechanism intact
while being fast enough to run per-partition, per-dataset in this sandbox.
"""
import numpy as np
import itertools


def q_learning_grid_search(grid_shape, evaluate_fn, episodes=35, max_steps=14,
                            alpha=0.5, gamma=0.6, eps_greedy=0.25, seed=0):
    """
    grid_shape: tuple of ints, size of each discretized parameter dimension
    evaluate_fn: callable(index_tuple) -> scalar reward for landing on that
                 grid cell (higher is better)
    Returns: (best_index_tuple, best_reward, reward_cache dict)
    """
    rng = np.random.default_rng(seed)
    ndim = len(grid_shape)
    n_actions = 2 * ndim + 1  # +1/-1 per dim, plus STOP
    Q = {}
    reward_cache = {}

    def get_reward(idx):
        if idx not in reward_cache:
            reward_cache[idx] = evaluate_fn(idx)
        return reward_cache[idx]

    def clip(idx):
        return tuple(int(np.clip(v, 0, grid_shape[d] - 1)) for d, v in enumerate(idx))

    def step(idx, a):
        if a == n_actions - 1:
            return idx, True  # STOP
        dim, direction = divmod(a, 2)
        delta = 1 if direction == 0 else -1
        new_idx = list(idx)
        new_idx[dim] += delta
        return clip(tuple(new_idx)), False

    best_idx, best_reward = None, -np.inf
    start = tuple(g // 2 for g in grid_shape)  # start at midpoint, like the paper's start point

    for ep in range(episodes):
        idx = start
        for t in range(max_steps):
            if idx not in Q:
                Q[idx] = np.zeros(n_actions)
            if rng.random() < eps_greedy:
                a = rng.integers(n_actions)
            else:
                a = int(np.argmax(Q[idx]))
            new_idx, done = step(idx, a)
            r = get_reward(new_idx)
            if new_idx not in Q:
                Q[new_idx] = np.zeros(n_actions)
            Q[idx][a] += alpha * (r + gamma * np.max(Q[new_idx]) - Q[idx][a])
            if r > best_reward:
                best_reward, best_idx = r, new_idx
            idx = new_idx
            if done:
                break

    if best_idx is None:
        best_idx = start
        best_reward = get_reward(start)
    return best_idx, best_reward, reward_cache
