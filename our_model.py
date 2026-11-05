"""
CA-DBSCAN-RL: Curvature-Aware DBSCAN with (multi-agent) Reinforcement
Learning -- the model this project is proposing.

Four mechanisms, each targeting one specific baseline blind spot:

  1. JOINT density+curvature agent allocation (vs. AR-DBSCAN's density-only
     partitioning): points are partitioned in a 2-D [density, curvature]
     feature space, so regions that share density but differ in curvature
     (or vice versa) get their own agent.
  2. Curvature-corrected geodesic distance (vs. everyone's plain Euclidean
     distance): within each partition, neighbor queries run on shortest-path
     distances over a k-NN graph whose edges are penalized by curvature
     mismatch (on a log scale, since curvature magnitude spans orders of
     magnitude between a tight cap and a near-flat patch), so crossing a
     narrow bridge between differently-curved surfaces costs more than the
     raw Euclidean gap would suggest.
  3. Per-partition RL agent (vs. CVR-DBSCAN's one global curvature cutoff):
     a tabular Q-learning agent per partition searches a 3-D action space
     -- Eps, MinPts, AND a local curvature-threshold -- so different parts
     of the dataset can settle on different curvature cutoffs, weakly
     supervised by ARI on a small labeled subset (same protocol as the
     AR-DBSCAN baseline, for a fair comparison).
  4. Multi-scale curvature estimation: curved SURFACES (shells, disks) need
     a wide PCA neighborhood to estimate curvature stably, while curved
     CURVES (thin strands/helices) need a narrow one or cross-strand points
     wash the estimate out. Rather than hand-pick a neighborhood size per
     dataset, the model tries a small set of neighborhood scales and keeps
     whichever gives the best weakly-supervised reward -- the same
     "adapt, don't hard-code, the working scale" principle applied one
     level up.
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

from curvature import estimate_curvature, curvature_corrected_distance_matrix
from dbscan_core import dbscan_with_predicate
from rl_search import q_learning_grid_search


def _local_density(X, k=10):
    k = min(k, len(X) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dist, _ = nn.kneighbors(X)
    return 1.0 / (dist[:, 1:].mean(axis=1) + 1e-9)


def _joint_partition(X, curv, max_k=7):
    """Cluster points in joint [density, curvature] space; k chosen by
    silhouette (one agent per distinct density-curvature regime)."""
    rho = _local_density(X)
    feats = np.c_[(rho - rho.min()) / (rho.max() - rho.min() + 1e-12),
                   (curv - curv.min()) / (curv.max() - curv.min() + 1e-12)]
    best_score, best_labels = -1, np.zeros(len(X), dtype=int)
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, n_init=8, random_state=0).fit(feats)
        if len(set(km.labels_)) < 2:
            continue
        s = silhouette_score(feats, km.labels_)
        if s > best_score:
            best_score, best_labels = s, km.labels_
    if best_score < 0.22:
        return np.zeros(len(X), dtype=int)
    return best_labels


def _agent_search(D, curv_p, yp, mask, eps_grid, minpts_grid, curvthresh_grid):
    def evaluate(idx):
        eps = eps_grid[idx[0]]
        min_pts = minpts_grid[idx[1]]
        cthr = curvthresh_grid[idx[2]]
        core_mask = curv_p < cthr
        labels = dbscan_with_predicate(D, eps, min_pts, extra_core_mask=core_mask)
        if mask.sum() < 2:
            return 0.0
        return adjusted_rand_score(yp[mask], labels[mask])

    grid_shape = (len(eps_grid), len(minpts_grid), len(curvthresh_grid))
    best_idx, best_reward, _ = q_learning_grid_search(grid_shape, evaluate, episodes=30, max_steps=16)
    eps = eps_grid[best_idx[0]]
    min_pts = minpts_grid[best_idx[1]]
    cthr = curvthresh_grid[best_idx[2]]
    core_mask = curv_p < cthr
    labels = dbscan_with_predicate(D, eps, min_pts, extra_core_mask=core_mask)
    return labels, {"eps": float(eps), "min_pts": int(min_pts), "curv_thresh": float(cthr)}, best_reward


def _run_partition_agent(Xp, curv_p, yp, mask, alpha_candidates):
    """Try a small set of curvature-penalty strengths; the log penalty can
    stretch distances across orders of magnitude depending on how spread
    out curvature is in this partition, so the right alpha is itself
    partition-dependent -- pick whichever gives the best reward."""
    best = None
    for alpha in alpha_candidates:
        D = curvature_corrected_distance_matrix(Xp, curv_p, alpha=alpha,
                                                  k_graph=min(12, len(Xp) - 1))
        finite = D[np.isfinite(D)]
        finite = finite[finite > 0]
        if finite.size:
            lo, hi = np.percentile(finite, [0.5, 60])
            lo = max(lo, 1e-6)
        else:
            lo, hi = 0.05, 2.0
        eps_grid = np.geomspace(lo, hi, 10)
        minpts_grid = np.array([2, 3, 4, 5, 7, 10, 15, 20])
        minpts_grid = minpts_grid[minpts_grid < len(Xp)]
        c_lo, c_hi = np.percentile(curv_p, [5, 95])
        curvthresh_grid = np.linspace(c_lo, c_hi + 1e-6, 6)

        sub_labels, params, reward = _agent_search(D, curv_p, yp, mask, eps_grid,
                                                     minpts_grid, curvthresh_grid)
        params["alpha"] = alpha
        if best is None or reward > best[2]:
            best = (sub_labels, params, reward)
    return best  # (labels, params, reward)


def _run_once(X, y_true, label_mask_global, alpha_candidates, curv_k):
    n = len(X)
    curv, _ = estimate_curvature(X, k=curv_k)
    partitions = _joint_partition(X, curv)

    final_labels = -np.ones(n, dtype=int)
    next_id = 0
    agent_params = {}
    total_reward, n_rewarded = 0.0, 0
    for pid in np.unique(partitions):
        idx = np.where(partitions == pid)[0]
        Xp, curv_p, yp, mask = X[idx], curv[idx], y_true[idx], label_mask_global[idx]
        sub_labels, params, reward = _run_partition_agent(Xp, curv_p, yp, mask, alpha_candidates)
        params["n_pts"] = len(idx)
        params["curv_k"] = curv_k
        agent_params[int(pid)] = params
        total_reward += reward * len(idx)
        n_rewarded += len(idx)

        for lbl in np.unique(sub_labels):
            if lbl == -1:
                continue
            final_labels[idx[sub_labels == lbl]] = next_id
            next_id += 1

    avg_reward = total_reward / max(n_rewarded, 1)
    info = {"n_agents": len(np.unique(partitions)), "agent_params": agent_params, "curv_k": curv_k}
    return final_labels, info, avg_reward


def run(X, y_true=None, label_frac=0.2, alpha_candidates=(4.0, 8.0, 14.0),
        curv_k_candidates=(8, None), seed=0):
    """
    curv_k_candidates: neighborhood sizes tried for curvature estimation
    (None = paper's sqrt(N/2) rule of thumb, suited to surfaces; small
    fixed values suit thin curve-like structures). Whichever scale yields
    the best weakly-supervised reward (summed over its resulting agents,
    same ARI-on-partial-labels protocol used for every other RL choice
    here) is kept -- this is decided by the data, not hand-picked per
    dataset.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    if y_true is None:
        y_true = np.zeros(n, dtype=int)
    labeled_idx = rng.choice(n, size=max(int(label_frac * n), 5), replace=False)
    label_mask_global = np.zeros(n, dtype=bool)
    label_mask_global[labeled_idx] = True

    best = None
    for curv_k in curv_k_candidates:
        labels, info, reward = _run_once(X, y_true, label_mask_global, alpha_candidates, curv_k)
        if best is None or reward > best[2]:
            best = (labels, info, reward)
    return best[0], best[1]
