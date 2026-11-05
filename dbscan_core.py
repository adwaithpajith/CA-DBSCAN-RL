"""
A from-scratch DBSCAN engine that supports:
  - a precomputed distance matrix (Euclidean OR curvature-corrected geodesic)
  - an arbitrary extra core-point predicate (e.g. curvature gate), so we can
    implement CVR-DBSCAN's "core iff density AND curvature" rule and our own
    model's per-agent adaptive version with the same primitive.

Standard BFS-based DBSCAN (equivalent to sklearn's DBSCAN when predicate is
None), O(n^2) which is fine at our dataset sizes (<= ~4000 pts / partition).
"""
import numpy as np


def dbscan_with_predicate(dist_matrix, eps, min_pts, extra_core_mask=None):
    """
    dist_matrix: (n,n) precomputed distances (Euclidean or curvature-corrected)
    eps, min_pts: standard DBSCAN parameters
    extra_core_mask: optional bool array (n,), True where point is ALLOWED to
        be a core point on curvature grounds (paper's CVR-DBSCAN criterion).
        Non-core-eligible points can still be assigned to a cluster as border
        points, but never seed/expand one.
    Returns integer label array, -1 = noise.
    """
    n = dist_matrix.shape[0]
    neighbors = [np.where(dist_matrix[i] <= eps)[0] for i in range(n)]
    is_core = np.array([len(neighbors[i]) >= min_pts for i in range(n)])
    if extra_core_mask is not None:
        is_core = is_core & extra_core_mask

    labels = -np.ones(n, dtype=int)
    visited = np.zeros(n, dtype=bool)
    cluster_id = 0

    for i in range(n):
        if visited[i] or not is_core[i]:
            continue
        visited[i] = True
        labels[i] = cluster_id
        queue = list(neighbors[i])
        qi = 0
        while qi < len(queue):
            j = queue[qi]
            qi += 1
            if not visited[j]:
                visited[j] = True
                if is_core[j]:
                    queue.extend(neighbors[j])
            if labels[j] == -1:
                labels[j] = cluster_id
        cluster_id += 1
    return labels


def k_distance_knee_eps(dist_to_kth, ):
    """Kneedle-style knee: index of max perpendicular distance from the chord
    connecting the first and last point of the sorted k-distance curve."""
    y = np.sort(dist_to_kth)
    x = np.arange(len(y))
    x_n = (x - x.min()) / (x.max() - x.min() + 1e-12)
    y_n = (y - y.min()) / (y.max() - y.min() + 1e-12)
    # distance from each point to the line through (0,0)-(1,1)
    d = y_n - x_n
    knee_idx = int(np.argmax(d))
    return y[knee_idx]
