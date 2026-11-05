"""
CVR-DBSCAN-Avg, reimplemented from Pratama et al. 2024 ("Improvement of
DBSCAN Algorithm Involving Automatic Parameters Estimation and Curvature
Analysis in 3D Point Cloud"):

  1. k = sqrt(N/2), average k-NN distance per point -> sorted "elbow" curve
  2. min-max normalize, rotate 45 degrees, take the rotated curve's minimum
     as the elbow -> automatic Eps
  3. MinPts = mean neighbor count within Eps (Eq. 26)
  4. curvature via local PCA eigenvalue ratio (Eq. 37, same quantity as our
     curvature.estimate_curvature)
  5. core point iff N_eps(p) >= MinPts AND curvature(p) < avg_curv
     (the paper's best-performing "CVR-DBSCAN-Avg" variant) -- ONE global
     scalar threshold for the whole point cloud, no spatial adaptivity.

This is exactly the mechanism the paper describes; the only generalization
is that we apply it to arbitrary 3D point sets rather than only pipe-bin
scenes.
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist

from curvature import estimate_curvature
from dbscan_core import dbscan_with_predicate


def _auto_eps_minpts(X):
    n = X.shape[0]
    k = max(int(np.sqrt(n / 2)), 4)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dist, _ = nn.kneighbors(X)
    avg_dist = dist[:, 1:].mean(axis=1)  # Eq.14: avg distance to k neighbors
    order = np.argsort(avg_dist)
    sorted_vals = avg_dist[order]

    x = np.linspace(0, 1, n)
    y = (sorted_vals - sorted_vals.min()) / (sorted_vals.max() - sorted_vals.min() + 1e-12)
    theta = np.deg2rad(45)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    pts = np.c_[x, y] @ rot.T
    knee = int(np.argmin(pts[:, 1]))
    eps = sorted_vals[knee]

    counts = (cdist(X, X) <= eps).sum(axis=1) - 1
    min_pts = max(int(round(counts.mean())), 2)
    return eps, min_pts


def run(X):
    eps, min_pts = _auto_eps_minpts(X)
    curv, k = estimate_curvature(X)
    avg_curv = curv.mean()
    core_mask = curv < avg_curv

    D = cdist(X, X)
    labels = dbscan_with_predicate(D, eps, min_pts, extra_core_mask=core_mask)
    return labels, {"eps": eps, "min_pts": min_pts, "avg_curv": avg_curv}
