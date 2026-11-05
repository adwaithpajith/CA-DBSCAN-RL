"""
Plain DBSCAN, single global (Eps, MinPts), chosen automatically (no peeking
at labels): MinPts = 2*d (Sander et al. 1998 rule of thumb), Eps = knee of
the sorted k-distance curve for k=MinPts. Represents "no manual tuning"
classic DBSCAN as used as a baseline throughout the literature.
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN


def run(X):
    d = X.shape[1]
    min_pts = 2 * d
    nn = NearestNeighbors(n_neighbors=min_pts + 1).fit(X)
    dist, _ = nn.kneighbors(X)
    kth = np.sort(dist[:, -1])
    x = np.linspace(0, 1, len(kth))
    y = (kth - kth.min()) / (kth.max() - kth.min() + 1e-12)
    a = np.array([x[0], y[0]]); b = np.array([x[-1], y[-1]])
    ab = b - a
    ab_len = np.linalg.norm(ab) + 1e-12
    ap = np.c_[x, y] - a[None, :]
    perp = np.abs(ap[:, 0] * ab[1] - ap[:, 1] * ab[0]) / ab_len
    knee_idx = int(np.argmax(perp))
    eps = kth[knee_idx]
    labels = DBSCAN(eps=eps, min_samples=min_pts).fit_predict(X)
    return labels, {"eps": eps, "min_pts": min_pts}
