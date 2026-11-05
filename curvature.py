"""
Local curvature estimation for 3D point clouds via PCA on k-NN neighborhoods.

We use the standard "surface variation" curvature measure (Pauly et al. 2002),
which generalizes the CVR-DBSCAN paper's eigenvalue-ratio curvature to point
clouds that are not necessarily surfaces (curves, shells, mixed dimensionality):

    curvature(p) = lambda_min / (lambda_0 + lambda_1 + lambda_2)

where lambda_0 >= lambda_1 >= lambda_2 are the eigenvalues of the local
covariance matrix of p's k nearest neighbors. This is 0 for a perfectly flat
neighborhood and grows as the neighborhood bends / thickens.
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors


def estimate_curvature(X, k=None):
    """Return per-point surface-variation curvature in [0, ~0.33]."""
    n, d = X.shape
    if k is None:
        k = max(int(np.sqrt(n / 2)), 8)  # CVR-DBSCAN rule-of-thumb k = sqrt(N/2)
    k = min(k, n - 1)

    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(X)
    _, idx = nbrs.kneighbors(X)

    curv = np.zeros(n)
    for i in range(n):
        nbr_pts = X[idx[i, 1:]]  # exclude self
        centered = nbr_pts - nbr_pts.mean(axis=0)
        cov = (centered.T @ centered) / max(len(nbr_pts), 1)
        eigvals = np.linalg.eigvalsh(cov)  # ascending
        eigvals = np.clip(eigvals, 0, None)
        total = eigvals.sum()
        curv[i] = eigvals[0] / total if total > 1e-12 else 0.0
    return curv, k


def curvature_corrected_distance_matrix(X, curv, alpha=1.0, k_graph=15):
    """
    Build a sparse k-NN graph where edge weight = Euclidean distance *
    (1 + alpha * |log-curvature difference|), then return the graph's
    shortest-path (geodesic) distances. Curvature spans roughly an order of
    magnitude between a tight cap and a near-flat patch, so we penalize on a
    LOG scale (an edge between "very flat" and "very curved" points costs
    much more than the raw Euclidean gap) rather than raw linear difference,
    which is swamped by the small absolute curvature values involved.
    Points that are close in space but sit on differently-curved patches
    (e.g. tangent contact between a flat sheet and a rolled-up sheet) become
    far apart in this metric -- the ambiguity plain DBSCAN / density-only
    partitioning cannot resolve.
    """
    from sklearn.neighbors import kneighbors_graph
    from scipy.sparse.csgraph import shortest_path

    n = X.shape[0]
    k_graph = min(k_graph, n - 1)
    log_curv = np.log(curv + 1e-4)
    knn = kneighbors_graph(X, n_neighbors=k_graph, mode='distance', include_self=False)
    knn = knn.tolil()
    rows, cols = knn.nonzero()
    for r, c in zip(rows, cols):
        base = knn[r, c]
        penalty = 1.0 + alpha * abs(log_curv[r] - log_curv[c])
        knn[r, c] = base * penalty
    knn = knn.tocsr()
    D = shortest_path(knn, method='D', directed=False)
    return D
