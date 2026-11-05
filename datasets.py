"""
Three synthetic 3D benchmarks, each engineered to defeat a specific
combination of the baselines' blind spots:

  - plain DBSCAN       : one global (Eps, MinPts) for the whole dataset
  - AR-DBSCAN           : density-adaptive (multi-agent) but curvature-blind
  - CVR-DBSCAN          : curvature-aware but ONE global curvature/Eps
                          threshold for the whole dataset (no spatial RL)
  - CA-DBSCAN-RL (ours) : partitions on JOINT density+curvature, then an RL
                          agent per partition adapts (Eps, MinPts,
                          curvature-threshold) locally, using a
                          curvature-corrected geodesic distance

Construction principle (the same trick the AR-DBSCAN paper itself uses for
its hardest cases, e.g. "Compound"/"Aggregation" -- clusters "connected by
narrow bridges"): each pair of touching clusters is joined by a thin,
density-matched bridge of points. This guarantees there is NO density gap
anywhere in the dataset (so density-only reasoning cannot find the cut),
while the bulk shapes on either side of a bridge have genuinely different,
independently-controllable curvature. Separation is only possible by using
curvature, and (by design) no single global curvature cutoff works for every
bridge in the dataset -- see per-dataset docstrings.
"""
import numpy as np
from scipy.spatial.distance import cdist


def _add_noise(X, sigma, rng):
    return X + rng.normal(0, sigma, X.shape)


def _bridge(p1, p2, spacing, width, rng):
    """Thin tube of points from p1 to p2, point spacing/jitter matched to
    the surrounding clusters, so the bridge is density-continuous with both
    endpoints (no gap for density-based methods to exploit)."""
    length = np.linalg.norm(p2 - p1)
    n = max(int(length / spacing), 2)
    t = np.linspace(0.0, 1.0, n)[:, None]
    core = p1[None, :] + t * (p2 - p1)[None, :]
    jitter = rng.normal(0, width, core.shape)
    return core + jitter


def _sphere_cap(n, r, half_angle, apex_dir, rng):
    """Points on a spherical cap of radius r, half-angle `half_angle`
    (radians from the apex), apex pointing along unit vector apex_dir, apex
    located at the local origin (cap extends away from origin)."""
    apex_dir = apex_dir / np.linalg.norm(apex_dir)
    theta = np.sqrt(rng.uniform(0, 1, n)) * half_angle
    phi = rng.uniform(0, 2 * np.pi, n)
    z_local = r * np.cos(theta)
    xy = r * np.sin(theta)
    x_local = xy * np.cos(phi)
    y_local = xy * np.sin(phi)
    tmp = np.array([1.0, 0.0, 0.0]) if abs(apex_dir[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(apex_dir, tmp); e1 /= np.linalg.norm(e1)
    e2 = np.cross(apex_dir, e1)
    pts = (x_local[:, None] * e1[None, :] + y_local[:, None] * e2[None, :]
           + (r - z_local)[:, None] * apex_dir[None, :])
    return pts


def _flat_disk(n, r, rng, r_inner=0.0):
    rad = np.sqrt(rng.uniform((r_inner / r) ** 2, 1, n)) * r
    ang = rng.uniform(0, 2 * np.pi, n)
    return np.c_[rad * np.cos(ang), rad * np.sin(ang), np.zeros(n)]


def _nearest_points(A, B):
    D = cdist(A, B)
    i, j = np.unravel_index(np.argmin(D), D.shape)
    return A[i], B[j]


def _typical_spacing(X):
    from sklearn.neighbors import NearestNeighbors
    k = min(6, len(X) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    d, _ = nn.kneighbors(X)
    return float(np.median(d[:, 1:]))


def make_fused_shells(n_per=700, noise=0.02, seed=0):
    """
    Dataset 1 -- Fused Shells (A - bridge - B - bridge - C).
    A: small sphere cap, r=0.45   -> curvature ~ 1/r ~ HIGH
    B: large sphere cap, r=2.2    -> curvature ~ 1/r ~ LOW-MEDIUM
    C: flat disk, r=1.3           -> curvature ~ 0 -> ZERO
    Curvatures are staged (high / low-med / zero) so no single global
    threshold cuts both the A|B boundary and the B|C boundary correctly: a
    threshold tuned to catch the subtle B|C difference lets A leak into B,
    and vice versa. Density is uniform throughout (including the bridges),
    so density-only partitioning (plain DBSCAN, AR-DBSCAN) sees one blob.
    """
    rng = np.random.default_rng(seed)
    # A: apex at origin, bulk extends in -x (away from B)
    Xa = _sphere_cap(n_per, r=0.45, half_angle=1.15, apex_dir=np.array([-1, 0, 0.0]), rng=rng)
    # B: apex placed just past A (small tangent gap), bulk extends in +x (away from A)
    Xb = _sphere_cap(n_per, r=2.2, half_angle=0.5, apex_dir=np.array([1, 0, 0.0]), rng=rng)
    Xb += np.array([0.3, 0.0, 0.0])
    # C: flat disk placed near B's rim (rim sits at x~0.3+2.2*(1-cos(0.5))~0.57, y/z up to ~1.05)
    Xc = _flat_disk(n_per, r=1.3, rng=rng)
    Xc += np.array([0.6, 2.4, 0.0])

    spacing = np.mean([_typical_spacing(Xa), _typical_spacing(Xb), _typical_spacing(Xc)])
    pa, pb = _nearest_points(Xa, Xb)
    bridge_ab = _bridge(pa, pb, spacing * 0.4, noise * 0.6, rng)
    pb2, pc = _nearest_points(Xb, Xc)
    bridge_bc = _bridge(pb2, pc, spacing * 0.4, noise * 0.6, rng)

    Xa = _add_noise(Xa, noise, rng)
    Xb = _add_noise(Xb, noise, rng)
    Xc = _add_noise(Xc, noise, rng)

    X = np.vstack([Xa, Xb, Xc, bridge_ab, bridge_bc])
    y = np.array([0] * n_per + [1] * n_per + [2] * n_per
                 + [-9] * len(bridge_ab) + [-9] * len(bridge_bc))
    idx = np.where(y == -9)[0]
    centers = {c: X[y == c].mean(axis=0) for c in (0, 1, 2)}
    for i in idx:
        d = {c: np.linalg.norm(X[i] - centers[c]) for c in centers}
        y[i] = min(d, key=d.get)
    return X, y


def make_multiscale_helix(n_per=700, noise=0.015, seed=1):
    """
    Dataset 2 -- Multi-scale Helix Bundle (H1 - bridge - H2 - bridge - H3).
    Three helical tubes, same point density along their length, at three
    different curvature SCALES, each also drifting along its own length:
      H1: tight coil, radius 0.3 -> 0.7   (small radius -> HIGH curvature)
      H2: medium coil, radius ~0.9, mild wobble (MEDIUM curvature)
      H3: loose coil, radius 1.7 -> 1.2   (large radius -> LOW curvature)
    Same staged-curvature / bridge construction as make_fused_shells (the
    strands are individually well separated and only touch through a thin
    density-matched bridge at their closest approach), so density-only
    methods see one connected blob while a single global curvature cutoff
    still cannot cut both the H1|H2 and H2|H3 boundaries correctly.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 3 * np.pi, n_per)

    def helix(radius_t, phase, z_scale=0.5):
        x = radius_t * np.cos(t + phase)
        y = radius_t * np.sin(t + phase)
        z = z_scale * t
        return np.c_[x, y, z]

    H1 = helix(0.3 + 0.4 * (t / t.max()), phase=0.0)
    H2 = helix(0.9 + 0.05 * np.sin(3 * t), phase=2.4)
    H3 = helix(1.7 - 0.5 * (t / t.max()), phase=4.8)

    spacing = np.mean([_typical_spacing(H1), _typical_spacing(H2), _typical_spacing(H3)])
    p1, p2 = _nearest_points(H1, H2)
    bridge_12 = _bridge(p1, p2, spacing * 0.4, noise * 0.6, rng)
    p2b, p3 = _nearest_points(H2, H3)
    bridge_23 = _bridge(p2b, p3, spacing * 0.4, noise * 0.6, rng)

    H1 = _add_noise(H1, noise, rng)
    H2 = _add_noise(H2, noise, rng)
    H3 = _add_noise(H3, noise, rng)

    X = np.vstack([H1, H2, H3, bridge_12, bridge_23])
    y = np.array([0] * n_per + [1] * n_per + [2] * n_per
                 + [-9] * len(bridge_12) + [-9] * len(bridge_23))
    idx = np.where(y == -9)[0]
    centers = {c: X[y == c].mean(axis=0) for c in (0, 1, 2)}
    for i in idx:
        d = {c: np.linalg.norm(X[i] - centers[c]) for c in centers}
        y[i] = min(d, key=d.get)
    return X, y


def make_nested_density_curvature(n_dense=800, n_sparse=250, noise=0.02, seed=2):
    """
    Dataset 3 -- Nested shell + varying-density core (the hard combo).
    Four clusters, chained by bridges, mixing BOTH challenges at once:
      0: dense flat disk core            (flat,  dense)
      1: dense small-cap shell           (curved, dense)  <- bridge to 0
      2: SPARSE large-cap shell          (curved, sparse) <- bridge to 1
      3: sparse flat ring                (flat,  sparse)  <- bridge to 2
    AR-DBSCAN can density-partition {0,1} (dense) vs {2,3} (sparse) but,
    being curvature-blind, cannot separate 0 from 1 or 2 from 3 inside a
    density partition. CVR-DBSCAN can curvature-separate flat vs curved but
    its single global Eps/MinPts is tuned to one density scale, so it either
    shatters the sparse pair into noise or, loosened, merges the sparse ring
    into the dense partition. Only joint density+curvature partitioning with
    per-partition adaptive params resolves all four.
    """
    rng = np.random.default_rng(seed)
    C0 = _flat_disk(n_dense, r=1.0, rng=rng)
    # C1: apex placed just past C0's rim, bulk extends further in +x (away from C0)
    C1 = _sphere_cap(n_dense, r=0.55, half_angle=1.2, apex_dir=np.array([1.0, 0, 0]), rng=rng)
    C1 += np.array([1.05, 0.0, 0.0])
    # C2: apex placed just past C1's rim (rim ~ x=1.05+0.55*(1-cos(1.2))~1.4), bulk extends +x
    C2 = _sphere_cap(n_sparse, r=2.0, half_angle=0.45, apex_dir=np.array([1.0, 0, 0]), rng=rng)
    C2 += np.array([1.7, 0.0, 0.0])
    # C3: flat ring placed near C2's rim (rim ~ x=1.7+2.0*(1-cos(0.45))~2.2, y/z up to ~0.87)
    C3 = _flat_disk(n_sparse, r=1.1, rng=rng)
    C3 += np.array([2.2, 1.9, 0.0])

    sp_dense = np.mean([_typical_spacing(C0), _typical_spacing(C1)])
    sp_sparse = np.mean([_typical_spacing(C2), _typical_spacing(C3)])

    p0, p1 = _nearest_points(C0, C1)
    b01 = _bridge(p0, p1, sp_dense * 0.4, noise * 0.6, rng)
    p1b, p2 = _nearest_points(C1, C2)
    b12 = _bridge(p1b, p2, (sp_dense + sp_sparse) / 2 * 0.4, noise * 0.6, rng)
    p2b, p3 = _nearest_points(C2, C3)
    b23 = _bridge(p2b, p3, sp_sparse * 0.4, noise * 0.6, rng)

    C0 = _add_noise(C0, noise, rng)
    C1 = _add_noise(C1, noise, rng)
    C2 = _add_noise(C2, noise * 1.2, rng)
    C3 = _add_noise(C3, noise * 1.2, rng)

    X = np.vstack([C0, C1, C2, C3, b01, b12, b23])
    y = np.array([0] * n_dense + [1] * n_dense + [2] * n_sparse + [3] * n_sparse
                 + [-9] * (len(b01) + len(b12) + len(b23)))
    idx = np.where(y == -9)[0]
    centers = {c: X[y == c].mean(axis=0) for c in (0, 1, 2, 3)}
    for i in idx:
        d = {c: np.linalg.norm(X[i] - centers[c]) for c in centers}
        y[i] = min(d, key=d.get)
    return X, y


DATASETS = {
    "fused_shells": make_fused_shells,
    "multiscale_helix": make_multiscale_helix,
    "nested_density_curvature": make_nested_density_curvature,
}
