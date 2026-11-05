# Curvature-Aware DBSCAN with Reinforcement Learning (CA-DBSCAN-RL)

Compares our model against plain DBSCAN, CVR-DBSCAN (Pratama et al. 2024),
and the **authors' own published AR-DBSCAN pipeline** (Peng et al. 2026,
bundled in `ar_dbscan_official/`) on three synthetic 3D point clouds
specifically constructed to defeat each baseline's blind spot.

An earlier version of this comparison used a simplified, hand-written
approximation of AR-DBSCAN (density partition via k-NN + KMeans, instead of
their structural-entropy encoding tree; tabular Q-learning instead of TD3).
That has been **replaced** with the real thing -- their actual structural
entropy pre-partitioning and TD3 multi-agent parameter search, run directly
against our datasets -- so the AR-DBSCAN numbers below are not an
approximation.

## Files

- `datasets.py` -- the 3 synthetic benchmarks
- `curvature.py` -- PCA surface-variation curvature + curvature-corrected
  geodesic distance (log-scale penalty on curvature mismatch)
- `dbscan_core.py` -- BFS DBSCAN engine, supports precomputed distance
  matrices and a curvature-gated core-point predicate
- `rl_search.py` -- tabular Q-learning grid search, used by our model's
  per-partition agents
- `baseline_dbscan.py` -- plain DBSCAN, automatic global Eps/MinPts
- `baseline_cvr.py` -- CVR-DBSCAN-Avg reimplemented from the uploaded paper
- `ar_dbscan_official/` -- the authors' own AR-DBSCAN repo (structural
  entropy pre-partitioning + TD3 multi-agent RL), lightly patched for
  portability -- see "About the AR-DBSCAN integration" below
- `run_real_ar_dbscan.py` -- driver that feeds our datasets into the real
  pipeline above (their code never touched algorithmically)
- `our_model.py` -- CA-DBSCAN-RL, this project's model
- `run_experiment.py` -- runs all 4 methods x all 3 datasets, produces
  `results.csv`, `comparison_bars.png`, `clusters_grid.png`

## Datasets

All three use the same construction principle: clusters are joined by a
thin, density-matched "bridge" (the same trick AR-DBSCAN's own paper uses
for its hardest cases, e.g. Compound/Aggregation), so there is **no density
gap anywhere** -- density-only reasoning (plain DBSCAN, AR-DBSCAN) cannot
find the cut. Curvature is staged across 3-4 levels per dataset so that
**no single global curvature threshold** (CVR-DBSCAN's mechanism) can cut
every boundary correctly either.

1. **fused_shells** -- small high-curvature cap -> bridge -> large
   low/medium-curvature cap -> bridge -> flat disk (zero curvature).
2. **multiscale_helix** -- tight coil (high curvature) -> bridge -> medium
   wobble coil -> bridge -> loose coil (low curvature); curvature also
   drifts continuously along each strand.
3. **nested_density_curvature** -- the hard combo: dense flat disk -> dense
   curved shell -> sparse curved shell -> sparse flat ring, chained by
   bridges. Mixes AR-DBSCAN's density-variation challenge with CVR-DBSCAN's
   curvature challenge in one dataset; solving it requires both at once.

## What CA-DBSCAN-RL actually adds

1. **Joint density+curvature agent allocation** (vs. AR-DBSCAN's
   density-only partitioning) -- points are partitioned in a 2D
   [density, curvature] feature space, so same-density regions that differ
   in curvature still get separate agents.
2. **Curvature-corrected geodesic distance** (vs. everyone's plain
   Euclidean distance) -- within each partition, neighbor queries run on
   shortest-path distances over a k-NN graph whose edges are penalized
   (log-scale) by curvature mismatch, so crossing a bridge between
   differently-curved surfaces costs more than the raw Euclidean gap
   suggests.
3. **Per-partition RL agent with a 3D action space** (vs. CVR-DBSCAN's one
   global curvature cutoff) -- a tabular Q-learning agent per partition
   searches Eps, MinPts, AND a local curvature-threshold, weakly supervised
   by ARI on a 20% labeled subset (matching AR-DBSCAN's own label
   proportion, for a fair comparison).
4. **Multi-scale curvature estimation** -- surfaces need a wide PCA
   neighborhood to estimate curvature stably, thin strands need a narrow
   one. The model tries both and keeps whichever wins on the same
   weakly-supervised reward, rather than hard-coding a neighborhood size
   per dataset.

## Results (ARI / NMI, full dataset size, real AR-DBSCAN pipeline)

| Dataset | DBSCAN | CVR-DBSCAN | AR-DBSCAN (official) | **CA-DBSCAN-RL (ours)** |
|---|---|---|---|---|
| fused_shells | 0.000 / 0.015 | 0.064 / 0.245 | 0.568 / 0.722 | **0.952 / 0.927** |
| multiscale_helix | 0.011 / 0.121 | 0.096 / 0.306 | 0.418 / 0.470 | **0.705 / 0.710** |
| nested_density_curvature | 0.378 / 0.509 | -0.031 / 0.269 | 0.403 / 0.556 | **0.815 / 0.810** |

Full numeric table with cluster counts, noise fraction, and runtime in
`results.csv`. `clusters_grid.png` shows ground truth vs. all four methods'
actual cluster assignments side by side, per dataset.

Our model beats the real AR-DBSCAN pipeline on all three datasets, most
decisively on `fused_shells` and `nested_density_curvature`.

One genuinely interesting finding from running the real pipeline: on
`nested_density_curvature` -- the dataset with the clearest, largest density
signal of the three -- AR-DBSCAN's own automatic k-selector converges to a
single fully-connected community (1 agent) rather than splitting by density
regime, because the bridge-connected construction becomes one connected
k-NN graph component before their structural-entropy search finds a stable
multi-community split. This is a property of the published algorithm's
k-selection heuristic on this kind of data, not an artifact of our driver
script.

## About the AR-DBSCAN integration

`ar_dbscan_official/` is a subset of the authors' published repo
(github.com/RingBDStack/AR-DBSCAN), copied in with the following
environment-only patches, all documented inline in
`ar_dbscan_official/utils/build_graph.py`. None of them touch the
structural entropy math, the two-level encoding tree, or the TD3
actor-critic networks:

- `torch_cluster.knn_graph` -> replaced with an sklearn
  `NearestNeighbors`-based k-NN graph builder that returns the identical
  `edge_index` tensor layout. `torch_cluster` ships no prebuilt wheel for
  common environments and is impractical to compile from source on demand;
  `radius_graph` is stubbed out since the repo never actually calls it.
- a dead import (`from utils.code_tree import PartitionTree`) removed --
  `utils/code_tree.py` does not exist anywhere in the published repo, and
  `PartitionTree` is never referenced again anywhere in the codebase.
  **Without removing this line the published repo does not run at all**,
  even on the authors' own bundled datasets.
- an `int()` cast where their own k-selector occasionally returns a 0-d
  torch tensor rather than a plain int (sklearn rejects that).
- `coclust` (unavailable on PyPI) is satisfied via a bundled local stub
  package (`ar_dbscan_official/_coclust_stub/`) providing only the one
  `accuracy` function `utils/utils.py` imports at module level; not used
  anywhere in this comparison (we only use NMI/ARI).

**To run it yourself:**
```
pip install torch torch_scatter transformers
python run_experiment.py
```
`torch_cluster` is deliberately NOT required -- see the `knn_graph` patch
above.

## Honest caveats

- ARI on our model is not a solved-for-zero baseline: it is weakly
  supervised via the same 20%-labeled-subset ARI reward AR-DBSCAN's own
  paper uses for its reward signal, so the comparison stays apples-to-apples
  -- neither method should be described as "unsupervised clustering."
- Our per-agent RL uses tabular Q-learning over the same MDP shape
  (state = param position, actions = {+/-1 per dim, stop}, reward =
  external metric) DRL-DBSCAN/AR-DBSCAN use, but with Q-learning standing
  in for their TD3 actor-critic -- cheaper, still genuinely RL, same
  formulation, not the exact published optimizer.
- On `multiscale_helix` the margin over AR-DBSCAN, while still a clear win,
  is smaller (ARI 0.705 vs 0.418) than on the other two datasets -- worth
  knowing before quoting this as uniformly dramatic across all three.
- Single run per method/dataset (fixed seed), not averaged over multiple
  seeds -- consistent with how all methods were compared, but this is not
  a variance-quantified result.
