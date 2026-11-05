"""
Runs the ACTUAL AR-DBSCAN pipeline -- the authors' own structural-entropy
pre-partitioning (se_pre_partition) and multi-agent TD3 parameter search
(DRL_DBSCAN), imported unmodified in algorithmic terms from the bundled
copy of their repo in ./ar_dbscan_official/ -- against our synthetic 3D
benchmarks, replacing the earlier simplified baseline_ar.py approximation.

Environment-only patches applied to the bundled repo copy (all documented
inline in ar_dbscan_official/utils/build_graph.py itself), none of which
touch the structural entropy math, the encoding tree, or the TD3
actor-critic networks:
  - torch_cluster.knn_graph -> an sklearn NearestNeighbors k-NN graph
    builder returning the identical edge_index tensor layout. torch_cluster
    ships no prebuilt wheel for common environments and is impractical to
    compile from source on demand; radius_graph is stubbed out since the
    repo never actually calls it anywhere.
  - a dead import (`from utils.code_tree import PartitionTree`) removed --
    utils/code_tree.py does not exist anywhere in the published repo and
    PartitionTree is never referenced again; without removing this line
    the repo does not run at all, even on the authors' own datasets.
  - an int() cast where their own k-selector occasionally returns a 0-d
    torch tensor instead of a python int (sklearn rejects that as invalid).
  - coclust (unavailable on PyPI) is satisfied via a bundled local stub
    package (_coclust_stub/), providing only the one `accuracy` function
    utils.py imports at module level; not used anywhere in this comparison.

Requires (pip): torch, torch_scatter, transformers
  pip install torch torch_scatter transformers
torch_cluster is NOT required -- see the knn_graph patch above.
"""
import sys
import os
import random
import time
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.join(_HERE, "ar_dbscan_official")
sys.path.insert(0, os.path.join(_REPO, "_coclust_stub"))
sys.path.insert(0, _REPO)

_cwd = os.getcwd()
os.chdir(_REPO)  # the repo's own code assumes it's the working directory
from transformers.trainer_utils import set_seed
from utils.pre_partition import se_pre_partition
from main import DRL_DBSCAN, parser
os.chdir(_cwd)


def run_real_ar_dbscan(X, y, dataset_name="Shape-custom", seed=41,
                        episode_num=15, step_num=30, layer_num=3,
                        train_size=0.20, verbose=False):
    """Mirrors the authors' main.py __main__ block exactly, with X/y
    passed in directly instead of read from their 2D-only .txt loader."""
    args = parser.parse_args([
        "--dataset", dataset_name,
        "--episode_num", str(episode_num),
        "--step_num", str(step_num),
        "--layer_num", str(layer_num),
        "--train_size", str(train_size),
        "--seed", str(seed),
    ])
    set_seed(seed)

    n = len(X)
    idx = list(range(n))
    random.shuffle(idx)
    features = X[idx].astype(np.float64)
    labels = y[idx]
    from sklearn.preprocessing import MinMaxScaler
    features = MinMaxScaler().fit_transform(features)
    reward_mask = random.sample(range(n), int(n * train_size))

    reward_mask, features, labels = [reward_mask], [features], [labels]

    t0 = time.time()
    se_label, uncertainty, se_label_with_noise = se_pre_partition(features[0], verbose=verbose)
    if verbose:
        print(f"  [structural-entropy pre-partition took {time.time()-t0:.1f}s]")

    from sklearn.cluster import DBSCAN as SKDBSCAN
    pre_partition = SKDBSCAN(eps=0.3, min_samples=1).fit_predict(
        uncertainty.reshape(-1, 1))

    for i, e in enumerate(pre_partition):
        se_label[se_label == i] = e

    data, labels_, reward_mask_ = [], [], []
    original_id = torch.arange(features[0].shape[0])
    id_idx_ = []
    if pre_partition.max() == -1:
        data.append(features[0]); labels_.append(labels[0])
        reward_mask_.append(reward_mask[0]); id_idx_.append(original_id)
    else:
        for pid in range(pre_partition.max() + 1):
            data.append(features[0][se_label == pid])
            labels_.append(labels[0][se_label == pid])
            id_idx = (se_label == pid).nonzero().squeeze()
            id_idx_.append(id_idx)
            combined, count = torch.cat(
                (id_idx, torch.tensor(reward_mask[0])), dim=0).unique(return_counts=True)
            partition_original_id = original_id[se_label == pid]
            partition_mask = combined[count > 1]
            partition_mask = (partition_mask.view(1, -1) == partition_original_id.view(-1, 1)
                              ).any(dim=1).nonzero().squeeze()
            if partition_mask.shape == torch.Size([]):
                partition_mask = torch.tensor(random.sample(range(data[-1].shape[0]), 2))
            elif partition_mask.shape[0] == 1:
                partition_mask = torch.cat((partition_mask, partition_mask))
            reward_mask_.append(partition_mask)

    final_label = []
    label_max = 0
    for agent_id, feature_i, label_i, reward_mask_i in zip(
            range(len(data)), data, labels_, reward_mask_):
        t1 = time.time()
        cur_label, cur_cluster_num = DRL_DBSCAN(
            args, [feature_i], [label_i], [reward_mask_i], agent_id)
        if verbose:
            print(f"  [agent {agent_id}, n={len(feature_i)}, took {time.time()-t1:.1f}s]")
        cur_label[cur_label != -1] += label_max
        label_max = cur_label.max() + 1
        final_label.append(torch.tensor(cur_label))

    final_label = torch.cat(final_label, dim=0)
    id_idx_ = torch.cat(id_idx_, dim=0)
    final_label = torch.zeros_like(torch.tensor(labels[0])).scatter_(0, id_idx_, final_label)
    final_label = final_label.numpy()

    out = np.empty(n, dtype=final_label.dtype)
    out[idx] = final_label  # undo the shuffle
    n_agents = int(pre_partition.max() + 1) if pre_partition.max() != -1 else 1
    return out, {"n_agents": n_agents}


if __name__ == "__main__":
    from datasets import DATASETS
    from metrics import score as our_score

    SIZES = {
        "fused_shells": dict(n_per=700),
        "multiscale_helix": dict(n_per=700),
        "nested_density_curvature": dict(n_dense=800, n_sparse=250),
    }
    results = {}
    for name, fn in DATASETS.items():
        X, y = fn(**SIZES[name])
        print(f"=== REAL AR-DBSCAN on {name} (n={len(X)}) ===")
        t0 = time.time()
        labels, info = run_real_ar_dbscan(X, y, dataset_name=f"Shape-{name}", verbose=True)
        dt = time.time() - t0
        s = our_score(y, labels)
        print(f"  -> {s}  agents={info['n_agents']}  total_time={dt:.1f}s")
        results[name] = {**s, "n_agents": info["n_agents"], "time_s": dt}

    print("\n=== SUMMARY ===")
    for name, r in results.items():
        print(name, r)
