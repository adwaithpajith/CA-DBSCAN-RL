"""
Minimal stub reimplementation of coclust.evaluation.external.accuracy
(clustering accuracy via the Hungarian algorithm / linear sum assignment),
since the real `coclust` package is unavailable on PyPI from this sandbox.
Only this one function is used by the AR-DBSCAN repo (utils/utils.py's
purity_score, which we do not rely on for our NMI/ARI comparison), so this
stub exists purely to satisfy the module-level import in that file.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def accuracy(true_row_labels, predicted_row_labels):
    true_row_labels = np.asarray(true_row_labels)
    predicted_row_labels = np.asarray(predicted_row_labels)
    true_classes = np.unique(true_row_labels)
    pred_classes = np.unique(predicted_row_labels)
    cost = np.zeros((len(pred_classes), len(true_classes)), dtype=np.int64)
    for i, pc in enumerate(pred_classes):
        for j, tc in enumerate(true_classes):
            cost[i, j] = -np.sum((predicted_row_labels == pc) & (true_row_labels == tc))
    row_ind, col_ind = linear_sum_assignment(cost)
    return -cost[row_ind, col_ind].sum() / len(true_row_labels)
