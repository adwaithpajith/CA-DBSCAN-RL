from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
import numpy as np


def score(y_true, y_pred):
    nmi = normalized_mutual_info_score(y_true, y_pred)
    ari = adjusted_rand_score(y_true, y_pred)
    n_clusters = len(set(y_pred)) - (1 if -1 in y_pred else 0)
    noise_frac = float(np.mean(y_pred == -1))
    return {"NMI": nmi, "ARI": ari, "n_clusters": n_clusters, "noise_frac": noise_frac}
