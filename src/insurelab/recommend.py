"""KNN module recommender: suggest the modules that similar customers chose (the method from the original GAIP
pitch), evaluated on held-out customers against two simple baselines."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .config import MODULES, Params
from .pricing import features


def _scores(pred: np.ndarray, true: np.ndarray) -> dict:
    tp = (pred & true).sum()
    precision = tp / max(pred.sum(), 1)
    recall = tp / max(true.sum(), 1)
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / max(precision + recall, 1e-9),
            "exact_match": float((pred == true).all(axis=1).mean())}


def evaluate(c: pd.DataFrame, wants: pd.DataFrame, seg: pd.Series, p: Params) -> tuple[pd.DataFrame, dict]:
    X = features(c)
    tr, te = train_test_split(np.arange(len(c)), test_size=p.test_share, random_state=p.seed)
    W = wants[MODULES].to_numpy().astype(bool)

    scaler = StandardScaler().fit(X.iloc[tr])
    nn = NearestNeighbors(n_neighbors=p.knn_k).fit(scaler.transform(X.iloc[tr]))
    _, nbr = nn.kneighbors(scaler.transform(X.iloc[te]))
    share = W[tr][nbr].mean(axis=1)  # share of neighbours who chose each module
    knn_pred = share >= p.recommend_threshold

    pop_pred = np.tile(W[tr].mean(axis=0) >= p.recommend_threshold, (len(te), 1))

    seg_arr = seg.to_numpy()
    packs = {s: W[tr][seg_arr[tr] == s].mean(axis=0) >= p.recommend_threshold for s in np.unique(seg_arr)}
    seg_pred = np.array([packs[s] for s in seg_arr[te]])

    true = W[te]
    res = pd.DataFrame({
        "Same pack for everyone (popularity)": _scores(pop_pred, true),
        "Segment starter pack (K-Means)": _scores(seg_pred, true),
        f"KNN, k={p.knn_k}": _scores(knn_pred, true),
    }).T
    example = {"test_index": te[:5].tolist(),
               "neighbour_share": pd.DataFrame(share[:5], columns=MODULES).round(2).to_dict("records")}
    return res, example
