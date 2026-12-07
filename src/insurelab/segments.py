"""Group customers by what they need, so each segment gets a sensible starter pack of modules."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import MODULES, Params


def need_profile(exp_cost: pd.DataFrame) -> pd.DataFrame:
    """Log of each module's predicted cost relative to the average customer (0 = average need)."""
    return np.log((exp_cost + 1e-3) / (exp_cost.mean() + 1e-3))


def fit_segments(exp_cost: pd.DataFrame, p: Params) -> tuple[pd.Series, pd.DataFrame, object, object]:
    prof = need_profile(exp_cost)
    scaler = StandardScaler().fit(prof)
    Z = scaler.transform(prof)
    rng = np.random.default_rng(p.seed)
    sample = rng.choice(len(Z), size=min(6000, len(Z)), replace=False)
    scores = {}
    for k in p.k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=p.seed).fit(Z)
        scores[k] = silhouette_score(Z[sample], km.labels_[sample])
    # silhouette is fairly flat across k, so take the smallest k within 0.005 of the best (simpler to explain)
    best = max(scores.values())
    best_k = min(k for k, s in scores.items() if s >= best - 0.005)
    km = KMeans(n_clusters=best_k, n_init=10, random_state=p.seed).fit(Z)
    sil = pd.DataFrame({"k": list(scores), "silhouette": list(scores.values())})
    return pd.Series(km.labels_, index=exp_cost.index, name="segment"), sil, km, scaler


def describe(seg: pd.Series, c: pd.DataFrame, wants: pd.DataFrame, exp_cost: pd.DataFrame,
             pack_threshold: float = 0.5) -> pd.DataFrame:
    """Profile and starter pack (modules at least half the segment wants) per segment, named by what stands out."""
    prof = need_profile(exp_cost)
    rows = []
    for s in sorted(seg.unique()):
        idx = seg == s
        cc = c[idx]
        over = prof[idx].mean().sort_values(ascending=False)
        pack = [m for m in MODULES if wants.loc[idx, m].mean() >= pack_threshold]
        rows.append({
            "segment": s, "customers": int(idx.sum()), "share": idx.mean(), "median_age": cc.age.median(),
            "female": cc.female.mean(), "gig_rider": (cc.occupation == "gig_rider").mean(),
            "factory": (cc.occupation == "factory").mean(), "has_children": cc.has_children.mean(),
            "chronic": cc.chronic.mean(), "trips_per_year": cc.trips_per_year.mean(),
            "top_needs": ", ".join(over.index[:2]), "starter_pack": ", ".join(pack),
        })
    out = pd.DataFrame(rows)
    out["name"] = out.apply(_name, axis=1)
    return out


def _name(r) -> str:
    if r.gig_rider + r.factory > 0.6:
        return "Riders & factory workers"
    if r.female > 0.9 and r.median_age < 40:
        return "Young women (maternity)"
    if r.chronic > 0.5:
        return "Chronic conditions"
    if r.trips_per_year > 2.5:
        return "Frequent travellers"
    if r.median_age >= 45:
        return "Older, health-focused"
    if r.median_age < 30:
        return "Young & healthy"
    return "Settled professionals"
