"""Price each module from claims history: Poisson GLM for how often, Gamma GLM for how much.
Gross premium = expected claims / target loss ratio."""
import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import BUNDLES, MODULES, Params

OCCS = ["gig_rider", "student", "self_employed", "factory"]  # office is the baseline


def features(c: pd.DataFrame) -> pd.DataFrame:
    """Rating factors an insurer can ask on an application form."""
    a = (c.age - 40) / 10
    X = pd.DataFrame({
        "age": a, "age2": a ** 2, "female": c.female, "female_age": c.female * a, "female_age2": c.female * a ** 2,
        "log_income": np.log(c.income_m), "has_children": c.has_children, "rides_daily": c.rides_daily,
        "trips_per_year": c.trips_per_year, "chronic": c.chronic,
    })
    for o in OCCS:
        X[f"occ_{o}"] = (c.occupation == o).astype(int)
    return X


def fit_module_models(c: pd.DataFrame, counts: pd.DataFrame, amounts: pd.DataFrame) -> dict:
    X = features(c)
    models = {}
    for m in MODULES:
        f = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-4, max_iter=3000))
        f.fit(X, counts[m])
        has = counts[m] > 0
        avg_sev = amounts.loc[has, m] / counts.loc[has, m]
        if avg_sev.std() / avg_sev.mean() < 1e-6:  # fixed benefit (critical illness)
            s = ("const", float(avg_sev.mean()))
        else:
            g = make_pipeline(StandardScaler(), GammaRegressor(alpha=1e-4, max_iter=3000))
            g.fit(X[has], avg_sev, gammaregressor__sample_weight=counts.loc[has, m])
            s = ("glm", g)
        models[m] = (f, s)
    return models


def expected_cost(models: dict, c: pd.DataFrame) -> pd.DataFrame:
    """Predicted expected annual claims (million VND) per customer and module."""
    X = features(c)
    out = {}
    for m, (f, s) in models.items():
        freq = f.predict(X)
        sev = s[1] if s[0] == "const" else s[1].predict(X)
        out[m] = freq * sev
    return pd.DataFrame(out, index=c.index)


def premiums(exp_cost: pd.DataFrame, p: Params) -> dict:
    """Risk-rated module premiums per customer, and flat (community) rates: one price per module for everyone."""
    risk = exp_cost / p.target_loss_ratio
    flat = exp_cost.mean() / p.target_loss_ratio
    bundle_price = {b: float(flat[mods].sum()) for b, mods in BUNDLES.items()}
    return {"risk": risk, "flat": flat, "bundles": bundle_price}


def cheapest_bundle(want_row: pd.Series) -> str:
    chosen = set(want_row[want_row == 1].index)
    for b, mods in BUNDLES.items():  # ordered Basic -> Premium
        if chosen <= set(mods):
            return b
    return "Premium"


def compare_customer_prices(wants: pd.DataFrame, prices: dict, core: str = "inpatient") -> pd.DataFrame:
    """Status quo (cheapest bundle that covers what they want) vs modular (core + what they want, risk-rated)."""
    picked = wants.copy()
    picked[core] = 1
    bundle = picked.apply(cheapest_bundle, axis=1)
    bundle_price = bundle.map(prices["bundles"])
    modular_price = (prices["risk"] * picked).sum(axis=1)
    return pd.DataFrame({"bundle": bundle, "bundle_price": bundle_price, "modular_price": modular_price,
                         "saving": bundle_price - modular_price, "n_modules": picked.sum(axis=1)})
