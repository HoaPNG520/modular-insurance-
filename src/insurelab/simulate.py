"""Simulate a Vietnamese customer base, the true risk of each insurance module, what each customer wants,
and two years of claims. The true risk is the answer key: pricing and segmentation only see the data."""
import numpy as np
import pandas as pd

from .config import MODULES, Params

OCCUPATIONS = ["office", "gig_rider", "student", "self_employed", "factory"]
OCC_P = [0.42, 0.20, 0.15, 0.13, 0.10]
INCOME_MEDIAN = {"office": 15, "gig_rider": 9, "student": 4, "self_employed": 18, "factory": 8}  # million VND / month

SEVERITY_SIGMA = {"inpatient": 0.8, "outpatient": 0.6, "dental": 0.5, "maternity": 0.4, "accident": 0.9,
                  "travel": 0.7}
WANT_BIAS = {"inpatient": 1.5, "outpatient": 0.4, "dental": -0.4, "maternity": -0.3, "accident": 0.0,
             "critical_illness": -0.6, "travel": -0.4, "income_protection": -0.2}


def customers(p: Params) -> pd.DataFrame:
    rng = np.random.default_rng(p.seed)
    n = p.n_customers
    age = np.clip(np.round(rng.gamma(3.0, 5.5, n) + 18), 18, 60).astype(int)  # median about 33
    occ = rng.choice(OCCUPATIONS, size=n, p=OCC_P)
    occ = np.where(age > 26, np.where(occ == "student", "office", occ), occ)
    occ = np.where(age < 23, np.where(rng.random(n) < 0.6, "student", occ), occ)
    income = np.array([INCOME_MEDIAN[o] for o in occ]) * np.exp(rng.normal(0, 0.45, n))
    female = rng.random(n) < 0.5
    has_children = rng.random(n) < np.clip((age - 24) / 18, 0, 0.75)
    rides = rng.random(n) < np.where(occ == "gig_rider", 0.97, 0.68)
    trips = rng.poisson(np.where(np.isin(occ, ["office", "self_employed"]), 1.4, 0.4) * (income / 12) ** 0.5)
    chronic = rng.random(n) < 0.02 + 0.006 * (age - 18)
    return pd.DataFrame({
        "customer_id": np.arange(1, n + 1), "age": age, "female": female.astype(int), "occupation": occ,
        "income_m": income.round(2), "has_children": has_children.astype(int), "rides_daily": rides.astype(int),
        "trips_per_year": trips, "chronic": chronic.astype(int),
    })


def true_risk(c: pd.DataFrame) -> pd.DataFrame:
    """Expected claim frequency (per year) and mean severity (million VND) per customer and module."""
    a = c.age - 18
    gig, fac, selfe = (c.occupation == "gig_rider"), (c.occupation == "factory"), (c.occupation == "self_employed")
    fertile = (c.female == 1) & c.age.between(24, 38)
    freq = pd.DataFrame({
        "inpatient": 0.05 + 0.0025 * a + 0.10 * c.chronic,
        "outpatient": 1.0 + 0.015 * a + 1.2 * c.chronic + 0.5 * c.has_children,
        "dental": 0.35 + 0.10 * (c.income_m > 25),
        "maternity": np.where(fertile, 0.14, np.where((c.female == 1) & (c.age <= 45), 0.02, 0.0)),
        "accident": 0.015 + 0.04 * c.rides_daily + 0.07 * gig + 0.04 * fac,
        "critical_illness": 0.0008 + 0.00004 * a ** 1.6,
        "travel": 0.04 * c.trips_per_year,
        "income_protection": 0.03 + 0.08 * gig + 0.04 * selfe + 0.05 * fac,
    })
    sev = pd.DataFrame({
        "inpatient": 15.0, "outpatient": 0.5, "dental": 1.5, "maternity": 20.0, "accident": 10.0,
        "critical_illness": 150.0, "travel": 4.0, "income_protection": c.income_m * 18.5 / 30,
    }, index=c.index)
    return freq, sev


def wants(c: pd.DataFrame, freq: pd.DataFrame, sev: pd.DataFrame, p: Params) -> pd.DataFrame:
    """Which modules each customer would pick if they could choose freely. People roughly know their own needs:
    the higher their true expected cost relative to the typical customer, the more likely they want a module."""
    rng = np.random.default_rng(p.seed + 1)
    out = {}
    for m in MODULES:
        e = (freq[m] * sev[m]).to_numpy()
        ref = np.median(e[e > 0])
        z = 2.0 * (np.log(np.maximum(e, 1e-6)) - np.log(ref)) + WANT_BIAS[m]
        prob = 1 / (1 + np.exp(-z))
        out[m] = (rng.random(len(c)) < prob).astype(int)
    return pd.DataFrame(out, index=c.index)


def claims(freq: pd.DataFrame, sev: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One policy year of claims for every customer on every module: counts and total amounts."""
    rng = np.random.default_rng(seed)
    counts, amounts = {}, {}
    for m in MODULES:
        n = rng.poisson(freq[m].to_numpy())
        if m == "critical_illness":
            n = np.minimum(n, 1)
            amt = n * 150.0
        elif m == "income_protection":
            days = rng.integers(7, 31, size=n.sum())  # 7 to 30 days off work, mean 18.5
            idx = np.repeat(np.arange(len(n)), n)
            monthly_income = sev[m].to_numpy()[idx] * 30 / 18.5
            amt = np.bincount(idx, weights=monthly_income * days / 30, minlength=len(n))
        else:
            sigma = SEVERITY_SIGMA[m]
            mu = np.log(sev[m].to_numpy()) - sigma ** 2 / 2  # lognormal with the right mean
            idx = np.repeat(np.arange(len(n)), n)
            draws = np.exp(rng.normal(mu[idx], sigma))
            amt = np.bincount(idx, weights=draws, minlength=len(n))
        counts[m], amounts[m] = n, amt
    return pd.DataFrame(counts, index=freq.index), pd.DataFrame(amounts, index=freq.index)


def simulate(p: Params) -> dict:
    c = customers(p)
    freq, sev = true_risk(c)
    w = wants(c, freq, sev, p)
    n1, a1 = claims(freq, sev, p.seed + 11)  # history year: the insurer's past comprehensive book (pricing data)
    n2, a2 = claims(freq, sev, p.seed + 22)  # launch year: used only to evaluate designs
    return {"customers": c, "true_freq": freq, "true_sev": sev, "wants": w,
            "hist_counts": n1, "hist_amounts": a1, "next_amounts": a2}
