"""Three-year launch P&L for design C, with uptake scenarios and a claims stress test. Billion VND."""
import pandas as pd

from .config import Params


def projection(avg_premium_m: float, loss_ratio: float, p: Params) -> pd.DataFrame:
    rows = []
    stresses = {"": 1.0, " + claims +15%": p.claims_stress}
    for scen, mult in p.uptake_scenarios.items():
        for tag, stress in stresses.items():
            if tag and scen != "Base":
                continue
            cum, prev = 0.0, 0
            for yr, pol in enumerate(p.policies):
                pol = int(pol * mult)
                new = max(pol - prev, 0)
                premium = pol * avg_premium_m / 1000
                claims = premium * loss_ratio * stress
                acq = new * avg_premium_m / 1000 * p.acquisition_cost_rate
                admin = premium * p.admin_cost_rate
                profit = premium - claims - acq - admin - p.fixed_cost_bn[yr]
                cum += profit
                rows.append({"scenario": scen + tag, "year": yr + 1, "policies": pol, "premium_bn": premium,
                             "claims_bn": claims, "acquisition_bn": acq, "admin_bn": admin,
                             "fixed_bn": p.fixed_cost_bn[yr], "profit_bn": profit, "cumulative_bn": cum})
                prev = pol
    return pd.DataFrame(rows)
