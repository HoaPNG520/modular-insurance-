"""Does unbundling survive adverse selection? Customers pick only the modules they expect to use, so we test
three product designs against next year's actual claims."""
import pandas as pd

from .config import BUNDLES, CORE_MODULE, MODULES, Params
from .pricing import cheapest_bundle


def _loss_ratio(picked: pd.DataFrame, price: pd.DataFrame, next_claims: pd.DataFrame) -> dict:
    premium = float((price * picked).sum().sum())
    claims = float((next_claims * picked).sum().sum())
    return {"policies": int((picked.sum(axis=1) > 0).sum()), "premium_m": premium, "claims_m": claims,
            "loss_ratio": claims / premium}


def designs(wants: pd.DataFrame, prices: dict, next_claims: pd.DataFrame, p: Params) -> pd.DataFrame:
    flat = pd.DataFrame([prices["flat"]] * len(wants), index=wants.index)[MODULES]
    risk = prices["risk"][MODULES]
    with_core = wants.copy()
    with_core[CORE_MODULE] = 1

    # Status quo: everyone buys the cheapest bundle covering what they want, at flat bundle prices
    bundle = with_core.apply(cheapest_bundle, axis=1)
    bundle_cover = pd.DataFrame(0, index=wants.index, columns=MODULES)
    for b, mods in BUNDLES.items():
        bundle_cover.loc[bundle == b, mods] = 1

    rows = {
        "Status quo: bundles, flat price": _loss_ratio(bundle_cover, flat, next_claims),
        "A. Modules, flat price per module": _loss_ratio(wants, flat, next_claims),
        "B. Modules, risk-rated price": _loss_ratio(wants, risk, next_claims),
        "C. Modules, risk-rated + inpatient core": _loss_ratio(with_core, risk, next_claims),
    }
    out = pd.DataFrame(rows).T
    out["target"] = p.target_loss_ratio
    return out


def module_loss_ratios(wants: pd.DataFrame, prices: dict, next_claims: pd.DataFrame) -> pd.DataFrame:
    """Per module: who buys it, and the loss ratio under flat vs risk-rated prices."""
    rows = []
    for m in MODULES:
        buyers = wants[m] == 1
        claims = next_claims.loc[buyers, m].sum()
        rows.append({"module": m, "buyers_share": buyers.mean(),
                     "loss_ratio_flat": claims / (prices["flat"][m] * buyers.sum()),
                     "loss_ratio_risk": claims / prices["risk"].loc[buyers, m].sum()})
    return pd.DataFrame(rows)
