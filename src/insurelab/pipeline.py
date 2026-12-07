"""Run everything end to end and return all results (used by run.py, the notebook and the tests)."""
from .config import Params
from . import finance, pricing, recommend, scenarios, segments, simulate


def run(p: Params | None = None) -> dict:
    p = p or Params()
    d = simulate.simulate(p)
    c, w = d["customers"], d["wants"]
    models = pricing.fit_module_models(c, d["hist_counts"], d["hist_amounts"])
    exp_cost = pricing.expected_cost(models, c)
    prices = pricing.premiums(exp_cost, p)
    cmp = pricing.compare_customer_prices(w, prices)
    des = scenarios.designs(w, prices, d["next_amounts"], p)
    mlr = scenarios.module_loss_ratios(w, prices, d["next_amounts"])
    seg, sil, _, _ = segments.fit_segments(exp_cost, p)
    seg_table = segments.describe(seg, c, w, exp_cost)
    rec, rec_example = recommend.evaluate(c, w, seg, p)
    c_row = des.loc["C. Modules, risk-rated + inpatient core"]
    avg_premium = c_row.premium_m / c_row.policies
    fin = finance.projection(avg_premium, c_row.loss_ratio, p)
    true_cost = d["true_freq"] * d["true_sev"]
    return {"params": p, "data": d, "exp_cost": exp_cost, "true_cost": true_cost, "prices": prices,
            "comparison": cmp, "designs": des, "module_lr": mlr, "segments": seg, "silhouette": sil,
            "segment_table": seg_table, "recommender": rec, "rec_example": rec_example,
            "avg_premium_m": avg_premium, "finance": fin}
