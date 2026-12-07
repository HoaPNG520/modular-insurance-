"""python run.py  ->  outputs/*.csv, outputs/metrics.json, docs/img/*.png"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from insurelab import report  # noqa: E402
from insurelab.config import MODULES  # noqa: E402
from insurelab.pipeline import run  # noqa: E402
from insurelab.segments import need_profile  # noqa: E402


def main():
    r = run()
    p = r["params"]
    out, img = ROOT / "outputs", ROOT / "docs" / "img"
    out.mkdir(exist_ok=True)

    cmp, des, mlr, fin, seg_t, rec = (r["comparison"], r["designs"], r["module_lr"], r["finance"],
                                      r["segment_table"], r["recommender"])
    des.to_csv(out / "loss_ratio_by_design.csv")
    mlr.to_csv(out / "module_loss_ratios.csv", index=False)
    seg_t.to_csv(out / "segments.csv", index=False)
    rec.to_csv(out / "recommender_scores.csv")
    fin.to_csv(out / "three_year_pnl.csv", index=False)
    prices = r["prices"]
    (r["prices"]["flat"].rename("flat_premium_m_vnd").to_frame()
     .join(r["exp_cost"].corrwith(r["true_cost"]).rename("pricing_corr_with_truth"))
     .rename_axis("module").to_csv(out / "module_prices.csv"))

    base = fin[fin.scenario == "Base"]
    stress = fin[fin.scenario == "Base + claims +15%"]
    metrics = {
        "customers": p.n_customers,
        "bundle_prices_m_vnd": {k: round(v, 2) for k, v in prices["bundles"].items()},
        "share_needing_premium_bundle": round(float((cmp.bundle == "Premium").mean()), 3),
        "share_paying_less_modular": round(float((cmp.saving > 0).mean()), 3),
        "median_saving_m_vnd": round(float(cmp.saving.median()), 2),
        "median_bundle_price_m_vnd": round(float(cmp.bundle_price.median()), 2),
        "median_modular_price_m_vnd": round(float(cmp.modular_price.median()), 2),
        "median_modules_picked": int(cmp.n_modules.median()),
        "loss_ratio_by_design": {k: round(v, 3) for k, v in des.loss_ratio.items()},
        "segments_k": int(r["segments"].nunique()),
        "recommender_f1": {k: round(v, 3) for k, v in rec.f1.items()},
        "recommender_recall": {k: round(v, 3) for k, v in rec.recall.items()},
        "avg_premium_design_c_m_vnd": round(float(r["avg_premium_m"]), 2),
        "base_breakeven_year": int(base[base.cumulative_bn > 0].year.min()),
        "base_cumulative_profit_y3_bn": round(float(base.cumulative_bn.iloc[-1]), 2),
        "stress_cumulative_profit_y3_bn": round(float(stress.cumulative_bn.iloc[-1]), 2),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    report.price_comparison(cmp, img)
    report.loss_ratio_by_design(des, p.target_loss_ratio, img)
    report.module_loss_ratios(mlr, p.target_loss_ratio, img)
    prof = need_profile(r["exp_cost"]).groupby(r["segments"]).mean()
    names = [f"{n} ({s:.0%})" for n, s in zip(seg_t.name, seg_t.share)]
    report.segment_heatmap(prof.loc[seg_t.segment], names, img)
    report.recommender(rec, img)
    report.cumulative_profit(fin, img)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
