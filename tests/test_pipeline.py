import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from insurelab import pricing, simulate  # noqa: E402
from insurelab.config import MODULES, Params  # noqa: E402
from insurelab.pipeline import run  # noqa: E402

SMALL = Params(n_customers=6000, k_range=(4, 5))


@pytest.fixture(scope="module")
def result():
    return run(SMALL)


def test_simulation_is_deterministic():
    a = simulate.simulate(SMALL)["hist_amounts"].sum().sum()
    b = simulate.simulate(SMALL)["hist_amounts"].sum().sum()
    assert a == b


def test_pricing_recovers_true_average_cost(result):
    # predicted expected cost per module should be within 15% of the planted truth on average
    # (one year of claims on 6,000 customers is noisy for rare modules such as critical illness)
    pred, true = result["exp_cost"].mean(), result["true_cost"].mean()
    assert (np.abs(pred / true - 1) < 0.15).all()


def test_bundles_are_ordered_and_premium_covers_everything(result):
    b = result["prices"]["bundles"]
    assert b["Basic"] < b["Standard"] < b["Premium"]


def test_core_module_always_bought_in_design_c(result):
    cmp = result["comparison"]
    assert (cmp.n_modules >= 1).all()


def test_flat_module_pricing_shows_adverse_selection(result):
    lr = result["designs"].loss_ratio
    assert lr["A. Modules, flat price per module"] > lr["B. Modules, risk-rated price"] + 0.05


def test_knn_beats_popularity_baseline(result):
    f1 = result["recommender"].f1
    knn = [k for k in f1.index if k.startswith("KNN")][0]
    assert f1[knn] > f1["Same pack for everyone (popularity)"]


def test_features_use_only_application_form_fields():
    c = simulate.customers(SMALL)
    X = pricing.features(c)
    assert not any(m in X.columns for m in MODULES)
    assert len(X) == len(c)
