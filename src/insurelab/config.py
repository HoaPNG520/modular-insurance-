"""All assumptions in one place. Money is in million VND unless a name says otherwise."""
from dataclasses import dataclass, field

MODULES = ["inpatient", "outpatient", "dental", "maternity", "accident",
           "critical_illness", "travel", "income_protection"]

MODULE_LABELS = {
    "inpatient": "Inpatient (hospital stay)",
    "outpatient": "Outpatient visits",
    "dental": "Dental",
    "maternity": "Maternity",
    "accident": "Personal accident",
    "critical_illness": "Critical illness (lump sum)",
    "travel": "Travel",
    "income_protection": "Income protection (daily cash)",
}

# Today's bundled plans (the status quo the modular plan competes with)
BUNDLES = {
    "Basic": ["inpatient", "accident"],
    "Standard": ["inpatient", "accident", "outpatient", "critical_illness"],
    "Premium": MODULES,
}

CORE_MODULE = "inpatient"  # design C makes this mandatory


@dataclass
class Params:
    seed: int = 7
    n_customers: int = 30_000
    target_loss_ratio: float = 0.70   # gross premium = expected claims / 0.70
    test_share: float = 0.20          # held-out customers for the recommender
    knn_k: int = 25
    recommend_threshold: float = 0.40  # recommend a module if >= 40% of neighbours chose it
    k_range: tuple = (4, 5, 6, 7, 8)   # K-Means candidates, picked by silhouette
    # 3-year launch plan (design C)
    policies: tuple = (5_000, 12_000, 20_000)
    acquisition_cost_rate: float = 0.15   # of first-year premium for new policies
    admin_cost_rate: float = 0.08         # of all premium
    fixed_cost_bn: tuple = (3.0, 1.5, 1.5)  # platform build + team, billion VND
    uptake_scenarios: dict = field(default_factory=lambda: {"Low uptake": 0.6, "Base": 1.0, "High uptake": 1.4})
    claims_stress: float = 1.15  # +15% claims stress test
