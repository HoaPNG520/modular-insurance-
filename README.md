# modular-insurance-lab

**Can customers pick only the insurance cover they need, and can the insurer still make money?**

> **Reconstruction note.** This repo rebuilds, in December 2026, the idea my team pitched at **GAIP 2026**, the insurance
> innovation competition organized by the Department of Finance, University of Economics Ho Chi Minh City (UEH). We
> finished as a **top 6 finalist**, and I was the team's data scientist. The original files were lost, so everything here
> was written from scratch on **simulated data**. The numbers are not the ones we pitched.

The idea: split large bundled health plans into **small modules** (inpatient, outpatient, dental, maternity, accident,
critical illness, travel, income protection) so each customer cherry-picks what they need and pays a fairer price.

## Results

All results come from 30,000 simulated customers. Money is in VND per year.

| Question | Answer |
|---|---|
| Do customers pay less? | **81% pay less**, with a median saving of **2.25m VND/year** (8.28m bundle vs 4.89m modular). Today 78% of customers need the Premium bundle just to get one module they want. |
| Does the insurer survive? | Only with **risk-rated module prices**. Flat module prices push the loss ratio to **88%** against a 70% target, because maternity and travel buyers claim 2.5–3x what a flat price assumes (loss ratios 204% and 172%). Risk-rated prices bring it back to **72%**. |
| Who needs what? | **5 need-based segments**: riders & factory workers (24%), settled professionals (25%), young women (22%), young & healthy (21%), chronic conditions (9%). |
| Can we recommend the right modules? | Yes. A **KNN recommender** (25 nearest customers) reaches **F1 0.71 and recall 83%** on held-out customers, against 0.65 for one pack for everyone and 0.66 for segment packs. |
| Is it a business? | The base case **breaks even in year 2** and is +16.6bn VND cumulative by year 3. A **15% claims miss** leaves it at **−4.9bn**, so pricing accuracy matters more than growth. |

![Price comparison](docs/img/price_comparison.png)

![Loss ratio by design](docs/img/loss_ratio_by_design.png)

![Module loss ratios](docs/img/module_loss_ratios.png)

![Segments](docs/img/segments.png)

![Recommender](docs/img/recommender.png)

![Cumulative profit](docs/img/cumulative_profit.png)

## How it works

1. **Simulate** customers using only fields an insurer can ask on an application form: age, gender, occupation, income,
   children, daily motorbike use, trips per year and chronic conditions. Each module has a **planted true risk**, i.e. claim
   frequency and size, which acts as an answer key. Two years of claims are drawn: year 1 is used for pricing, year 2
   only to test product designs. Each customer also wants some modules, roughly in line with their own risk.
2. **Price** each module with a **Poisson GLM** (how often) and a **Gamma GLM** (how much). Gross premium = expected
   claims / 70%. The predictions match the planted averages, with correlations of 0.82–0.99 for most modules. Dental is
   the exception at 0.41, because its true risk depends only on an income threshold.
3. **Compare** each customer's cheapest covering bundle (flat price) with their own module set (risk-rated, inpatient
   core always included).
4. **Stress-test adverse selection.** Customers pick only what they want, and four designs are scored on next year's
   claims: today's bundles, (A) flat module prices, (B) risk-rated module prices, (C) B plus a mandatory inpatient core.
5. **Segment** customers with K-Means on their predicted need profile. k is chosen by silhouette, preferring the smallest
   k within 0.005 of the best.
6. **Recommend** modules with KNN, the method from the original pitch, and evaluate it on 20% held-out customers.
7. **Project** a 3-year P&L for design C under low, base and high uptake, plus a +15% claims stress. Every assumption is
   in [`config.py`](src/insurelab/config.py).

## Run it

```bash
pip install -r requirements.txt
python run.py            # ~10 s: writes outputs/*.csv, outputs/metrics.json and docs/img/*.png
pytest -q                # 7 tests
jupyter notebook notebooks/walkthrough.ipynb   # the narrated version
```

## Repo layout

```
src/insurelab/
  config.py      assumptions: modules, bundles, loss-ratio target, launch plan
  simulate.py    customers, planted true risk, wants, two years of claims
  pricing.py     Poisson/Gamma GLMs per module, flat vs risk-rated prices, bundle comparison
  scenarios.py   adverse-selection test of four product designs
  segments.py    K-Means need segments and starter packs
  recommend.py   KNN module recommender vs baselines
  finance.py     3-year P&L scenarios
  report.py      charts
notebooks/walkthrough.ipynb
outputs/         metrics.json and result tables
```

## Limitations

- The data is simulated. Real claims data would have more noise, long tails and reporting delays.
- Customers don't react to price: there's no elasticity, and nobody drops a module when its price rises.
- There's one year of pricing history, and there's no regulatory capital, reinsurance or investment income.
- A starter pack is "modules at least half the segment wants". Maternity is wanted by under half of young women, so it
  stays an add-on rather than part of their pack.

## Author

Phùng Ngọc Gia Hòa · [github.com/HoaPNG520](https://github.com/HoaPNG520)
