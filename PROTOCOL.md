# Evaluation protocol (written 2026-11-19, before any model was trained or the test origin was scored)

## Task
Binary, supervised, firm-level prediction. Input: everything a firm did on Prozorro in the three years up to an
origin date *T*. Target: the firm is named in an AMCU bid-rigging decision dated after *T* (within the label window),
and was not named in any decision dated on or before *T*.

## Split (temporal, no cross-validation)
| Role | Origin(s) *T* | Label window | Use |
|---|---|---|---|
| Train | 2018-12-31, 2019-12-31, 2020-12-31 | (T, T + 2y] | fit (development) |
| Validation | 2022-12-31 | (2022-12-31, 2024-12-31] | early stopping, hyper-parameter search, ensemble weight, calibration fit |
| Final fit | 2018–2022 (five origins) | (T, T + 2y] | refit of every selected model with fixed settings |
| **Test (locked)** | **2024-12-31** | (2024-12-31, 2026-09-21] | scored **once**, after all choices are frozen |

* Every label window used for model selection closes on or before the validation origin, and every label window
  used for fitting closes on or before the test origin (asserted in code).
* The test origin 2024-12-31 was **never evaluated** in any earlier version of this research (earlier work tested
  2022-12-31 and 2023-12-31 repeatedly). It is an untouched hold-out.
* Before test labels are read, the test score files are SHA-256-hashed into `outputs/logs/test_lock.json`.

## Primary comparison (pre-specified)
**CartelNet (D4) vs. logistic regression (B1)** on test PR-AUC (average precision). 95% CI from a 2,000-draw
bootstrap clustered by cartel (co-defendant components); one-sided p = share of draws with Δ ≤ 0.

## Secondary comparisons
All Holm-adjusted together: D4 vs LightGBM (B5); D4 vs activity-only LR (B0); D1 MLP, D2 Transformer and D3 GNN
vs B1; D3 vs D1 (does the graph help?); D4 vs D1; D4 vs its ablations A1 (no identity) and A2 (no graph); the
ensemble E1 vs B5; B5 vs B1.

## Metrics
PR-AUC (primary; base rate ≈ 1–3%), ROC-AUC, precision@k and lift@k (k = 50 … 1000), recall at 1%/5% of firms
screened, Brier score and expected calibration error (dev models, Platt-scaled on validation), audit-budget yield.

## Decision rule for "is deep learning justified?"
Deep learning is justified if the primary comparison's CI excludes zero **and** CartelNet is not worse than
LightGBM by more than 0.005 PR-AUC on test. If it beats LR but not LightGBM, the conclusion is that the gain is
non-linearity that boosted trees already deliver more cheaply, unless the ensemble E1 adds to LightGBM.
