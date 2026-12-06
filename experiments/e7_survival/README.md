# E7 · Survival: time-to-sanction with deep discrete-time hazard models

**Question.** Can a model say *when* a firm is sanctioned, not only *whether*? Does a deep hazard model beat classical survival baselines and the capstone's CartelNet classifier?

## Design
- **Unit and population.** A firm at origin T, with `seed_sanctioned == 0`. This is the capstone population, built from the capstone firm tables (`data.population`).
- **Time axis.** Quarters after T. The event is the firm's first AMCU bid-rigging decision after T (`first_post`, from `labels.decisions()` via the firm tables). Censoring is administrative, at the end of the label window.
- **Windows.**
  - Train origins 2018, 2019 and 2020: 8 quarters each (T+2y).
  - Validation, origin 2022-12-31: 8 quarters, to 2024-12-31.
  - Test, origin 2024-12-31: 7 quarters, to 2026-09-21. The last quarter is partial (83 days).
- **Features.** The 73 tabular screens (`ALL`) go through the capstone `Preprocessor`, which is fitted on the fitting panel only. The sequence and graph branches use the capstone `seq_<T>` and `graph_<T>` tensors.
- **Models.** Every model outputs a hazard h_ik for each quarter, and S_i(k) = ∏_{j≤k}(1 − h_ij).

| key | model |
|---|---|
| `lh_glm` | Discrete-time logistic-hazard GLM: logit h_k = a_k + x'b (one intercept per quarter, L2 via weight decay) |
| `cox` | Cox PH with an L2 penalty. Breslow partial likelihood on day-level times, implemented in torch with L-BFGS. Breslow baseline hazard is evaluated at the quarter edges. |
| `lh_mlp` | Nnet-survival logistic hazard. The capstone `TabEncoder` trunk (2×[Linear, LN, GELU, Dropout]) feeds a head that emits 8 per-interval hazard logits. |
| `lh_tabseq` | The same, with the BidSeq Transformer branch added (capstone `tabseq` architecture) |
| `lh_cartelnet` | The full CartelNet trunk (tab + R-GCN graph + BidSeq), with the hazard head (extra variant) |

- **Loss.** Per-firm discrete-time negative log-likelihood (Bernoulli over the quarters each firm is at risk), with no class weighting so that hazards stay calibrated.
- **Tuning (validation only).** Every model trains on 2018–20 and early-stops on **validation C-td**.
  - Random or small-grid search: GLM 6 trials, Cox λ ∈ {1e-4 … 0.3}, LH-MLP 12, LH-TabSeq 7, LH-CartelNet 4.
  - The search starts from the tuned capstone MLP and CartelNet configurations.
- **Test protocol (the capstone protocol).**
  - Three dev seeds produce the validation scores.
  - The model is then refit on 2018–22 for the median best epoch, with 3 seeds, and the hazard ensemble scores the test origin **once**.
  - Cox and the GLM are refit on 2018–22 too.
  - As a sensitivity check, the dev models (trained on 2018–20, no refit) are also scored on test.
- **Metrics.**
  - Antolini time-dependent concordance C-td.
  - Integrated Brier score (IBS), weighted by interval length. No IPCW is needed because all censoring happens at the window end.
  - PR-AUC of the cumulative incidence F_i(end) = 1 − S_i(7), with a paired Δ against CartelNet D4 on the same 40,798 test firms (`outputs/scores/test__D4_cartelnet.parquet`).
  - Calibration by decile of F_i(end).
  - Kaplan–Meier curves by predicted-risk group.
  - 95% CIs come from 1,000 draws of the capstone cluster bootstrap (`metrics.draws`; clusters are co-defendant components from `labels.clusters`).
  - CartelNet's score does not change over time, so its C-td equals Harrell's C.

## Results (test origin 2024-12-31: n = 40,798 firms, 911 first sanctions, base rate 2.23%)

| model | val C-td | **test C-td** [95% CI] | test IBS ×10³ [CI] | test PR-AUC [CI] | ΔPR-AUC vs CartelNet [CI] | recall@1% |
|---|---|---|---|---|---|---|
| Logistic-hazard GLM | 0.762 | 0.746 [0.726, 0.763] | 12.4 [11.2, 13.7] | 0.069 [0.058, 0.082] | +0.006 [−0.000, +0.013] | 6.0% |
| **Cox PH (L2)** | 0.762 | **0.770 [0.753, 0.785]** | 12.5 [11.2, 13.7] | **0.081 [0.067, 0.098]** | **+0.018 [+0.008, +0.031]** | 6.6% |
| LH-MLP (Nnet-survival) | 0.770 | 0.725 [0.705, 0.744] | 12.5 [11.2, 13.8] | 0.069 [0.058, 0.083] | +0.007 [+0.001, +0.014] | 6.3% |
| LH-MLP + BidSeq | 0.771 | 0.736 [0.716, 0.753] | 12.5 [11.2, 13.8] | 0.065 [0.055, 0.078] | +0.003 [−0.003, +0.009] | 5.7% |
| LH-CartelNet (selected on val) | **0.779** | 0.722 [0.701, 0.741] | 12.5 [11.2, 13.8] | 0.070 [0.057, 0.087] | +0.008 [+0.002, +0.016] | 7.6% |
| CartelNet D4 (static score) | 0.774 | 0.727 [0.708, 0.745] | — | 0.062 [0.053, 0.074] | — | 5.8% |
| No covariates (pooled KM) | — | 0.500 | 12.6 [11.3, 13.9] | 0.022 | — | — |

- **Paired C-td differences.**
  - LH-MLP − Cox = −0.046 [−0.058, −0.033].
  - LH-TabSeq − Cox = −0.035 [−0.046, −0.024].
  - LH-CartelNet − Cox = −0.049 [−0.062, −0.037].
  - None of the deep hazard models differs from CartelNet: Δ ≈ −0.006 to +0.009, and every CI contains 0.
- **Sensitivity: dev models without refit** (`testdev_no_refit` in `results.json`).
  - LH-MLP reaches PR-AUC 0.097 [0.074, 0.127] and C-td 0.758, against CartelNet-dev at 0.079 (Δ +0.018 [+0.008, +0.028]).
  - Cox (0.768) and the GLM (0.770) remain the best on C-td.
- **Calibration.** Every model under-predicts badly, at a level close to the no-covariate model.
  - Mean predicted 7-quarter cumulative incidence is 0.6–1.0%, against 2.23% observed.
  - The pooled training hazard implies about 1.0%. AMCU's rate of first decisions in 2025–26 is about twice the 2018–24 rate.
  - The ranking is monotone across deciles (fig 2): the top decile is at 8.2% observed for Cox, against 0.12% in the bottom decile.
  - IBS is therefore only about 1–2% better than the no-covariate model (fig 4). Most of the Brier score is the level shift, not discrimination.
- **Kaplan–Meier by risk group (fig 3), for the val-selected LH-CartelNet.**

  | risk group | cumulative incidence at 21 months [95% CI] | firms | events | predicted |
  |---|---|---|---|---|
  | top 1% | 16.9% [13.3, 20.5] | 408 | 69 | 5.2% |
  | top 1–5% | 8.0% [6.7, 9.3] | | | |
  | rest | 1.8% | | | |

  Its top-1% group is somewhat sharper than CartelNet's top 1% (13.0%, 53 events). The groups separate from the first quarter onwards.

## Interpretation
- **Survival framing works, but the deep models do not beat a well-regularised Cox model.** This holds on the test origin. Cox PH with a strong L2 penalty has the best test C-td (0.770) and PR-AUC (0.081). It is the only model whose ranking stays stable from validation to test, and it beats CartelNet's PR-AUC by +0.018 (paired CI excludes 0).
- **The deep hazard nets win on validation (0.770–0.779) and lose on test (0.72–0.74).** There are two causes:
  1. The nets reach their best validation score after 1–4 epochs. The fixed-epoch refit on 2018–22 is therefore noisy: the dev models scored on test without refit do better (LH-MLP PR-AUC 0.097).
  2. The 2025–26 shift in AMCU activity favours the smoother linear rankers. CartelNet shows the same refit drop (dev 0.079 → refit 0.062), so this is a property of the protocol and the period, not of the survival loss.
- **The hazard head adds a usable time dimension at no cost in ranking.** Every survival model matches or beats CartelNet's PR-AUC on the same firms. The cumulative/dynamic AUC (fig 4) shows that the Cox ranking is most informative 4–5 quarters ahead, while CartelNet's static score decays steadily with horizon.
- **Absolute risk levels are not transferable across enforcement regimes.** A model trained on 2018–22 under-predicts the 2025–26 sanction rate by a factor of about 2.5. Any use of predicted probabilities, as opposed to rankings, would need recalibration of the baseline hazard (intercepts) on recent data.

## Limitations
- There is one test origin with 911 events. The CIs for the C-td differences between deep models are about ±0.02.
- The validation C-td gaps used for selection (0.762 vs 0.779) are smaller than the val→test shift.
- Cox's selected λ = 0.3 sits at the edge of its grid. I did not extend the grid after seeing test.
- The tuning budgets are small: 4–12 trials. LH-CartelNet ran 4 trials of about 4 minutes on a shared GPU.
- The deep-model refits use 1–4 epochs. Seed averaging (3 seeds) only partly stabilises them.
- The last test interval is 83 days, not a full quarter. The networks reuse the hazard logit of quarter 7 for it, and IBS weights it by length.
- The event is the *first AMCU decision*. Its timing reflects AMCU's investigation pipeline, not the onset of collusion. "Never sanctioned" is not "innocent" (E6).
- Kaplan–Meier is used only for groups with administrative censoring, so it equals the empirical cumulative incidence. The Greenwood bands are not cluster-adjusted.

## Cost and runtime
- **VM.** `e7-survival`, n1-standard-8 + 1×T4 in **europe-west1-b**. All L4 zones and the europe-west2-a T4 were stocked out, and `a2-highgpu-1g` does not exist in europe-west1-b. Labels: `experiment=e7`.
- **Wall clock.** Up from 11:45 to 12:26 (≈ 41 min): setup about 6 min, then GPU work about 25 min, running GLM/Cox/MLP, TabSeq and CartelNet in parallel.
- **Cost.** Approximately **$0.5** (≈ $0.75/h), well under the $25 cap. The VM was deleted, and `instances list --filter=labels.experiment=e7` returns 0 items.
- **Local evaluation.** The bootstrap takes about 8 min on CPU.

## Files
- `e7.py`: survival data, hazard models, Cox, tuning and final stages (run on the VM).
- `evaluate.py`: metrics, bootstrap, figures and `results.json` (run locally).
- `create_vm*.sh`, `vm_setup.sh`, `vm_run.sh`: VM scripts.
- `capstone_tuning/`: copy of the tuned capstone configurations.
- `results.json`: all headline numbers, validation metrics, the no-refit sensitivity, decile calibration and KM groups.
- `figures/fig1_discrimination_test.png`: C-td, PR-AUC and IBS with CIs.
- `figures/fig2_calibration_test.png`: calibration by decile, and predicted vs observed incidence over time.
- `figures/fig3_km_risk_groups_test.png`: KM curves by risk group, for the selected model and CartelNet.
- `figures/fig4_time_dependent_test.png`: Brier skill and cumulative/dynamic AUC by quarter.
- `preds/*.npy`: survival matrices (n_pop × K), row-aligned to `population(T)`, with no identifiers.
- `logs/`: tuning trials, training histories, run logs.
