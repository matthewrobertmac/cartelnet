# E6 · Positive–unlabelled learning (nnPU)

**Question.** The capstone treats every firm that AMCU has not sanctioned as a negative. Many of those firms are
cartel members that were never caught, so they are really *unlabelled*. Does a loss that treats them that way
(non-negative PU risk, Kiryo et al. 2017) rank firms better than BCE?

## Design

**Setting (censoring PU).** At each origin every firm in the screened population is a draw from the marginal
p(x). The labelled set P is the firms sanctioned in the label window. Under SCAR (labelled at random given
y = 1, with label frequency c = P(s=1 | y=1)) the class prior is π = base rate / c. Training base rate
(2018–20) = 1.19 %. So c ∈ {1, 0.5, 0.25, 0.1} gives π ∈ {1.19 %, 2.38 %, 4.76 %, 11.9 %}.

**Losses** (`pu.py`, on logits, logistic surrogate). U is the whole mini-batch (labelled firms included) and
P is its labelled firms:

| loss | risk minimised per batch |
|---|---|
| uPU (du Plessis 2015) | π·E_P softplus(−z) + [E_U softplus(z) − π·E_P softplus(z)] |
| nnPU (Kiryo 2017) | same, with the bracket clamped at 0. When it falls below −β (β = 0), the step instead does gradient ascent on it (γ = 1). |
| nnPU‑w (added) | nnPU with the positive term multiplied by the capstone's `pos_weight` = √(n_neg/n_pos). This is the PU analogue of CartelNet's tuned `bce_pw` loss. |
| BCE control | the tuned capstone loss: `bce` for the MLP, `bce_pw` for CartelNet |

Sanity check: with c = 1 and π equal to the empirical rate, uPU equals BCE exactly. On a batch with a
different positive share it is a *prior-normalised* BCE: the positive term is averaged over the batch's
positives and weighted by the fixed π.

**Protocol.** This is the capstone `final.py` protocol, reusing `capstone.dl.fit` and `predict` unchanged. Only
`capstone.dl.loss_fn` is wrapped.
- **Architectures:** the tuned `mlp` and `cartelnet` configs from `outputs/tuning`.
- **Development fits:** train origins 2018/19/20, early stopping on validation 2022 PR-AUC (patience 4,
  ≤ 25 epochs), seeds SEED+100..102. **c is chosen per loss by mean validation PR-AUC.**
- **Refit:** 2018–22 panel at the median dev best epoch, 5 seeds (SEED+200..204), π re-derived from the
  2018–22 base rate (1.157 %), and the mean logit scores test 2024 once.
- **Non-deep PU baseline:** PU-bagging LightGBM (Mordelet & Vert 2014, `pu_bagging.py`). Each of 15 bags
  trains all positives against K random unlabelled firms. The grid is K/n_P ∈ {1, 3, 10} × num_leaves ∈ {7, 31},
  with rounds early-stopped on validation. The refit on 2018–22 scales the rounds, and the logit of the bag mean
  is the score.
- **Evaluation** (`analyze.py`): test PR-AUC with 95 % cluster-bootstrap CIs (B = 2000; `capstone.metrics.draws`
  over `capstone.labels.clusters`, the co-defendant components). The paired ΔPR-AUC is computed on the same
  bootstrap draws against the capstone's BCE-trained D1 MLP and D4 CartelNet, and against this experiment's own
  BCE control.

- **Compute.** CartelNet ran on its own VM (`dlcap-e6`, n1-standard-8 + T4, europe-west4-c; L4 and A100 were
  out of stock in europe-west4-b/c). The MLP and PU-bagging ran on the local Mac.

**Deviations (time budget).** CartelNet uPU at c = 0.25 was dropped. uPU at c = 1 was not run separately for
CartelNet, because it is identical to nnPU at c = 1: the correction never fires. The CartelNet PU refits use 3
seeds; the BCE control and all MLP refits use 5. The positive-weighted nnPU‑w was added (c ∈ {0.5, 1}) after the
first CartelNet results, to separate "PU objective" from "losing `pos_weight`".

## Results

Test 2024: 40,798 firms and 911 sanctioned (base rate 2.23 %). PR-AUC uses a cluster bootstrap with B = 2000.
All E6 rows are refits on 2018–22, scored once.

**Validation (2022) PR-AUC, mean ± sd over 3 dev seeds** (c selected on this table):

| | BCE control | c = 1 | c = 0.5 | c = 0.25 | c = 0.1 |
|---|---|---|---|---|---|
| MLP nnPU | 0.0541 ± 0.0005 | **0.0569** ± 0.0006 | 0.0565 | 0.0558 | 0.0559 |
| MLP uPU | | **0.0569** | 0.0565 | 0.0558 | 0.0553 |
| CartelNet nnPU | **0.0545** ± 0.0018 | 0.0437 | **0.0467** | 0.0452 | 0.0458 |
| CartelNet uPU | | (= nnPU) | 0.0475 | – | **0.0490** |
| CartelNet nnPU‑w | | **0.0466** | 0.0458 | – | – |

**Test (2024) PR-AUC [95 % CI] and paired Δ on the same bootstrap draws:**

| model | PR-AUC | ROC-AUC | P@100 | Δ vs D1 / D4 (paired) | Δ vs own BCE control |
|---|---|---|---|---|---|
| D1 MLP (capstone, BCE) | 0.0686 [0.058, 0.082] | 0.742 | 0.13 | – | |
| D4 CartelNet (capstone, BCE‑pw) | 0.0624 [0.053, 0.074] | 0.729 | 0.10 | – | |
| B5 LightGBM (capstone) | 0.0887 [0.071, 0.113] | 0.760 | 0.30 | – | |
| E6 MLP BCE control | 0.0683 [0.058, 0.082] | 0.740 | 0.14 | −0.0002 [−0.002, +0.001] vs D1 | – |
| **E6 MLP nnPU (c = 1, selected)** | 0.0675 [0.057, 0.081] | 0.733 | 0.13 | −0.0011 [−0.004, +0.002] vs D1, p = 0.53 | −0.0008 [−0.003, +0.002] |
| E6 MLP uPU (c = 1, selected) | identical to nnPU (correction inactive) | | | | |
| E6 MLP nnPU (c = 0.5, best c < 1) | 0.0682 [0.057, 0.082] | 0.734 | 0.14 | −0.0004 [−0.003, +0.003] vs D1 | −0.0001 [−0.003, +0.003] |
| E6 CartelNet BCE control | 0.0687 [0.057, 0.083] | 0.749 | 0.17 | +0.0063 [+0.001, +0.013] vs D4 | – |
| **E6 CartelNet nnPU (c = 0.5, selected)** | 0.0481 [0.040, 0.060] | 0.673 | 0.16 | **−0.0143 [−0.022, −0.004] vs D4, p = 0.009** | −0.0206 [−0.032, −0.008] |
| E6 CartelNet uPU (c = 0.1, selected) | 0.0455 [0.038, 0.056] | 0.668 | 0.13 | −0.0169 [−0.025, −0.007] vs D4 | −0.0232 [−0.035, −0.011] |
| E6 CartelNet nnPU‑w (c = 1, selected) | 0.0423 [0.036, 0.050] | 0.673 | 0.09 | −0.0201 [−0.028, −0.013] vs D4 | −0.0264 [−0.038, −0.016] |
| **E6 PU-bagging LightGBM** (K = 1·n_P, 31 leaves) | 0.0903 [0.075, 0.111] | 0.777 | 0.25 | +0.0015 [−0.009, +0.011] vs B5; +0.028 [+0.016, +0.042] vs D4 | |

**c-sensitivity on test** (dev models, ensemble of 3 seeds; `c_sensitivity.csv`, Fig. 1). MLP: BCE 0.096;
nnPU from c = 1 to c = 0.1 gives 0.088, 0.088, 0.092, 0.094. CartelNet: BCE‑pw 0.074; nnPU 0.053–0.062; uPU
0.055 (c = 0.5) and 0.062 (c = 0.1). No c beats the BCE control on test, and the ordering of c on validation does
not carry over to test. For the MLP, validation picks c = 1 while test (dev models) slightly prefers c = 0.1.
Every gap is within one seed sd.

**Implied P(collusion)** (Fig. 3, `calibration.csv`). The PU models output a class posterior whose mean tracks
the assumed π. On test firms, for the MLP, the mean σ(z) is 0.8 % at c = 1, 1.7 % at c = 0.5, 3.2 % at c = 0.25
and 8.4 % at c = 0.1 (π = 1.2, 2.4, 4.8 and 11.9 %). At c = 0.1, 2.6 % of test firms get P(collusion) > 0.5. Under
BCE, no firm does.

Converted back to the labelled scale (c·σ), all MLP variants are close to each other: ECE across deciles is 0.014
for every c, against 0.017 for BCE. The top decile is under-predicted (observed 8 % against predicted 3–4 %),
because the 2024 test population is sanctioned at about twice the 2018–20 training rate (2.2 % vs 1.2 %).
CartelNet's BCE‑pw scores over-predict, as `pos_weight` intends (top decile 20 % predicted vs 7.5 % observed). Its
PU versions are better calibrated in level (ECE 0.012–0.016 vs 0.031) but rank worse.

The level of "P(collusion)" is therefore set by the assumed c and is not learned. The data cannot tell c = 1 from
c = 0.1 (see below), so the probability of collusion is only as credible as the assumption about AMCU's detection
rate.

## Interpretation

1. **Under SCAR, PU cannot change the ideal ranking.** If labels are missing completely at random,
   P(s=1|x) = c·P(y=1|x), so a perfect BCE model and a perfect PU model rank firms identically. PU can only help
   through finite-sample effects: implicit reweighting, or the non-negativity guard against overfitting. It helps
   more directly when labelling is *not* SCAR. The results fit this: no PU variant beats its BCE control on test.
   Ranking metrics on PU-labelled validation data also cannot identify c, because every c gives the same ideal
   ranking. Choosing "c on validation" therefore only chooses an optimisation setting.
2. **MLP: a validation gain that does not transfer.** The PU objectives raise validation PR-AUC from 0.054 to
   0.057, including at c = 1. At c = 1 the loss *is* BCE except that the positive risk is averaged within each batch
   and weighted by a fixed π, so the gain is a variance/reweighting effect, not PU. On test it disappears
   (Δ = −0.001, CI includes 0). This is the selection-on-validation optimism the capstone already documents for
   small validation gains.
3. **CartelNet: PU losses are harmful.** All PU variants lose 0.014–0.020 PR-AUC against D4, significantly, and
   0.021–0.026 against the E6 BCE control, which reproduces D4 in this pipeline (0.069 vs 0.062).
   - Losing `pos_weight` is part of the cause: unweighted nnPU at c = 1 is the worst on validation.
   - Re-adding it (nnPU‑w) does not recover the gap.
   - The non-negative correction fires in 4–15 % of CartelNet steps (against < 5 % for the MLP), so the
     large-batch, full-graph model does overfit towards a negative unlabelled risk.
   - The correction is not the cause, though: uPU, which has no correction, is just as poor. The prior-normalised
     PU objective simply suits CartelNet's tuned optimisation setting (lr 1e-3, batch 2048, about 1–4 epochs) worse
     than BCE‑pw does. Training is also noisier: best epochs 1–7, and the validation seed sd is about twice that of
     BCE.
4. **PU-bagging LightGBM ties LightGBM.** It scores 0.090 against 0.089, with the paired CI including 0, and it
   stays the strongest model overall. Balanced bags (K = n_P) were chosen on validation. Bagging is a robust way to
   handle unlabelled positives in trees, but here it acts as an ensemble of balanced-subsample LightGBMs, with no
   measurable PU benefit.

**Bottom line.** Treating never-sanctioned firms as unlabelled does not improve ranking on this data. The
capstone's BCE framing is adequate for ranking. The PU view is still useful for **interpretation**: the score
should be read as P(sanctioned) = c·P(collusion), and the implied collusion probability scales as 1/c with an
unidentified c. This argues for reporting ranks or labelled-scale probabilities, not "probability of collusion".

## Limitations

- **SCAR is implausible.** AMCU detection depends on size, region, buyer complaints and DASU monitoring. A
  selection-aware PU model (propensity e(x), e.g. SAR-EM) would be the real test. It needs an exposure model that
  this experiment does not have.
- **π is assumed, not estimated.** Possible estimators are TIcE, or KM2 on the dev panel.
- **Lighter replication for CartelNet PU.** Validation selection used 3 seeds; refits used 3 seeds for the
  CartelNet PU models (5 elsewhere). The uPU grid has no c = 0.25 point for CartelNet.
- **β and γ of nnPU are fixed** at Kiryo's defaults (0, 1). The tuned configs were tuned for BCE. A PU-specific
  learning-rate or batch-size search might narrow the CartelNet gap, but it is unlikely to reverse it, given point 1.
- **The test label window is 21 months** (vs 24), and the test population has twice the training base rate, so
  absolute calibration is confounded by drift.

## Cost and runtime

The VM ran about 1 h 50 min (11:45–13:35 local): n1-standard-8 + T4 at about $0.75/h, so **≈ $1.5**. It was
deleted, and `instances list --filter=labels.experiment=e6` returns 0 items.

| job | runtime | where |
|---|---|---|
| CartelNet dev | 24 fits, about 2–8 min each (two jobs shared the GPU) | VM |
| CartelNet refits | 14 fits | VM |
| MLP | 27 dev fits + 20 refits, about 30 min | local (MPS) |
| PU-bagging | 20 min | local (CPU) |

## Files

- **Code:** `pu.py` (losses, dev and final stages), `pu_bagging.py`, `choose.py` (c selection, validation only),
  `analyze.py` (the single test evaluation and the figures).
- **Inputs:** `configs/` (copies of the tuned capstone configs).
- **Results:** `results.json`, `test_metrics.csv`, `test_paired.csv`, `c_sensitivity.csv`, `calibration.csv`.
- **Figures:** `figures/fig1_c_sensitivity.png`, `fig2_test_prauc.png`, `fig3_score_distributions.png`,
  `fig4_calibration.png`.
- **Logs:** `logs/` (per-variant dev and final JSON with training histories, and run logs).
- **Scores:** `scores/*.npy`, logits in population row order with no identifiers.
