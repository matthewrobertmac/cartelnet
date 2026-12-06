# E8 · Overcharge regression: do high-risk firms win at inflated prices?

**Short answer: no robust overcharge, with at most about 1% at the very top.** Lots awarded in 2025–26 to firms that CartelNet flagged at the 2024-12-31 origin
show no price premium over a deep fair-price benchmark that is economically or statistically distinguishable from zero.
After buyer and market-cell fixed effects the estimate is **+0.49% [−0.07, +1.13]** for the top 1% of firms and **+0.03%
[−0.19, +0.26]** for the top 5% (95% CIs, bootstrap clustered by buyer). The flagged firms do show the collusion *screens*
(fewer rival bids, lower bid dispersion), and they show a premium of about 1% on contested lots. That premium disappears once
the number of bidders is held fixed. This validation is independent of AMCU, and on prices it is a null result that bounds any
average overcharge to about 1%. It is not evidence that the flagged firms are innocent.
The one exception: when the benchmark is fitted **without** the lots that flagged firms won, the top 1% shows a significant
**+1.19% [+0.60, +1.86]** premium. That premium also vanishes when the number of bidders is held fixed (+0.15%). So there is a
small overcharge at the very top of the ranking, carried through reduced competition, and part of it is absorbed when the
benchmark learns from cartel-affected markets.

## Design
**Unit.** One awarded lot in a competitive procedure (belowThreshold, aboveThreshold*, priceQuotation, requestForProposal,
defense variants), built from the capstone's cleaned `bids.parquet` (`code/prep.py`). Lots were kept only if they had exactly
one winning bid (`won = 1` from active awards) with a price, a positive estimate (`lot_value`, UAH), and a winning bid / estimate
ratio between 0.05 and 3 (the capstone's plausibility filter). Framework selections, ESCO and competitive dialogues were dropped
because their prices are not comparable with the estimate. The target is y = log(winning bid / estimate).

**Fair-price models** (`code/train_fair.py`, L4 GPU). There are two feature sets, because competition is a mechanism and not
just a confounder:
- *no comp.* (primary): design covariates fixed before bidding. These are entity embeddings for CPV at 2, 3, 4 and 5 digits,
  buyer region, procedure, buyer kind, category, a 20-quantile size band, year and month, plus log estimate and log lots in the
  tender.
- *bidders fixed*: the same covariates plus the number of priced bids and of bidders (embedding plus logs).

The learners are an MLP (embeddings → 512-256-128, BatchNorm, GELU, dropout 0.1, AdamW, cosine schedule, MSE, mean of 3 seeds)
and LightGBM (native categoricals, early stopping).

**Protocol.** Development fit on 2016–2023 (2.13M lots). The epoch or round count was chosen on the **2024 holdout** (381k lots).
The models were then refit on 2016–2024 (2.51M lots) and used to predict every 2025–26 lot. Years 2025–26 map to the 2024
level, so any common shift is absorbed by the fixed effects.

**Fitting sample: all pre-2025 lots, including those won by later-flagged firms.** This keeps the benchmark independent of any
risk scorer, so CartelNet, LightGBM and logistic regression are judged against the same yardstick. It is also conservative: if
flagged firms overcharged before 2025, the benchmark partly learns their prices and the measured premium shrinks toward zero. As
a robustness check, the benchmark was refit excluding every lot won by a CartelNet top-5% firm (1,991 firms, 244k pre-2025 lots).

**Risk groups.** Test-origin (2024-12-31) scores for 40,798 firms from `outputs/scores/test__{D4_cartelnet,B5_lightgbm,B1_logreg}`,
converted to percentile ranks. A lot is "flagged" if its winner is in the top 1%, 5% or 10%. The comparison group is all other
2025–26 lots, including lots won by unscored firms (15.4% of lots; their winners are outside the capstone's screened population).

**Comparison** (`code/analyze.py`). premium = y − ŷ. The coefficient on the flagged indicator is estimated by
Frisch–Waugh–Lovell under four specifications:
1. raw difference;
2. CPV2 × region × procedure × size-quintile cell fixed effects;
3. buyer fixed effects;
4. buyer + cell fixed effects (alternating projections). This is the primary specification.

The 95% CIs come from 1,000 bootstrap draws that resample buyers (19,144 buyers). The dose-response is the mean premium, after
buyer + cell fixed effects, in each risk decile.

## Data counts
| | lots |
|---|---|
| awarded competitive lots, 2016 – 2026-04 | 3,137,164 |
| development fit (2016–2023) / 2024 holdout / refit (2016–2024) | 2,127,028 / 381,295 / 2,508,323 |
| out-of-sample lots (event date 2025-01-01 … 2026-09-21; bids data end 2026-04-17) | 628,841 (19,144 buyers) |
| with a scored winner | 532,013 (84.6%) |
| won by CartelNet top 1% / top 5% / top 10% | 8,073 / 55,601 / 121,368 |

## Fair-price model quality (R²)
| model | 2024 holdout (dev fit) | 2025–26 (refit) |
|---|---|---|
| MLP, no comp. | 0.174 | 0.164 |
| LightGBM, no comp. | 0.167 | 0.164 |
| MLP, bidders fixed | **0.389** | **0.403** |
| LightGBM, bidders fixed | 0.389 | 0.403 |

The entity-embedding MLP matches or slightly beats LightGBM. On the 2024 holdout its MAE is 0.134 vs 0.142 without competition
and 0.104 vs 0.107 with it. Competition is by far the strongest predictor: R² roughly doubles when the number of bidders is
included. Most of the variance in winning discounts is idiosyncratic to each lot, which caps what any benchmark can explain.

## Results: premium of flagged winners vs all other winners (%, 95% CI clustered by buyer)
MLP fair price unless stated otherwise. "no comp." = benchmark without the number of bidders.

| scorer | group | lots | raw diff, no comp. | buyer+cell FE, no comp. | raw diff, bidders fixed | buyer+cell FE, bidders fixed | LightGBM fair price, buyer+cell FE, no comp. |
|---|---|---|---|---|---|---|---|
| CartelNet D4 | top 1% | 8,073 | -0.59 [-1.09, -0.06] | +0.49 [-0.07, +1.13] | -0.27 [-0.68, +0.16] | +0.38 [-0.06, +0.86] | +0.39 [-0.17, +1.04] |
| CartelNet D4 | top 5% | 55,601 | -0.61 [-0.92, -0.32] | +0.03 [-0.19, +0.26] | -0.55 [-0.77, -0.32] | -0.12 [-0.30, +0.09] | -0.05 [-0.27, +0.18] |
| CartelNet D4 | top 10% | 121,368 | -0.39 [-0.62, -0.16] | -0.12 [-0.31, +0.07] | -0.55 [-0.73, -0.36] | -0.40 [-0.56, -0.25] | -0.11 [-0.29, +0.08] |
| LightGBM B5 | top 1% | 40,519 | -0.21 [-0.52, +0.11] | +0.22 [-0.03, +0.49] | -0.04 [-0.26, +0.20] | +0.22 [+0.03, +0.44] | +0.23 [-0.03, +0.50] |
| LightGBM B5 | top 5% | 191,846 | -0.51 [-0.70, -0.31] | -0.67 [-0.86, -0.50] | -0.51 [-0.65, -0.36] | -0.69 [-0.84, -0.55] | -0.60 [-0.78, -0.42] |
| LightGBM B5 | top 10% | 271,746 | -0.12 [-0.31, +0.08] | -0.22 [-0.39, -0.03] | -0.22 [-0.35, -0.07] | -0.34 [-0.47, -0.20] | -0.14 [-0.30, +0.05] |
| LogReg B1 | top 1% | 34,895 | +0.10 [-0.25, +0.46] | +0.53 [+0.28, +0.79] | -0.29 [-0.57, +0.00] | -0.20 [-0.41, +0.03] | +0.41 [+0.15, +0.67] |
| LogReg B1 | top 5% | 98,983 | -0.57 [-0.80, -0.31] | -0.21 [-0.44, +0.06] | -0.62 [-0.80, -0.43] | -0.46 [-0.64, -0.27] | -0.23 [-0.46, +0.03] |
| LogReg B1 | top 10% | 139,385 | -0.48 [-0.68, -0.27] | -0.16 [-0.33, +0.04] | -0.56 [-0.72, -0.39] | -0.37 [-0.52, -0.21] | -0.15 [-0.33, +0.04] |

**Robustness (CartelNet, buyer + cell FE)**
| variant | top 1%, no comp. | top 1%, bidders fixed | top 5%, no comp. | top 5%, bidders fixed |
|---|---|---|---|---|
| primary: benchmark fit on all pre-2025 lots | +0.49 [-0.07, +1.13] | +0.38 [-0.06, +0.86] | +0.03 [-0.19, +0.26] | -0.12 [-0.30, +0.09] |
| benchmark fit excluding CartelNet top-5% winners | +1.19 [+0.60, +1.86] | +0.15 [-0.28, +0.65] | +0.10 [-0.13, +0.33] | -0.18 [-0.37, +0.02] |
| contested lots only (≥ 2 priced bids; 3,187 / 25,882 flagged lots) | +1.54 [+0.51, +2.64] | +0.48 [-0.37, +1.39] | +0.81 [+0.49, +1.18] | +0.15 [-0.14, +0.48] |

**Mechanism and screens (CartelNet top 5% vs others, buyer + cell FE)**
- Number of priced bids: **−1.9%** [−2.7, −1.1] (log points). Flagged firms face slightly fewer rivals.
- Single-bidder share: −1.3 pp [−2.0, −0.6]. They are *less* often alone, so they do not win by being the only bidder.
- Coefficient of variation of the bids (lots with ≥ 3 bids): **−0.50 pp** [−0.63, −0.37], against a mean of 9.5%. Bids are about
  5% less dispersed, which is the direction of the Imhof collusion screen. Logistic regression's top 5% shows the same pattern
  more strongly (−8% bids, −1.4 pp CV).

**Dose-response** (Fig. 1). The premium does not rise with the risk decile. With buyer + cell fixed effects the decile means
range from −0.65% to +1.17%, follow no monotone pattern, and are similar for all three scorers. Decile 10 is −0.08%
[−0.20, +0.05], and lots won by unscored firms sit at −0.76%.

**Without a model.** On the raw log price ratio, CartelNet's top 1% win at a **4.9%** higher price-to-estimate ratio
[+3.2, +6.8]. That gap disappears with cell fixed effects (−0.7%) and with the fair model. The flagged firms are concentrated in
CPV, region and procedure cells where discounts are small, and within those cells their prices are typical.

**Implied UAH (heavy caveats).** CartelNet top-1% winners won 116.0bn UAH across 8,073 lots in 2025–26. A +0.49% premium
implies about **0.57bn UAH** [−0.08, +1.30]. The top 5% won 308.7bn UAH, implying **0.09bn UAH** [−0.60, +0.79]. Both
intervals include zero. With the exclusion-fit benchmark, the top 1% premium is +1.19%, implying about 1.4bn UAH
(0.7–2.1bn). The upper bounds, about 1.3bn and 0.8bn UAH, are the most useful numbers here: they are the largest
average overcharge the data are consistent with.

## Interpretation
- CartelNet's flags, learned only from AMCU sanctions, **do not translate into a measurable average price premium** in the
  21 months after the origin. This holds for all three scorers. LightGBM's top 5% even wins about 0.7% *cheaper*.
- The positive estimates are small (≤ 1.5%) and appear only for the top 1% or on contested lots, and only without the
  competition control. They are clearest when the benchmark excludes the lots that flagged firms won (+1.2%) and on contested
  lots (+1.5% for the top 1%, +0.8% for the top 5%). Holding the number of bidders fixed removes them. That is consistent with the textbook
  mechanism, where cartels raise prices by thinning competition rather than by bidding high against a full field. It is equally
  consistent with selection into thin markets.
- The screens (fewer bids, lower bid CV) do move in the collusion direction. Flagged firms therefore look *behaviourally* like
  the AMCU's cartels, even though their prices do not stand out.
- Prozorro caps bids near the estimate, and the estimate is set by the buyer, often from previous contract prices. A cartel
  that has captured a market inflates the estimate as well as the bid, which no ratio-to-estimate test can see. A null on this
  target is therefore weak evidence against overcharging.

## Limitations
- **Association, not causation.** Flags are not randomly assigned. Fixed effects remove buyer and market composition, not
  unobserved lot difficulty.
- The target is relative to the buyer's own estimate, not to a market price. Unit prices are not in the bundle, so the
  unit-price robustness check from the spec was not possible.
- The benchmark is fitted on the same markets that cartels operate in. The exclusion refit addresses this only for firms
  that the 2024 scorer already identifies.
- Bids data end on 2026-04-17, so out-of-sample covers about 15.5 months, not 21.
- 15% of 2025–26 winners are unscored and sit in the comparison group. Within-scored comparisons are the decile figure.
- The cell fixed-effects bootstrap treats the demeaned values as fixed (exact for buyer FE, approximate for cells). Clustering
  is by buyer only; correlation within a firm across buyers is not modelled.
- The UAH figures apply a single average log premium to total won value. They are illustrative, not damages.

## Files
- `code/prep.py` builds the lot table (duckdb, local). `code/train_fair.py` fits the fair-price models (GPU).
  `code/analyze.py` produces the estimates, bootstrap, deciles, mechanism and UAH figures. `code/figures.py` draws the
  figures. `code/make_results.py` assembles the results. `code/vm_up.sh` creates the VM.
- `results.json`: headline numbers, all 180 estimates, robustness checks, mechanism, UAH and deciles. `logs/`: training and
  analysis logs, `train_report_*.json`.
- Figures: `fig1_dose_response.png` (decile dose-response, three scorers, with and without the competition control),
  `fig2_premium_distribution.png`, `fig3_fair_model_diagnostics.png` (learning curves, holdout calibration, R²),
  `fig4_estimates_by_spec.png` (all specifications).
- No firm or buyer identifiers appear in any output. Intermediate tables with identifiers stayed in a scratch directory.

## Cost and runtime
One g2-standard-8 + 1×L4 VM in asia-southeast1-b. asia-northeast1-a and asia-east1-a were stocked out. The VM was up from
11:43 to 12:23 local (about 40 min) and was deleted, which `instances list --filter=labels.experiment=e8` confirms with 0
items. Estimated cost is **under $1**, at about $1/h for the VM plus disk. GPU time: main fit about 14 min, exclusion refit
about 14 min. Local CPU: data prep 13 s, analysis 2.5 min per benchmark. Total wall-clock about 55 min.
