# E4 · Tender-level risk classifier: a set Transformer over the bids in a lot

**Question.** Which *lots* look like AMCU-defined cartel lots, as opposed to which firms? And does a permutation-invariant
Transformer over the bids beat gradient boosting on lot screens plus aggregated bidder features?

**Short answer.** Partly. Bidder history makes lots predictable: on 2022–23 test lots the best models reach about 5–6× the base
rate in PR-AUC. The set Transformer did **not** beat LightGBM on test. It scored 0.037 PR-AUC against LightGBM's 0.044, a paired
Δ of −0.007 with 95% CI [−0.016, +0.000]. The Transformer's large validation advantage (0.180 vs 0.069) turned out to come
from recognising cartels that were already labelled in training, not from finding new ones. Classic lot screens alone (CV, RD,
spread, pct_diff, n bidders) carry almost no signal for this label.

## Design
| | |
|---|---|
| Unit | a lot (`tender_hash_id` × `lot_id`) with ≥ 2 distinct bidders, dated 2018-01 to 2026-09 (1,734,669 lots) |
| Label | y = 1 if ≥ 2 of the lot's bidders are named in the **same** AMCU decision (`dec_id`, v3.5 register, only 8/10-digit codes) dated in (lot date, lot date + 3 y]. Annulled decisions count, as in the capstone's `first_any` label. |
| Split (event date) | train 2018–2020: 662,660 lots, 8,216 positives (1.24%) · val 2021: 286,936 lots, 837 positives (0.29%) · **test 2022–2023: 238,814 lots, 1,809 positives (0.76%)** · 2024–26 lots are scored descriptively only, because their follow-up is truncated |
| Leak guard | No sanction information enters any feature, past or future. Firm, firm×buyer and pair histories use only bids on days **strictly before** the lot's day. Identity links count only if `first_date` ≤ lot date. Decisions are used only for the label. |
| Bid token (28 features) | won, disqualified, log rel-to-min, log rel-to-estimate (+ missing flags), price-rank fraction, cheapest, log amount, log #docs, same region as buyer, firm scale. **History:** prior bids, wins, win rate, DQ rate, new-firm flag, days active, prior bids and wins at the same buyer, prior co-bids with the other bidders in the lot (sum, max, share), and identity-linked share and count |
| Pairwise attention bias (11 features) | log prior co-bids of (i, j), prior wins of i when bidding with j and the reverse, 6 identity-link kinds (address, email, file, file_tender, person, phone; first_date ≤ lot date), any link, self flag. A small MLP maps these to one additive bias per head per layer. |
| Lot context | log value, log n bidders, Imhof screens (CV, spread, kurtosis, skew, sd_losers, pct_diff, RD, any_dq, winner_not_cheapest), plus embeddings for procedure, CPV-2 and region |
| Set Transformer | Token MLP → 2–3 pre-LN encoder blocks with **no positional encoding**. Attention gets the pairwise bias. Then attention pooling (one learned seed, PMA-style) + max pooling + context → MLP → logit. Trained with BCE, AdamW and OneCycle for ≤ 12 epochs, early-stopped on val PR-AUC. Lots are batched by bidder count, so no padding is needed. |
| Tuning (val only) | Grid over d ∈ {64, 128}, layers ∈ {2, 3}, lr ∈ {1e-3, 3e-4}. Best: d = 128, 2 layers, lr 3e-4 (val AP 0.147, single seed). Final model = mean of 3 seeds. Ablations: no pair bias (2 seeds), and bid-only with history and pair features removed (2 seeds). |
| Baselines | **LightGBM** and **logistic regression** on screens + context + aggregated bidder features (mean/max/min/std of all 28 token features over the lot's bidders, winner's history, and pair aggregates: max/mean co-bids, co-bid share, "rotation" share, and identity-link share by kind; 144 features). Also screens-only variants (11 features). LightGBM was tuned on val over 4 configurations; the best had 127 leaves, lr 0.1 and 878 rounds. LR C ∈ {0.01, 0.1, 1}. |
| Inference | Full val and test populations, no sampling. 95% CIs come from a **bootstrap clustered by buyer** (1,000 draws, 17,433 buyer clusters in test). Paired Δs use the same draws. |

## Results (test 2022–23, evaluated once)
| model | PR-AUC [95% CI] | ROC-AUC [95% CI] | P@100 | P@250 | P@1000 | recall@5% |
|---|---|---|---|---|---|---|
| **Set Transformer** (3-seed mean) | **0.037** [0.032, 0.044] | 0.808 [0.793, 0.825] | 0.12 | 0.10 | 0.064 | 0.32 |
| Set Transformer, no pair bias | 0.045 [0.038, 0.055] | 0.813 [0.797, 0.829] | 0.26 | 0.15 | 0.098 | 0.31 |
| Set Transformer, bids only (no history) | 0.013 [0.011, 0.014] | 0.664 [0.647, 0.682] | 0.00 | 0.00 | 0.009 | 0.11 |
| **LightGBM**, screens + aggregated bidders | **0.044** [0.036, 0.056] | 0.799 [0.785, 0.815] | 0.29 | 0.18 | 0.105 | 0.29 |
| Logistic regression, screens + aggregated bidders | 0.013 [0.011, 0.016] | 0.620 [0.600, 0.640] | 0.00 | 0.02 | 0.045 | 0.13 |
| LightGBM, screens only | 0.012 [0.011, 0.013] | 0.616 [0.599, 0.630] | 0.01 | 0.02 | 0.015 | 0.10 |
| Logistic regression, screens only | 0.019 [0.016, 0.022] | 0.678 [0.656, 0.698] | 0.02 | 0.02 | 0.033 | 0.19 |

The base rate is 0.0076. Paired ΔPR-AUC (Set Transformer − other), buyer-clustered:
- vs LightGBM: −0.007 [−0.016, +0.000]
- vs no-bias Transformer: −0.008 [−0.015, −0.003]
- vs bid-only: +0.024 [+0.020, +0.031]
- vs LR full: +0.024 [+0.020, +0.030]
- vs screens-only LightGBM: +0.025 [+0.021, +0.032]

LightGBM full − screens-only = +0.032 [+0.024, +0.044].

By test year, PR-AUC for Set Transformer / LightGBM is 0.048 / 0.033 in 2022 and 0.043 / 0.052 in 2023.

**Validation versus test, and "seen" cartels.** On val the Transformer looked far ahead: 0.180 vs 0.069 for LightGBM, with
P@100 of 0.78. The reason is that **41% of val positives** (and 16% of test positives) belong to an AMCU decision that already
labelled positive training lots. In other words, the same cartel was bidding in both periods. If those "seen-cartel"
positives are dropped and all negatives kept (`unseen_cartel_analysis.json`, 500 buyer-clustered draws):
- **Val:** Transformer 0.0073, LightGBM 0.0084 (base 0.0017).
- **Seen-cartel positives on val:** Transformer 0.386, LightGBM 0.114.
- **Test, unseen cartels:** Transformer 0.026 [0.023, 0.030] vs LightGBM 0.034 [0.027, 0.045], base 0.0063; paired Δ −0.008 [−0.018, −0.002].

So the Transformer is much better at re-identifying an ongoing cartel from its pairwise co-bidding fingerprint. LightGBM
generalises slightly better to new ones. Selecting models on a val year with many seen cartels therefore rewarded the wrong
behaviour.

**CartelNet comparison (descriptive only).** CartelNet's test-origin firm scores are from the 2024-12-31 origin, so they are
compared only on lots dated 2025-01 to 2026-09: 341,656 lots, 4,825 positives so far, base 0.014. Follow-up is at most
21 months. 98% of these lots have at least one scored bidder; on average 84% of a lot's bidders are scored, and unscored bidders
get the minimum score. Firms sanctioned on or before 2024 are outside CartelNet's population. Results:

| score | PR-AUC | ROC-AUC | P@100 |
|---|---|---|---|
| max CartelNet firm score among the bidders | 0.023 | 0.60 | 0.00 |
| Set Transformer | 0.073 | 0.76 | 0.60 |
| LightGBM | 0.112 | 0.87 | 0.23 |

The Spearman correlation between the Transformer and max CartelNet is −0.13, and rank-averaging the two hurts. A firm that is
risky overall does not make a particular lot a cartel lot. The tender models use the *pairwise* history of the specific
co-bidders, which is what this label rewards. These lots have censored labels and the two models answer different questions,
so this comparison is not a test result.

## Figures
- `figures/fig1_pr_curves_test.png`: PR curves on test.
- `figures/fig2_attention_top_lot.png`: last-layer attention and pooling weights for a top-ranked true-positive test lot. Bidders are anonymised A–D; cell text gives prior co-bids, with \* marking an identity link. The pooling weight falls almost entirely on two losing bidders, D (0.87) and C (0.12). C and D share an identity link and 205 prior co-bids, and both have also co-bid with the winner A before. In the last layer, the C and D queries attend mostly to A.
- `figures/fig3_lift_test.png`: lift vs top-% flagged. LightGBM dominates the top 1%; the Transformer is equal or slightly better from about 3–30%.
- `figures/fig4_cartelnet_2025_26.png`: descriptive PR curves on 2025–26 lots against max CartelNet.

## Interpretation
1. **Bidder history drives the signal.** Lot screens are close to uninformative for this label (screens-only PR-AUC is 1.5–2.5×
   base). Bid-level price patterns alone (the bid-only Transformer) are about 1.7× base. Adding leak-free bidder and pair history
   lifts every flexible model to about 5–6× base. The most important LightGBM features are the max prior co-bids among bidders,
   CPV, mean relative price, the share of pairs that shared files in the same tender, and the winner's win history.
2. **Attention bias over-fits.** The pairwise bias made the Transformer better at memorising specific cartel pairs: best on
   seen cartels, worse on new ones. On test the no-bias variant is significantly better than the full model.
3. **Deep vs boosted trees.** With about 8k positives and strong hand-built aggregates, LightGBM is as good or better. The
   Transformer's advantage is only in the 3–30% band and on re-identifying known co-bidding groups. For screening new cartels,
   a well-tuned GBM on aggregated pairwise history is the stronger and cheaper baseline.

## Limitations
- The AMCU label is selective and censored. Lots of firms that AMCU never investigated are counted as negatives. Positives
  cluster heavily in time (2018–19 lots have 1.5–1.7% positives, 2021 has 0.29%, reflecting the war-time slowdown of
  decisions). Late-2023 test lots have slightly under 3 years of follow-up.
- Positives are correlated: one decision labels many lots. The buyer-clustered bootstrap does not cluster by decision, so the
  CIs are likely too narrow. Validation used for early stopping makes the val numbers optimistic.
- "Prior wins" use award outcomes of earlier lots, which are usually but not always settled before the next lot's date.
- The val year's high share of seen cartels made model selection favour memorisation. A val design that holds out decisions
  (or a later val year) would be better. This was not changed after looking at test.
- LightGBM's first tuning round hit its round cap while still improving and was re-run with larger trees (on val only). The
  Transformer grid was 8 configurations, single seed.

## Reproduce / cost
`build.py` (DuckDB, about 1 min on the VM) → `train.py feat work {prep,baselines,grid,final,lgbm_more}` → `evaluate.py work` → locally
`figures.py` and `analysis_local.py` (the "seen-decision" flags and CartelNet lot maxima need firm codes, so they were computed
locally in a scratch directory and never written here). Intermediate per-firm tables were kept only on the VM and in local
scratch; no firm identifiers appear in this folder.
- **VM:** `e4-tender-transformer`, `g2-standard-8` + 1× L4, us-west1-a (first zone tried). It ran from 11:45 to 13:09 EST (about 1.4 h)
  and was deleted; `instances list --filter=labels.experiment=e4` returns 0 items.
- **Cost:** about $1.3 (L4 VM at about $0.85/h plus 100 GB disk).
- **Runtime:** about 1.5 h wall-clock end to end; GPU training about 25 min for the grid and 24 min for the final runs.

Files: `results.json` (headline numbers), `unseen_cartel_analysis.json`, `cartelnet_comparison.json`, `artifacts/` (grid, val
selections, full eval, LightGBM importances, attention dumps), `logs/`, `cloud/`.
