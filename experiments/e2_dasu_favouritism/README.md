# E2 · Buyer–supplier favouritism: predicting DASU-confirmed violations with a heterogeneous GNN

**Question.** Can a heterogeneous GNN over buyers, suppliers and tenders predict which competitive tenders the State Audit
Service (DASU) will later find violations in? **Answer: partly, and not better than gradient boosting.** All three models
rank tenders far above chance on the 2023–2024 test period (lift ≈ 3.4–4.1× in PR-AUC; precision ≈ 28–37 % among the top 500
tenders against a 2.8 % base rate). The GNN beats logistic regression but is significantly *worse* than LightGBM on the same
features (ΔPR-AUC −0.010, 95 % CI [−0.015, −0.003]). Aggregated to buyers, the GNN ranking concentrates violations: the top
decile of buyers has a 3.2× lift. Most of the signal is *which tenders DASU chooses to monitor*, not which monitored tenders
violate.

## Design
- **Unit / label.** A tender in a competitive procedure (open tenders `aboveThreshold*`, competitive dialogue, framework
  agreements, ESCO, defence). Simplified procedures (`belowThreshold`) and catalogue purchases (`priceQuotation`) are excluded:
  DASU almost never monitors them (535 of 1.03M) and they are not "competitive procedures" in law. y = 1 if a DASU monitoring
  **opened after the tender's event date** found a violation (`violationOccurred`). 1,949 tenders monitored on or before their
  event date are dropped as ambiguous. Monitoring outcomes are observed to 2026-05.
- **Split by tender date.** Train 2019–2021, validation 2022, test 2023–2024. Test was scored once at the end.
- **Leak-free features** (65 numeric + one-hot method / CPV2 / region; 165 columns). Every history feature for a tender in quarter
  *q* uses only events in quarters before *q*. Tender: value, number of lots and bidders, single-bidder share, disqualifications,
  winner not cheapest, cheaper bid disqualified, winner's price-to-estimate ratio and its dispersion. Buyer: volume,
  single-bid and not-cheapest rates, repeat-winner share, top-winner share, HHI over the last 4 quarters. Buyer DASU history:
  monitorings **opened** and violations with a conclusion **published** before the quarter start. Winning supplier and mean
  bidder history: bids, wins, win rate, disqualifications, number of buyers, DASU history on past wins. Buyer–winner pair:
  prior wins from this buyer, share of the buyer's recent wins, and whether the winner is new to the buyer.
- **Heterogeneous graph with time-sliced entities.** Buyers and suppliers enter as **quarter snapshots** (entity, q). Nodes:
  2.38M tenders (2018–2024; 2018 serves as history only), 311k buyer-quarter nodes and 713k supplier-quarter nodes.
  Relations:
  - `supplier-q –bids→ tender` (5.05M; edge attributes: price vs minimum, rank, won, disqualified, price/estimate, lots);
  - `buyer-q –runs→ tender`;
  - `tender –hist_s→ supplier-q` and `tender –hist_b→ buyer-q`, from tenders in the 4 previous quarters (13.8M + 7.3M);
  - `supplier-q ⇄ buyer-q`: won-from history counts over the last 4 quarters (3.1M each way).

  No edge points backward in time, so full-graph training cannot leak the future into a past tender.
- **Models.**
  - **Hetero GNN.** PyG `HeteroConv`. Relations into tender nodes use GATv2 with edge attributes or an edge-aware SAGE; the
    other relations use edge-aware SAGE. Residual connections and LayerNorm, then an MLP head on [input embedding, final
    embedding]. Trained full-batch with BCE, AdamW and bf16 autocast, early stopping on validation PR-AUC.
  - **Tuning.** Random search over 4 configurations; one ran out of memory on the GPU. Best: GATv2, 3 layers, hidden 64,
    lr 3e-3. The final score is the mean of 2 seeds.
  - **Baselines** on the same tender features: logistic regression (C grid) and LightGBM (6-configuration random search,
    early stopping). Also a naive count of the buyer's prior DASU violations, and a LightGBM fitted only on monitored tenders
    for the secondary task.
- **Inference.** 95 % CIs from a 500-draw bootstrap clustered by buyer (`capstone.metrics.draws`); paired differences use the same draws.

## Data counts
| split | tenders | positives | base rate | monitored after date |
|---|---:|---:|---:|---:|
| train 2019–21 | 492,850 | 16,288 | 3.3 % | 20,885 |
| val 2022 | 94,264 | 3,621 | 3.8 % | 5,220 |
| test 2023–24 | 436,965 | 12,127 | 2.8 % | 18,894 |

## Results (test 2023–2024, scored once)
| model | PR-AUC [95 % CI] | ROC-AUC [95 % CI] | P@500 [CI] | P@1000 | recall@5 % | val PR-AUC |
|---|---|---|---|---:|---:|---:|
| **Hetero GNN** (2 seeds) | 0.105 [0.098, 0.113] | 0.783 [0.775, 0.791] | 0.286 [0.23, 0.37] | 0.276 | 0.243 | 0.203 |
| LightGBM | **0.114** [0.109, 0.122] | 0.780 [0.772, 0.788] | **0.374** [0.32, 0.41] | 0.341 | 0.252 | 0.222 |
| Logistic regression | 0.094 [0.089, 0.100] | 0.745 [0.738, 0.753] | 0.308 [0.26, 0.36] | 0.294 | 0.227 | 0.165 |
| GNN, tender-own features only (ablation) | 0.102 [0.097, 0.110] | 0.762 [0.754, 0.770] | 0.326 | 0.310 | 0.232 | 0.211 |
| Buyer's prior DASU violations (count) | 0.028 [0.025, 0.031] | 0.517 | 0.010 | 0.008 | 0.041 | 0.044 |

The two GNN seeds scored test PR-AUC 0.097 and 0.107.

Paired ΔPR-AUC with 95 % CIs:
- GNN − LightGBM: **−0.010 [−0.015, −0.003]**
- GNN − LR: +0.011 [+0.005, +0.016]
- GNN − tender-own ablation: +0.002 [−0.002, +0.008]

**Secondary task: violation given monitored** (18,894 monitored test tenders; 64 % found a violation).
- The primary-task models rank *below chance* inside the monitored set: ROC-AUC 0.39–0.45, PR-AUC 0.59–0.62.
- A LightGBM trained on monitored tenders only reaches PR-AUC 0.816 [0.805, 0.826] and ROC-AUC 0.71.

**Buyer-level risk (aggregated, pseudonymous).** We ranked 7,131 buyers with ≥ 10 test tenders by their mean GNN score.
- **Top decile:** 8.4 % of tenders violated, against 2.6 % overall, a **lift of 3.2× [2.8, 3.6]**. This decile holds 6.9 % of
  the tenders but 21.9 % of the violations.
- **Bottom half:** 1.3 %.
- The buyer ranks from the GNN and LightGBM correlate strongly (Spearman 0.90).

**Violation types among flagged tenders** (top 5 % by GNN, 2,950 true positives; precision 13.5 %). Compared with unflagged
violations, flagged ones cite more "other" (54 % vs 48 %), *rejection of bids not by law* (4.4 % vs 1.6 %) and *changes to
the contract* (1.9 % vs 1.1 %). They cite fewer bidding-document (35 % vs 41 %), award-decision (35 % vs 40 %) and
document-form (1.7 % vs 3.8 %) violations. The model favours violations around bid rejection and the award process in
large, low-competition tenders.

**Attributions.**
- **LightGBM** (mean |SHAP|, validation): tender value dominates. Next come dispersion of bid-to-estimate ratios,
  single-bidder share, region, mean bidders, CPV and method. Buyer history (single-bid rate, monitoring rate, number of
  distinct recent winners) and supplier history follow.
- **GNN** (drop in validation PR-AUC when a feature group is permuted or a relation removed):
  - tender's own features 0.146, categoricals 0.068, supplier history 0.039, buyer history 0.035;
  - all history relations together 0.028; won-by 0.025, bids 0.022, runs 0.021;
  - supplier DASU history 0.027, buyer DASU history 0.012, buyer–winner pair 0.010.

## Interpretation
1. **The label measures DASU's selection as much as wrongdoing.** Large tenders, low competition and certain regions and
   sectors predict "monitored and violation found". The same models rank *below chance* among monitored tenders, so they
   mostly learn DASU's risk-based selection (most monitorings cite `fiscal` / `indicator` reasons). Given monitoring, 64 %
   are violations, and a separate model is needed to predict which ones.
2. **Graph structure adds little beyond engineered history.** The GNN does learn useful relational signal. Removing all
   history relations costs 0.028 validation PR-AUC, and a GNN given only tender-own features (history only through the
   graph) matches the full GNN (Δ +0.002, CI spans 0). However, the same signal is already in the hand-built history
   aggregates, and LightGBM uses them more efficiently. This matches the capstone's firm-level finding that boosting on good
   features is a hard baseline.
3. **Favouritism features matter modestly.** The buyer–winner pair group and the won-from relations contribute (about 0.01
   each) but are not dominant. Prior DASU history of the buyer alone is uninformative per tender. Large buyers accumulate
   many violations but run so many tenders that their per-tender rate is low.
4. **Temporal drift is large.** Validation PR-AUC was 0.20–0.22, test 0.10–0.11. The 2023 procurement regime ("open
   tenders with peculiarities"), wartime DASU practice and a lower base rate all differ from 2019–21.
5. **The buyer-level view is the most actionable product.** A 3.2× lift for the top decile of buyers is a reasonable
   audit-targeting lead, with the caveat that it partly reproduces DASU's own targeting.

## Limitations
- The labels are selective: unmonitored tenders are not "clean". Positive–unlabelled framing or modelling selection
  explicitly (point 1) is the natural next step.
- The GNN search was small (4 configs, one OOM; ~9 min per config full-batch on 35M edges). LightGBM had 6 configs. A larger
  GNN search or neighbour sampling could narrow the gap.
- The final GNN is the mean of 2 seeds. No refit on train+val was done for any model.
- Entity-node feature standardisation uses all snapshots (inputs only, no labels).
- Quarter-start as-of features ignore events earlier in the same quarter. This is conservative: it can delay information but
  never leak it.
- The violation-type field is free-form and multi-valued; "other" is the largest category.

## Cost and runtime
- **VM.** `dlcap-e2`, `a2-highgpu-1g` (1× A100 40 GB) in `us-central1-b`. All L4 zones (us-central1-a/b/c) were stocked out.
  A duplicate A100 VM created by a crashed gcloud call in us-central1-a was deleted within ~3 minutes.
- **Runtime.** VM up ≈ 66 min (build 0.5 min, baselines 7 min, GNN 43 min plus an aborted first try). Wall-clock for the
  whole experiment ≈ 1 h 40 min.
- **Cost.** ≈ $4.5 (A100 at ~$3.7/h, plus disk).
- **Teardown.** The VM is deleted; `instances list --filter=labels.experiment=e2` returns 0 items.

## Files
- **Code** (`code/`): `build.py` (labels, features, graph), `prep.py`, `baselines.py`, `gnn.py`, `evaluate.py`.
- **Results.** `results.json` holds the headline numbers; `metrics_full.json` holds all metrics, deciles, type mix,
  attributions and the tuning record.
- **Figures** (`figures/`):
  - `f1_pr_curves.png`: test PR curves;
  - `f2_precision_at_k.png`: P@500 / P@1000 with CIs;
  - `f3_buyer_deciles.png`: buyer-decile violation rates;
  - `f4_violation_types.png`: violation types, flagged vs not;
  - `f5_attributions.png`: LightGBM SHAP and GNN group / relation importance.
- **Logs** (`logs/`): VM logs, build statistics, search records.

No firm or buyer identifiers appear in any output. Buyers are integer pseudonyms used only for clustering.
