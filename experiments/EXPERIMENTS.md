# Extension experiments (E2–E8): design, written before any run (2026-11-19)

Seven experiments extend the CartelNet capstone. Each runs on **its own GPU VM**, has a **hard cap of $25** of Google Cloud spend,
must **finish within 4 hours** of launch, and **tears its VM down** when done. VMs are created with `--max-run-duration=4h
--instance-termination-action=DELETE` as a backstop. The experiments do not change the main capstone results. They are reported
as extensions, in a separate appendix and a web-app tab.

## Shared rules (apply to every experiment)

**Data** (already staged; nothing is re-downloaded): `gs://prozorro-nn-zorro-493007-results/capstone_bundle_2026-11-19/`
| file | content |
|---|---|
| `code_features.tgz` | capstone code (`src/capstone`), `config.yaml`, `data/features/` (firm tables `firm_<T>.parquet`, sequences `seq_<T>.npz`, graphs `graph_<T>.npz`, `vocab.json`) for origins 2018–2022, 2024, 2026-09-21 |
| `bids.parquet` | 8.17M bids (one row per firm × lot): prices, rank, rel_to_min, rel_to_estimate, won, disqualified, method, buyer_edrpou, buyer_region, cpv2, lot_value, event_date, salted contact hashes |
| `lot_screens.parquet`, `identity_pairs.parquet` | lot-level Imhof screens; dated firm–firm identity links (kind, first_date) |
| `lots.parquet`, `awards.parquet` | raw lots (tender_hash_id, lot_id, method, buyer, cpv, lot_value, dates) and awards (bid_id, status, amount, date) |
| `amcu_decisions_v35.parquet` (+ `amcu_decisions.parquet` with firm names) | de-duplicated AMCU bid-rigging register: edrpou, decision_date, dec_id, office, annulled |
| `phase3_compact.parquet` | 76,000 DASU monitorings (tender_id = our `tender_hash_id`; mon_dateCreated; violationOccurred; violationType; reasons) |

**Temporal discipline.** Inputs use only data dated ≤ the origin or decision point. Labels come strictly after it. The firm-level
split is the capstone's: train origins 2018/2019/2020 (labels T+2y), validation origin 2022-12-31 (labels to 2024-12-31), test
origin 2024-12-31 (labels to 2026-09-21). All model selection uses validation. **Test is evaluated once, at the end.**
Tender-level experiments split by tender date (specified per experiment), with the same rule: no label used for selection or fitting may come from after the
period it is evaluated on.

**Metrics.**
- Firm-level: PR-AUC (primary), ROC-AUC, P@100/250, recall@1%/5%, and lift. 95% CIs come from the cluster bootstrap in `src/capstone/metrics.py` (`draws`, clusters from `labels.clusters`: co-defendant components). Every firm-level experiment reports **paired** ΔPR-AUC against CartelNet (D4) on the same test firms (test scores: `outputs/scores/test__D4_cartelnet.parquet`).
- Tender- or buyer-level: PR-AUC and ROC-AUC with a bootstrap clustered by buyer.

**Engineering.** Reuse `src/capstone` (data loaders, `Preprocessor`, `CartelNet`, `fit`, `predict`, metrics) where possible. Each
experiment lives in `experiments/eXX_<name>/` with its code, `README.md` (design → results → interpretation, about one page), `results.json`
(headline numbers), `figures/*.png` (matplotlib, light background, readable), and `logs/`. No firm identifiers in any output.

**Budget and teardown.** Prefer `g2-standard-8` + 1×L4 (~$0.9/h). Fall back to `n1-standard-8` + 1×T4 or `a2-highgpu-1g` (A100, ~$3.7/h, still
under $25 for 4 h). Each experiment gets a disjoint zone list (below) to avoid racing for the same capacity. Always `gcloud compute instances
delete` on completion **or failure**, and confirm with `instances list --filter=labels.experiment=<id>`.

## The experiments

### E2 · Buyer–supplier favouritism (DASU labels, heterogeneous GNN)
- **Question.** Can a heterogeneous GNN over buyers, suppliers and tenders predict which *tenders* the State Audit Service finds violations in? This targets officials as well as firms.
- **Unit and label.** A competitive tender is the unit. y = 1 if a DASU monitoring of it, opened after the tender's event date, found a violation (`violationOccurred`). Primary population: all competitive tenders, so the base rate is about 2–3%. Secondary: violation given monitored. DASU's selection is acknowledged.
- **Split by tender event date.** Train 2019–2021, validation 2022, test 2023–2024. Monitoring outcomes are observed through 2026-09, and the graph uses only bids and awards dated ≤ each tender's date.
- **Model.** Heterogeneous graph with nodes buyer / supplier / tender. Edges: supplier–bids→tender (price, rank, won, disqualified), buyer–runs→tender, and supplier–won-from→buyer history counts.
- **Features.** Tender: method, value, n bidders, single bidder, winner not cheapest, cheaper bids disqualified, buyer's repeat-winner share. Buyer: monitoring history *before* the tender. Supplier: history.
- **Architecture and baselines.** HeteroConv (SAGE/GATv2) → tender classifier, against LightGBM and logistic regression on the same tender features.
- **Outputs.** Buyer-level risk ranking (aggregated), the top violation types among flagged tenders, and feature attributions.

### E3 · Temporal graph network (TGN-style)
- **Question.** Does learning from the *ordered stream* of pairwise bid interactions beat the static 3-year snapshot?
- **Events.** Every co-bid pair in a lot is a time-stamped event (firm a, firm b, t = event_date) with features: rel price of each, who won, rank gap, close-loss flag, and shared identity at t. Events run from 2016 to each origin.
- **Model.** PyG `TGNMemory` (GRU memory, time encoding, identity message, last-neighbour loader), or TGAT-style temporal attention. The task head reads the firm's memory and embedding at origin T and predicts the firm label with the capstone split (train origins 2018–20, val 2022, test 2024).
- **Training strategy.** Stream events chronologically. Snapshot memory at each origin and train the head, with joint end-to-end training through memory updates if feasible within budget. Self-supervised link prediction (does a and b co-bid next?) can be used as a pre-training objective.
- **Report.** Test PR-AUC with CI, plus paired Δ vs CartelNet and vs the capstone MLP. A case figure shows learned rotation patterns.

### E4 · Tender-level risk classifier (set Transformer over bids)
- **Question.** Which *tenders* look rigged, not just which firms?
- **Unit and label.** A lot with at least 2 bidders. y = 1 if at least 2 of its bidders are named in the **same** AMCU decision dated after the lot's event date and within 3 years. This is the AMCU-defined cartel lot.
- **Split by event date.** Train 2018–2020, validation 2021, test 2022–2023. Labels to 2026-09, so test lots have about 3 years of follow-up.
- **Leak guard.** Features must not use any firm's *future* sanction status. Firm history features use data ≤ the lot date only.
- **Model.** A permutation-invariant Transformer (Set Transformer / encoder with no positional encoding) over the lot's bids.
  - Token = bid: rel price, rank, won, disqualified, plus the bidder's history embedding from ≤ the lot date: activity, win rate, and the number of prior co-bids and identity links with the other bidders in the lot.
  - Pairwise identity flags between bidders in the lot are added as attention bias.
- **Baselines.** LightGBM and logistic regression on lot screens (CV, RD, spread, pct_diff, n bidders) plus aggregated bidder features.
- **Report.** PR-AUC, precision@k lots, attention maps for top lots, and a comparison of each lot's max bidder CartelNet score against the tender model.

### E5 · Self-supervised pre-training of the BidSeq Transformer
- **Question.** Does masked-bid pre-training on all bid sequences help with only about 2,000 positives?
- **Pre-training corpus.** Sequences from all origins (2018–2022, 2024, 2026). These are inputs only, with no labels. Using test-origin *inputs* without labels is standard transductive pre-training; we also run a strict variant pre-trained on ≤ 2022 inputs only.
- **Objective.** Mask 15% of bid tokens. Reconstruct numeric features (MSE) and categorical ids (CE: procedure, CPV, region), plus optionally a next-bid outcome prediction.
- **Fine-tune.** (a) The seq-only model and (b) CartelNet with a pre-trained sequence branch, both with the capstone protocol: tune on val (small grid: lr, freeze vs full fine-tune), refit on 2018–22 or keep the dev model, test once.
- **Report.** Δ vs randomly initialised counterparts (D2 and D4), label-efficiency curves (train on 10/25/50/100% of positives), and pre-training loss curves.

### E6 · Positive–unlabelled learning (nnPU)
- **Question.** Does treating "never sanctioned" as unlabelled rather than negative improve ranking?
- **Objective.** Non-negative PU risk (Kiryo et al. 2017) with class prior π. Estimate π from the training base rate × an assumed label frequency c ∈ {1.0, 0.5, 0.25, 0.1}, so π = base/c. Select c on validation.
- **Models.** The MLP and CartelNet with an nnPU loss (same architectures and configs as the tuned capstone models), plus uPU and BCE controls. A PU-bagging LightGBM (Mordelet & Vert) is the non-deep PU baseline.
- **Report.** Test PR-AUC vs the BCE-trained D1 and D4 (paired), sensitivity to c, and calibration of the implied probability of collusion.

### E7 · Survival: time-to-sanction (deep hazard models)
- **Question.** Predict *when* a sanction comes, not just whether.
- **Setup.** Firm at origin T. Discrete-time intervals of 3 months up to the end of the label window. Event = first AMCU decision; censoring at the window end.
- **Models.** A discrete-time logistic-hazard network (Nnet-survival / DeepHit-style) on the tabular features, plus a sequence-branch variant. Baselines: Cox proportional hazards (implement or use `lifelines`) and a discrete-time logistic-hazard GLM.
- **Split.** Train origins 2018–20, validation 2022, test 2024 (21-month horizon, 7 quarters).
- **Report.** Time-dependent concordance (Antolini C-td), integrated Brier score, cumulative-incidence calibration by risk decile, PR-AUC of P(event by end of window) vs CartelNet, and Kaplan–Meier curves by predicted risk group.

### E8 · Overcharge regression (economic validation independent of AMCU)
- **Question.** Do high-risk firms win at inflated prices?
- **Step 1, fair-price model.** A deep regression (MLP with embeddings for CPV class, region, procedure, buyer type and size band, plus lot value) of log(winning bid / lot estimate). Train it on lots *not* won by high-risk firms, before 2025.
- **Step 2, out-of-sample comparison.** For lots in 2025–2026 (after the test origin), compute the premium = actual − predicted log price ratio for lots won by firms in CartelNet's top 1% / 5% (test-origin scores) against all other winners.
- **Comparisons.** Matched on CPV × region × procedure × size band and with buyer fixed effects. Report the bootstrap CI (clustered by buyer) and a dose-response across risk deciles.
- **Robustness.** Use the estimate-based price, the unit-price ratio where available, and the lot-level CV of bids.
- **Report.** The premium in percent and in UAH aggregated (with caveats), and a decile plot.

## Zone assignment (disjoint first choices; fall back down the shared list after these)
| exp | first choices |
|---|---|
| E2 | us-central1-a/b/c (L4) → us-central1 A100 |
| E3 | us-east4-a/c (L4) → us-east1-c/d (T4) |
| E4 | us-west1-a/b (L4) → us-west1-b (T4) |
| E5 | europe-west4-a (new VM; L4 capacity was available there) → europe-west4 A100 |
| E6 | europe-west4-b/c (L4) → europe-west4 A100 |
| E7 | europe-west1-b/c, europe-west2-a (L4) → T4 |
| E8 | asia-northeast1-a, asia-east1-a (L4) → us-central1-b (T4) |
Shared fallback: any of the above with T4 (`n1-standard-8`, `nvidia-tesla-t4`), then A100 (`a2-highgpu-1g`).
