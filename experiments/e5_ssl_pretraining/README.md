# E5 · Self-supervised (masked-bid) pre-training of the BidSeq Transformer

**Question.** With only ~2,000 sanctioned firms as positives, does masked-bid pre-training of the bid-sequence encoder
on *all* firms' bid histories (no labels) improve the BidSeq Transformer (D2) and CartelNet's sequence branch (D4)?

## Design

**Encoder.** Exactly the capstone `SeqEncoder` (imported, not modified) with the tuned CartelNet sequence shape from
`outputs/tuning/cartelnet.json`: d_seq = 64, 2 pre-LN layers, 4 heads (the tuned seq-only model has the same shape).
Token = Linear(24 numeric bid features) + Emb(procedure) + Emb(CPV division) + Emb(buyer region) + Emb(recency position).

**Pre-training objective (`e5.py pretrain`).** 15 % of each firm's real bid tokens (at least one per sequence) have
their input embedding (numeric + three categorical embeddings) replaced by one learned `[MASK]` vector; the recency
position embedding is kept. From the encoder state at the masked positions a small head (Linear–GELU–LN) predicts
the 24 numeric features (MSE on features standardised over the corpus) and the procedure, CPV and region ids (three
cross-entropies); loss = sum of the four. AdamW (lr 1e-3, wd 0.01), linear warm-up + cosine, batch 512 length-bucketed
sequences, fp16 autocast, dropout 0.1; 2 % of sequences are held out for the loss curves. The attention-pooling
read-out and the length projection are not used by the objective and stay randomly initialised.

**Corpora (inputs only, no labels).**
| variant | origins | sequences | tokens | epochs | GPU minutes |
|---|---|---|---|---|---|
| main | 2018–2022, 2024, 2026-09 | 372,641 | 9.16 M | 60 | 29.4 |
| strict | 2018–2022 only | 291,462 | 7.00 M | 24 of 35 planned (time cap) | 21.1 |

The main variant includes the 2024 (test) and 2026 origin *inputs*: standard transductive pre-training, no test
labels are used. The strict variant uses origins ≤ 2022 only, so no input after the validation origin is seen.

**Fine-tuning (`e5.py worker`).** A copy of `capstone.dl.fit` (same AdamW, warm-up + cosine over 25 epochs, clip 1.0,
early stopping on validation PR-AUC with patience 4) with three additions: the sequence branch is initialised from the
pre-trained encoder, optional freeze-then-unfreeze (token embeddings + Transformer + norm frozen for the first 2 epochs,
then everything trained), and optional positive subsampling. Capstone protocol: train origins 2018/19/20, early
stopping and all selection on validation (origin 2022), test origin 2024 scored once.
- (a) **seq-only** (`arch=seq`, tuned D2 config except lr) and (b) **CartelNet** (`arch=cartelnet`, tuned D4 config except
  lr), each from random init vs pre-trained sequence branch.
- Validation grid: lr ∈ {3e-4, 1e-3} for both; for pre-trained also {full fine-tune, freeze 2 epochs then unfreeze};
  3 seeds each (36 runs). The best cell by mean validation PR-AUC is selected separately for random and pre-trained
  models (`selection.json`); the strict variant reuses the main variant's selected cell.
- **Final models.** Random and pre-trained (main) models are refit on origins 2018–2022 for the median best epoch of
  their 3 validation seeds (3 seeds, mean logit), exactly as the capstone does for D2/D4. The strict variant is scored
  with its 3 development models (trained 2018–20) for lack of time; its "dev-model" counterparts for the other
  models are reported too, so like-for-like comparisons are possible.
- **Label efficiency** (seq-only, selected configurations): keep 10/25/50/100 % of the training positives (all
  negatives), 3 seeds (different positive subsets per seed, the same subset for random and pre-trained), scored on
  validation.

**Evaluation (`analyze.py report`).** Test PR-AUC with 95 % cluster-bootstrap CIs (2,000 draws of co-defendant
clusters, `capstone.metrics.draws` + `capstone.labels.clusters`), and paired ΔPR-AUC on the same bootstrap draws:
pre-trained − random, and each model − D4 CartelNet (and − D2 for seq-only), using the capstone's test score files.

## Results

**Pre-training (Fig. 1).** On held-out sequences the masked-token loss falls from 12.2 at initialisation to 3.30 (main)
and 3.49 (strict, shorter run). Predicting the marginal would give numeric MSE 1.0, procedure 0.93, CPV 3.17 and
region 3.32 nats. The encoder reaches 0.75 MSE, 0.40, 0.69 and 1.47. A hidden bid's CPV division and procedure are
almost fully recoverable from the firm's other bids, and its region largely so. Its prices and lot screens are only
partly predictable (25 % of variance explained), which is the part that carries collusion signal.

**Validation grid (Fig. 4, `results.json → val_grid`, mean of 3 seeds).**
| model | random init (best lr) | pre-trained (best cell) | Δ |
|---|---|---|---|
| BidSeq (seq-only) | 0.0386 ± 0.0010 (lr 1e-3) | **0.0431 ± 0.0005** (lr 3e-4, freeze 2 ep) | +0.0045 (+12 %) |
| CartelNet | 0.0525 ± 0.0024 (lr 1e-3) | **0.0542 ± 0.0003** (lr 1e-3, freeze 2 ep) | +0.0017 (+3 %) |
| strict (≤2022) corpus, same cell | | seq 0.0404 ± 0.0004; CartelNet 0.0543 ± 0.0016 | |

For reference, the capstone dev seeds scored 0.0394 for D2 (lr 2e-3) and 0.0543 for D4. Every pre-trained seq cell
beats every random-init cell. Freeze-then-unfreeze was best in both architectures, and it also cut the seed
variance of CartelNet by a factor of 8. Pre-trained seq models peak after 2–4 epochs; random-init ones need 6–10.

**Label efficiency (Fig. 2, validation PR-AUC, seq-only).**
| positives kept | 10 % | 25 % | 50 % | 100 % |
|---|---|---|---|---|
| random init | 0.0319 ± 0.0003 | 0.0367 ± 0.0034 | 0.0367 ± 0.0007 | 0.0386 ± 0.0010 |
| pre-trained | **0.0378 ± 0.0014** | **0.0414 ± 0.0014** | **0.0424 ± 0.0015** | **0.0431 ± 0.0005** |

The pre-trained encoder with **10 %** of the positives (~200 sanctioned firms) matches the random-init encoder with
**100 %**. With 25 % of the positives it already beats the random-init encoder trained on all of them.

**Test (origin 2024-12-31; 40,798 firms, 911 positives, base rate 0.022). PR-AUC [95 % cluster-bootstrap CI].**
| model | refit 2018–22 (protocol) | dev models (2018–20) |
|---|---|---|
| Seq, random init | 0.046 [0.039, 0.054] | 0.042 [0.036, 0.049] |
| Seq, pre-trained (all origins) | **0.054 [0.045, 0.065]** | 0.053 [0.044, 0.065] |
| Seq, pre-trained (≤2022) | – | 0.054 [0.044, 0.067] |
| D2 BidSeq (capstone) | 0.050 [0.043, 0.059] | |
| CartelNet, random seq | 0.066 [0.054, 0.080] | 0.074 [0.057, 0.097] |
| CartelNet, pre-trained seq (all) | 0.065 [0.055, 0.077] | 0.079 [0.061, 0.103] |
| CartelNet, pre-trained seq (≤2022) | – | 0.079 [0.061, 0.104] |
| D4 CartelNet (capstone) | 0.062 [0.053, 0.074] | |

**Paired ΔPR-AUC (same bootstrap draws).**
| comparison | Δ [95 % CI] |
|---|---|
| Seq: pre-trained − random (refit) | **+0.0074 [+0.0030, +0.0134]** |
| Seq: pre-trained − random (dev models) | +0.0110 [+0.0059, +0.0185] |
| Seq: strict pre-trained − random (dev models) | +0.0115 [+0.0060, +0.0205] |
| Seq pre-trained (refit) − D2 | +0.0032 [−0.0006, +0.0089] |
| Seq pre-trained (refit) − D4 | −0.0089 [−0.0155, −0.0009] |
| CartelNet: pre-trained − random (refit) | −0.0008 [−0.0054, +0.0023] |
| CartelNet: pre-trained − random (dev models) | +0.0050 [+0.0008, +0.0092] |
| CartelNet: strict pre-trained − random (dev models) | +0.0056 [+0.0009, +0.0104] |
| CartelNet pre-trained (refit) − D4 | +0.0024 [−0.0011, +0.0061] |
| CartelNet pre-trained (dev models) − D4 | +0.0162 [+0.0012, +0.0359] |
| CartelNet strict (dev models) − D4 | +0.0168 [+0.0013, +0.0373] |

## Interpretation

- **The sequence encoder clearly benefits.** Masked-bid pre-training raises the seq-only model by about 16 % relative
  PR-AUC on test (0.046 → 0.054; the paired CI excludes 0), and by 12 % on validation. It makes the encoder about
  10× more label-efficient on validation, and it converges in fewer epochs. The strict ≤2022 corpus gives the same
  gain, so the effect does not come from seeing test-period inputs (transductive leakage). The pre-trained seq-only
  model also edges past the capstone's D2 (+0.003, CI touches 0), even though D2 used its own tuned lr of 2e-3,
  which this grid did not include. It stays below D4: the bid history alone is not enough.
- **Inside CartelNet the gain is small and fragile.** On validation the pre-trained branch adds +0.0017 and makes
  training much more stable across seeds. On test the like-for-like dev-model comparison gives +0.005 [+0.001,
  +0.009]. Under the pre-specified protocol (refit on 2018–22 for a fixed 3 epochs), however, the gain vanishes
  (−0.001, CI spans 0). The tabular and graph branches already carry most of the signal that the sequence branch
  adds. A better sequence representation therefore moves the fused model only a little, and the refit's fixed short
  schedule (3 epochs on 5 origins) seems to wash it out.
- The refit-vs-dev gap for CartelNet (0.066 vs 0.074 for random init here) is itself a finding about the capstone
  protocol: with best epochs of 2–3 the median-epoch refit is noisy. The capstone's D4 refit (0.062) is in line with
  our refit. We report refit as primary because the protocol fixed it in advance; the dev-model numbers are a
  sensitivity check, not a selected result.

## Limitations

- One pre-training configuration (mask rate 0.15, encoder shape fixed to the tuned CartelNet branch, no next-bid
  objective). The strict variant had only 24 epochs and an unfinished cosine schedule. Even so it matched the main
  variant downstream, which suggests that downstream gains saturate early in pre-training.
- The validation grid is small (2 lr × 2 modes). The random-init seq grid lacks D2's tuned lr (2e-3), so seq
  "random init" is slightly weaker than D2 (−0.004 on test). The fair pre-trained − random contrast uses identical
  grids.
- The strict variant was scored with dev models only (no refit) because of time. Label efficiency was run for the
  seq-only model only, on validation.
- 3 seeds per cell. Bootstrap CIs resample firms/cartels, not training seeds. Per-seed test PR-AUCs are in
  `results.json`. For CartelNet the seed spread on test (about ±0.005) is as large as the effect.
- While the analysis script was being debugged, it was run once on the partial set of random-init runs, so some
  random-init test numbers were printed before the grid finished. All selection used validation only
  (`selection.json` is produced from validation PR-AUC by `analyze.py select`), and nothing was changed afterwards.

## Cost and runtime

One `n1-standard-8` + 1×T4 VM in europe-west4-a (L4 and A100 were stocked out in europe-west4-a/b). It ran
16:44–18:44 UTC, about 2.0 h, so about **$1.7** (≈ $0.85/h incl. disk). The VM was deleted, and `instances list
--filter=labels.experiment=e5` returns 0 items. GPU time: pre-training 29 + 21 min; 72 fine-tuning runs (3–4
running concurrently on the T4): seq ≈ 2.5–5 min, CartelNet ≈ 4.5–10 min each.

## Files

`e5.py` (pre-training, job lists, fine-tuning worker), `analyze.py` (selection and report), `driver*.sh` /
`strict_waiter.sh` (VM orchestration), `selection.json`, `results.json`, `figures/fig1_pretraining_loss.png`,
`fig2_label_efficiency.png`, `fig3_test_pr_auc.png`, `fig4_validation_grid.png`, `logs/` (pre-training histories,
worker logs), `runs/` (per-run JSON + validation/test scores as float arrays in population row order; no
identifiers), `ckpt/pretrained_{main,strict}.pt` (encoder weights).
