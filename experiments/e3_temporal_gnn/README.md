# E3 · Temporal graph network over the co-bid event stream

**Question.** Does a model that reads the *ordered stream* of pairwise bid interactions beat the static 3-year snapshot used by CartelNet?
**Answer on this data: no.** On its own, the stream ranks future AMCU defendants clearly above chance: test PR-AUC is 0.046, 2.1× the base rate. That is still significantly below CartelNet and the MLP. Adding the TGN state to the static features leaves the score level with CartelNet and does not improve on the same head using static features alone.

## Design
- **Events** (`build_events.py`). Every unordered firm pair that bid in the same lot (lots with 2–30 bidders) becomes one time-stamped event, from 2016-01 to 2024-12-31. Firms are limited to the union of the capstone firm tables at origins 2018–2024 (103,615 nodes). That gives **7.32M events**.
  - Edge features, seen from the focal firm: log rel-to-min price of each firm, who won, who was disqualified, the signed rank gap, a close-loss flag for each side (lost to the partner by ≤ 3%, the capstone's `close_loser` definition), log n bidders, and log lot value.
  - Six identity-link flags (file, same-tender file, person, phone, address, email). A flag is on only if `identity_pairs.first_date ≤ t`, so identity is as known at time t. 16% of events carry a link.
- **Model** (`tgn.py`). A TGN (Rossi et al. 2020) with a TGAT-style embedding, written directly in PyTorch.
  - Why not PyG's `TGNMemory`: it passes one raw message to both endpoints, which would erase *who won*, and who won is the asymmetry that bid rotation lives in.
  - Memory: a GRU state of size 100 per firm.
  - Messages: a 2-layer MLP over [own memory, partner memory, directed edge features, cosine time encoding of the time since the firm's last update], mean-aggregated per firm per batch.
  - Embedding: 2-head temporal attention from the firm's memory over its last K = 10 co-bid events (partner memory, edge features, time encoding of the event's age).
  - Batches hold 2,000 events in time order and never straddle an origin. Memory is updated with batch k−1 before the loss on batch k (the standard TGN ordering).
- **Self-supervised pre-training.** Link prediction against batch-shuffled negatives, on events **≤ 2021-12-31 only**. 2022 events are held out for link-prediction AP. The frozen model then streams all events to 2024-12-31. Its memory keeps updating, but its weights are fixed. The memory and embedding of every node are snapshotted at each origin.
- **Firm head** (`head.py`). An MLP (256→128→1) with the capstone split and population (`seed_sanctioned == 0`, labels from `firm_<T>.parquet`).
  - Fitting: dev fit on 2018/19/20, early stopping and a 4-point grid (lr × dropout) on val 2022. Then a refit on the capstone's final-fit origins 2018–2022 for the selected number of epochs, averaged over 5 seeds, and **test 2024 scored once**.
  - Three variants:
    - `tgn`: memory + embedding + recency/volume of the stream, and nothing else;
    - `tgn_tab`: the `tgn` features plus the 68 static capstone features;
    - `tab`: the static features alone through the same head, as a control.
- **Light tuning on validation.** I compared four TGN runs by the validation PR-AUC of the `tgn` head on each epoch's snapshot (3 seeds); the curves are in `figures/f1`:
  - A: lr 1e-3, batch 1,000;
  - B: K = 20, batch 500, stopped after 3 epochs;
  - C: lr 3e-4, batch 2,000;
  - J: as C, plus a **joint** objective. At each training origin it takes 40 supervised steps with the T+2y labels on an auxiliary firm head through the embedding module.

  The selected run is **C, epoch 5** (val 0.0472). The joint variant was no better (best 0.0464).
- **Inference.** Cluster bootstrap from `capstone.metrics.draws`: 2,000 draws, with co-defendant components as clusters. Δ values are paired on the same draws, against `outputs/scores/test__D4_cartelnet.parquet` and `test__D1_mlp.parquet`.

## Results: test origin 2024-12-31 (n = 40,798 firms, 911 positives, base rate 2.23%)
| Model | PR-AUC [95% CI] | ROC-AUC | P@100 | P@250 | Recall@5% |
|---|---|---|---|---|---|
| **TGN, stream only** | **0.046 [0.039, 0.054]** | 0.695 | 0.09 | 0.088 | 0.145 |
| TGN + static features | 0.064 [0.053, 0.077] | 0.735 | 0.18 | 0.144 | 0.192 |
| Static features, same head (control) | 0.068 [0.057, 0.082] | 0.741 | 0.13 | 0.144 | 0.201 |
| CartelNet (D4) | 0.062 [0.053, 0.074] | 0.729 | 0.10 | 0.124 | 0.201 |
| MLP (D1) | 0.069 [0.057, 0.082] | 0.742 | 0.13 | 0.160 | 0.211 |

| Paired ΔPR-AUC (test) | Δ | 95% CI | one-sided p (Δ ≤ 0) |
|---|---|---|---|
| TGN − CartelNet | **−0.0165** | [−0.0253, −0.0086] | 1.00 |
| TGN − MLP | −0.0227 | [−0.0329, −0.0137] | 1.00 |
| TGN + static − CartelNet | +0.0013 | [−0.0054, +0.0084] | 0.35 |
| TGN + static − MLP | −0.0049 | [−0.0104, +0.0002] | 0.97 |
| TGN + static − static (same head) | −0.0046 | [−0.0111, +0.0018] | 0.94 |

On validation 2022 (dev models, so optimistic because of early stopping), the PR-AUCs were tgn 0.048, tgn+static 0.059 and static 0.055, against CartelNet 0.059. The +0.003 the stream added on validation did not carry over to test.

## Interpretation
- **The stream carries real signal, but less than the static snapshot.** A head that sees only learned interaction memory reaches 2.1× lift. That is close to the capstone's BidSeq Transformer and activity-only LR on validation, and well below models with hand-built price, outcome and identity screens.
- **Link prediction is the wrong pre-training target for this label.** The self-supervised task (who co-bids with whom next) is learned well: held-out 2022 AP is about 0.91. But firm-level validation PR-AUC barely moves across epochs (0.040–0.047) and is noisy (run C fell to 0.030 at epoch 6). Memory mostly encodes *market position*, meaning which buyers and markets a firm co-bids in, rather than collusive *behaviour*.
- **Learned temporal patterns** (`figures/f3`, firms in the validation population tracked monthly from 2016):
  - Firms sanctioned in 2023–24 entered the stream earlier: 69% had co-bid by the end of 2018, against 44% of other firms.
  - Their memory changes more month to month.
  - Temporal attention puts more weight on events where the focal firm **won** and, especially, on **identity-linked partners**: 0.21 of attention mass against a 0.16 share of events, versus 0.11 / 0.09 for other firms. It puts less weight on pairs where neither firm won.

  This is the rotation-and-shared-identity pattern the static features already measure directly (`n_identity_links`, `partner_win_asym`, `share_close_loser`). That explains why concatenating the TGN state adds nothing on test.

## Limitations
- The encoder was trained only by self-supervision. The light joint variant puts gradient through the embedding module but not through the memory GRU, because memory is detached between batches as in TGN, and it gave no gain. A fully end-to-end supervised TGN with backpropagation through time over years of events was out of budget.
- Tuning was light: 4 configurations and ≤ 6 epochs each, all at memory size 100. Results across epochs are noisy, and selection on one validation origin with about 900 positives is itself noisy.
- The encoder weights are fit only to events ≤ 2021 and are not refit for test. Only the head is refit on 2018–2022, as the capstone does. At test the memory has rolled forward on 2023–24 events with frozen weights.
- Events cover only lots with 2–30 bidders, and only firms in some origin's table. Single-bidder activity enters only through the static features.

## Cost and runtime
- **VM:** `e3-tgn`, `n1-standard-8` + 1× T4 in **us-east1-c** (L4 capacity was exhausted in us-east4-a and us-east4-c). It ran from 11:44 to 12:43 local time, about 1.0 h, for **≈ $0.75**.
- **Deleted:** `instances list --filter=labels.experiment=e3` returns 0 items.
- **Compute times:**
  - building the event stream locally: 22 s;
  - one TGN epoch on the T4: about 1–2.5 min, or 4–7 min for B;
  - the frozen pass over all 7.3M events with snapshots: about 15 s;
  - head fitting, test scoring and the bootstrap: about 12 min.
- **Total wall time:** about 1 h 20 min.

## Files
- **Code:** `build_events.py` (local), `tgn.py` (GPU), `make_sup.py`, `head.py`, `vm_select.sh`, `vm_final.sh`, `assemble.py`, `figures.py`.
- **Results:** `results.json` (headline numbers, paired deltas, per-run curves). `results_vm/` holds the run logs, per-epoch selection, the chosen checkpoint `tgn_C_ep5.pt`, the head results, score files **with no identifiers** (row order and label only), and the tracked trajectories `traj.npz`.
- **Figures:**
  - `figures/f1_training_curves.png`: link-prediction loss, held-out link AP, and firm-level val PR-AUC by epoch;
  - `figures/f2_pr_curve_test.png`: test PR curves against CartelNet and the MLP;
  - `figures/f3_temporal_patterns.png`: memory drift, stream entry, and attention by event type;
  - `figures/f4_paired_delta.png`: paired ΔPR-AUC on test.
- **No identifiers kept:** the node map `data/nodes.parquet` (firm codes) and the event file were deleted after the run. Rerun `build_events.py` (22 s) to regenerate them.
