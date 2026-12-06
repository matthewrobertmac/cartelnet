# CartelNet: deep learning to flag future bid-rigging cartels (Graduate DL capstone)

Can a deep network read a firm's record on Ukraine's Prozorro e-procurement system and predict that the Antimonopoly
Committee (AMCU) will sanction it for bid rigging in the future? This project re-architects and re-runs the earlier
*Cartel Screening* research study (`../cartel-screening`) as a supervised deep-learning capstone. It fixes that study's
known issues and evaluates once on an untouched 2024 hold-out.

| Deliverable | Where |
|---|---|
| Report (all rubric sections) | `report/report.pdf` (source `report/report.tex`) |
| 15-minute slide deck | `slides/CartelNet_Capstone.pptx` |
| Executed notebook | `notebooks/CartelNet_Capstone.ipynb` |
| Interactive web app (results, audit simulator, network explorer, case replay) | `webapp/index.html` (+ `data.json`, `explorer_public.json`); published as a private claude.ai artifact |
| Local-only explorer with firm registry codes | `webapp/explorer_named.html` (not published) |
| Every figure (PNG + PDF) and its source table | `outputs/figures/`, `outputs/tables/` |
| Pre-registered protocol + test lock | `PROTOCOL.md`, `outputs/logs/protocol_sha256.txt`, `outputs/logs/test_lock.json` |

**📄 Paper:** [`report/report.pdf`](report/report.pdf) · **Slides:** [`slides/CartelNet_Capstone.pptx`](slides/CartelNet_Capstone.pptx) · **Live site:** [cartelnet.org](https://cartelnet.org)

> **Data note.** This repository does not include the raw and intermediate data (`data/`, about 4 GB), per-firm score files, model checkpoints, or the local-only `*_named` explorer files. They are rebuilt from the sources with the commands below.

## Rubric map
1. **Data & problem (20%).** Built from raw sources: 28.8M OCDS tender records → 3.9M lots, 8.2M bids; 264 AMCU register snapshots. Covered in report §2, `capstone/build.py`, `capstone/labels.py`, EDA in `capstone/eda.py` and figures F01–F14.
2. **Literature review (20%).** Report §3: 34 verified references (`report/references.bib`, `report/lit_notes.md`).
3. **Benchmark (20%).** Logistic regression (required), activity-only LR, naive Bayes, red-flag index, random forest and LightGBM (`capstone/baselines.py`).
4. **Deep learning (20%).**
   - Models: MLP, BidSeq Transformer, relational GNN, and CartelNet (fused) (`capstone/models.py`).
   - Split: train / validation / test by time.
   - Training: loss, optimiser and regularisation in `capstone/dl.py`; random-search tuning in `capstone/tune.py`; seeds and refit in `capstone/final.py`.
   - Comparison: paired cluster-bootstrap tests in `capstone/evaluate.py`.
5. **Presentation (20%).** 14 slides with speaker notes, plus the web app for the live demo.

## Running
```bash
python3.12 -m venv .venv && .venv/bin/pip install torch==2.14.0 torch-geometric lightgbm xgboost scikit-learn pandas pyarrow duckdb python-igraph leidenalg shap matplotlib seaborn nbformat nbconvert python-pptx
# data/raw and data/labels link to the research study's extracts (Snowflake + data.gov.ua)
PYTHONPATH=src .venv/bin/python -m capstone build eda baselines      # CPU, ~25 min
cloud/gcp.sh up && cloud/gcp.sh push && cloud/gcp.sh run             # tune + final on an L4 GPU (~45 min)
cloud/gcp.sh pull && cloud/gcp.sh down
PYTHONPATH=src .venv/bin/python -m capstone evaluate explain figures export explorer
PYTHONPATH=src .venv/bin/python -m capstone.report_tables && (cd report && latexmk -xelatex report.tex)
(cd slides && PPTX_SKILL=<pptx skill dir> node build_deck.js)
.venv/bin/python notebooks/make_notebook.py && .venv/bin/jupyter nbconvert --execute --to notebook --inplace notebooks/CartelNet_Capstone.ipynb
```

## Ethics
Risk scores are leads for investigation, not findings of wrongdoing. Contact data was hashed inside the data warehouse
before analysis. The published web app uses pseudonymous IDs, and names only firms already in AMCU's public register.
Sole traders' personal tax numbers are masked everywhere.
