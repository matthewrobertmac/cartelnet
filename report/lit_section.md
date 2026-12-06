## 2 · Literature review
The full review is in report §3, with 34 verified references in `report/lit_notes.md`.

**Deep-learning approaches used for similar tasks**
- **Screens and classical ML:** Imhof et al. 2018; Huber & Imhof 2019; Huber, Imhof & Ishii 2022; Wallimann et al. 2023; Fazekas et al. 2026. These reach 77–90% accuracy on markets with *known* cartels and transfer poorly across countries.
- **CNN:** Huber & Imhof 2023 (IJIO) turn firms' pairwise bid patterns into images (about 90% accuracy within a country).
- **GNNs:** Gomes et al. 2024 (bid graphs, 6 countries); Imhof, Viklund & Huber 2025 (GAT on tender graphs). In fraud detection more broadly: CARE-GNN (Dou et al. 2020), PC-GNN (Liu et al. 2021) and Elliptic (Weber et al. 2019).
- **Transformers over tabular sequences:** TabBERT (Padhi et al. 2021) for transaction fraud.

**Which architectures work best for this data**
- Tabular data: gradient-boosted trees remain strongest (Grinsztajn et al. 2022). Tuned MLPs and FT-Transformers close part of the gap (Gorishniy et al. 2021).
- Relational data: message passing (GCN, GraphSAGE, GAT, R-GCN) wins, with label propagation as a strong cheap baseline (Huang et al. 2021).
- Event sequences: Transformers.

**How this project differs**
1. It predicts *future* sanctions by an independent authority at realistic base rates (0.7–2.2%), reported with PR-AUC and precision@k, where prior work reports accuracy on cartel-rich samples.
2. It fuses raw bid sequences, a relational graph with identity evidence (shared contacts, identical files) and screens end-to-end.
3. It holds itself to strict leakage control and a locked test origin, with paired, cartel-clustered inference against tuned trees.
4. It is closest in data to Baránek, Musolff & Titl (2026), who use Prozorro and AMCU sanctions with a theory-driven pair screen.
