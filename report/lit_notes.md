# Literature notes: verified references

Verified 2026-11-19. Metadata comes from the Crossref REST API (`api.crossref.org/works/<doi>`), the arXiv API (`export.arxiv.org/api/query?id_list=`), and official proceedings pages (proceedings.neurips.cc, proceedings.mlr.press). Every DOI below returned HTTP 200 from the doi.org handle API. Summaries come from the published abstracts (Crossref, Semantic Scholar or arXiv). For a few well-known methods papers, they come from the paper's standard description. DBLP and OpenReview were behind bot-challenge pages and could not be used. For the ICLR papers, the venue is confirmed by the authors' arXiv "Published at ICLR" comment, plus a web search for Correct & Smooth.

---

## (a) Econometric / ML screens for bid rigging

**imhof2018**: Imhof, D., Karagök, Y., & Rutz, S. (2018). Screening for bid rigging—does it work? *Journal of Competition Law & Economics*, 14(2), 235–261. https://doi.org/10.1093/joclec/nhy006
Verified: Crossref. *Corrected: this paper has three authors, not Imhof alone.*
The paper applies mutually reinforcing statistical screens (variance and asymmetry of bids) to Swiss road-construction tenders, without prior knowledge of collusion. It shows how combining screens and benchmarks isolates a group of suspicious firms in a *partial* (incomplete) cartel that used cover bids and bid rotation. It is the origin of the screen features our tabular baselines inherit.

**huber2019**: Huber, M., & Imhof, D. (2019). Machine learning with screens for detecting bid-rigging cartels. *International Journal of Industrial Organization*, 65, 277–301. https://doi.org/10.1016/j.ijindorg.2019.04.002
Verified: Crossref; abstract via Semantic Scholar.
The authors feed tender-level distributional screens (e.g., coefficient of variation, kurtosis, relative distance) from Swiss construction tenders into supervised learners (lasso, ensemble). More than 80% of tenders are correctly classified as collusive or not out of sample. They also study the trade-off between false positives and false negatives, which is the canonical "screens + ML" benchmark.

**wachs2019**: Wachs, J., & Kertész, J. (2019). A network approach to cartel detection in public auction markets. *Scientific Reports*, 9, 10818. https://doi.org/10.1038/s41598-019-47198-1
Verified: Crossref; abstract via Semantic Scholar.
The authors build a firm co-bidding network, detect communities, and score each one by cohesion and exclusivity. This flags a known school-milk cartel. In about 150,000 Georgian public contracts (2011–2016), highly cohesive and exclusive groups are significantly more likely to show classic cartel markers. It is the unsupervised precursor to our co-bidding graph.

**huber2022**: Huber, M., Imhof, D., & Ishii, R. (2022). Transnational machine learning with screens for flagging bid-rigging cartels. *Journal of the Royal Statistical Society Series A*, 185(3), 1074–1114. https://doi.org/10.1111/rssa.12811
Verified: Crossref (abstract).
Screen-based random forest and ensemble models reach 88–97% correct classification on the Okinawa (Japan) cartel. Training in Switzerland and testing in Japan (or the reverse) degrades performance. Demeaning the screens restores it to 85–90%. This is evidence on transfer across institutional settings.

**garciarodriguez2022**: García Rodríguez, M. J., Rodríguez-Montequín, V., Ballesteros-Pérez, P., Love, P. E. D., & Signor, R. (2022). Collusion detection in public procurement auctions with machine learning algorithms. *Automation in Construction*, 133, 104047. https://doi.org/10.1016/j.autcon.2021.104047
Verified: Crossref; abstract via Semantic Scholar. *Corrected: the co-authors are Ballesteros-Pérez, Love and Signor, not Ortega Fernández and Villanueva Balsera.*
The paper benchmarks eleven ML classifiers for collusion detection on labelled cartel datasets from Brazil, Italy, Japan, Switzerland and the US. It concludes that ML is data-hungry but flexible, giving reasonable detection rates even with minimal bid information. It is a broad multi-country baseline comparison relevant to our logistic regression and GBDT baselines.

**lyra2022**: Lyra, M. S., Damásio, B., Pinheiro, F. L., & Bacao, F. (2022). Fraud, corruption, and collusion in public procurement activities, a systematic literature review on data-driven methods. *Applied Network Science*, 7, 83. https://doi.org/10.1007/s41109-022-00523-6
Verified: Crossref (abstract). The venue (Applied Network Science) is confirmed.
This PRISMA systematic review of Scopus literature on procurement-crime detection covers ML, network science and risk indices. Supervised ML with labelled data is the most promising approach. Labels are scarce, though, so network-science tools dominate exploratory work. This motivates our use of a sanctions register as labels.

**wallimann2023**: Wallimann, H., Imhof, D., & Huber, M. (2023). A machine learning approach for flagging incomplete bid-rigging cartels. *Computational Economics*, 62(4), 1669–1720. https://doi.org/10.1007/s10614-022-10315-w
Verified: Crossref (abstract). Note: Crossref's online date is 2022-09-11, but the issue (62(4)) is 2023.
The authors compute screens on every subgroup of 3–4 bids within a tender and use summary statistics (mean, median, min, max) of each screen as ML features. This counters the dilution of collusive signals when the cartel is incomplete, and it beats earlier methods on Swiss data.

**fazekas2026**: Fazekas, M., Tóth, B., Wachs, J., & Abdou, A. (2026). Public procurement cartels: A large-sample testing of screens using machine learning. *International Journal of Industrial Organization*, 104, 103228. https://doi.org/10.1016/j.ijindorg.2025.103228
Verified: Crossref; abstract via Semantic Scholar.
The paper combines many cartel screens (price, bidding-pattern and network screens) for 78 cartels from 7 countries (2004–2021) in a random forest, reaching 77–91% accuracy across countries. No single screen generalizes, but most contribute in line with theory. It is the largest multi-country test of screens to date.

**baranek2026**: Baránek, B., Musolff, L., & Titl, V. (2026). Detection of collusive networks in multistage auctions. *American Economic Journal: Applied Economics*, 18(4), 439–471. https://doi.org/10.1257/app.20240232
Verified: Crossref (abstract).
The paper uses **Prozorro** multistage auctions, where bidders can revise bids downward after initial bids. Firm pairs with close initial bids that fail to undercut each other are classified as collusive. Classified pairs are 9× more likely to be sanctioned by Ukraine's **AMCU**. It is the closest prior work to our setting (same data and same labels) and an economic-theory benchmark for our learned models.

---

## (b) Deep learning / GNNs for collusion, fraud and corruption

**weber2019**: Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., & Leiserson, C. E. (2019). Anti-money laundering in Bitcoin: Experimenting with graph convolutional networks for financial forensics. Tutorial at the KDD 2019 Workshop on Anomaly Detection in Finance. arXiv:1908.02591.
Verified: arXiv API (abstract and comment field).
The paper releases the Elliptic dataset: a time-series graph of more than 200K Bitcoin transactions, 234K edges and 166 features, with illicit/licit labels. It compares LR, random forest, MLP and GCN. Random forest performs best, and the authors argue for combining tree models with graph methods. This is a useful precedent for our GBDT-vs-GNN comparison and our temporal split.

**dou2020**: Dou, Y., Liu, Z., Sun, L., Deng, Y., Peng, H., & Yu, P. S. (2020). Enhancing graph neural network-based fraud detectors against camouflaged fraudsters. In *Proc. CIKM 2020* (pp. 315–324). https://doi.org/10.1145/3340531.3411903
Verified: Crossref.
CARE-GNN tackles fraudsters who camouflage themselves by connecting to benign nodes. It uses a label-aware similarity measure to pick informative neighbours, reinforcement learning to set how many neighbours to keep per relation, and relation-aware aggregation over a multi-relation graph. It is evaluated on the YelpChi and Amazon fraud graphs. This is relevant because cartel members can also bid alongside honest firms.

**liu2021pcgnn**: Liu, Y., Ao, X., Qin, Z., Chi, J., Feng, J., Yang, H., & He, Q. (2021). Pick and choose: A GNN-based imbalanced learning approach for fraud detection. In *Proc. Web Conference 2021* (pp. 3168–3177). https://doi.org/10.1145/3442381.3449989
Verified: Crossref.
PC-GNN handles class imbalance in graph fraud detection. A label-balanced sampler "picks" nodes and edges to build sub-graphs for training. A learnable neighbourhood sampler "chooses" neighbours, over-sampling minority-class neighbours and under-sampling majority ones. It outperforms GNN baselines on YelpChi and Amazon. This is directly relevant to our rare sanctioned-firm labels.

**huber2023**: Huber, M., & Imhof, D. (2023). Flagging cartel participants with deep learning based on convolutional neural networks. *International Journal of Industrial Organization*, 89, 102946. https://doi.org/10.1016/j.ijindorg.2023.102946 (preprint arXiv:2104.11142)
Verified: Crossref; abstract via the arXiv API. *Added.*
The authors render each firm's pairwise bid interactions (normalized bids of a reference firm vs. co-bidders) as images and train a CNN to classify collusive vs. competitive episodes. Accuracy is about 90% within Japanese, Swiss or pooled data, and lower but often adequate across countries. It is the first peer-reviewed deep-learning cartel detector and works at the firm level, like ours.

**xu2024**: Xu, Z., Zhao, Y., Su, Y., Xie, W., & Li, Y. (2024). Leveraging deep learning with case-based reasoning for interpretable bid-rigging detection. In *2024 IEEE International Conference on e-Business Engineering (ICEBE)* (pp. 256–261). https://doi.org/10.1109/ICEBE62490.2024.00047
Verified: Crossref; abstract via Semantic Scholar. *Added.*
The paper combines a deep network that learns non-linear feature interactions with case-based reasoning, which explains each flag by analogy to similar past cases. It is evaluated on Japanese public-procurement data and reports better performance plus interpretability. This is relevant to our attribution and explainability section (a short conference paper, so weigh it accordingly).

**gomes2024**: Gomes, L., Kueck, J., Mattes, M., Spindler, M., & Zaytsev, A. (2024). Collusion detection with graph neural networks. arXiv:2410.07091.
Verified: arXiv API (abstract). Status: preprint.
The authors train MLPs and GNNs on bid-level graphs from Japan, the US, two Swiss regions, Italy and Brazil, then test zero-shot transfer and out-of-distribution generalization to unseen markets. GNNs outperform plain NNs at detecting complex collusive patterns.

**imhof2025**: Imhof, D., Viklund, E. W., & Huber, M. (2025). Catching bid-rigging cartels with graph attention neural networks. arXiv:2507.12369.
Verified: arXiv API (abstract). Status: preprint.
The paper applies graph attention networks to graphs whose nodes are tenders, with edges linking tenders that share most of their bidders, using screen features. It covers 13 markets in 7 countries. Cross-market accuracy is 80–90%: 91% averaged over 8 Swiss and Okinawa markets, and 84% over 12 markets. This beats ensemble ML baselines and is the most direct GAT precedent for our GNN.

---

## (c) Architectures and training methods

**vaswani2017**: Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems 30*. arXiv:1706.03762. https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html
Verified: arXiv API and NeurIPS proceedings page (the official BibTeX has no page numbers).
This paper introduced the Transformer, an encoder-decoder built only from multi-head self-attention and position-wise feed-forward layers with positional encodings, which set the state of the art in machine translation. It is the basis of our encoder over each firm's chronological bid sequence.

**hamilton2017**: Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs. *Advances in Neural Information Processing Systems 30*. arXiv:1706.02216. https://proceedings.neurips.cc/paper_files/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html
Verified: arXiv API and NeurIPS proceedings page.
GraphSAGE learns aggregator functions (mean, LSTM, pooling) over sampled neighbourhoods. This gives *inductive* node embeddings that generalize to unseen nodes and graphs, which is needed because new firms enter Prozorro after the training cutoff.

**kipf2017**: Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. *ICLR 2017*. arXiv:1609.02907.
Verified: arXiv API (comment: "Published as a conference paper at ICLR 2017").
The GCN is a first-order approximation of spectral graph convolutions, a layer-wise propagation rule that uses a renormalized adjacency. It gave strong semi-supervised node classification on citation graphs and is the baseline message-passing architecture.

**velickovic2018**: Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018). Graph attention networks. *ICLR 2018*. arXiv:1710.10903.
Verified: arXiv API (comment: "To appear at ICLR 2018").
GAT replaces fixed GCN neighbour weights with learned, masked multi-head self-attention coefficients over neighbours. It matched or set the state of the art on transductive (Cora, Citeseer, Pubmed) and inductive (PPI) benchmarks.

**schlichtkrull2018**: Schlichtkrull, M., Kipf, T. N., Bloem, P., van den Berg, R., Titov, I., & Welling, M. (2018). Modeling relational data with graph convolutional networks. In *The Semantic Web: ESWC 2018*, LNCS (pp. 593–607). Springer. https://doi.org/10.1007/978-3-319-93417-4_38 (arXiv:1703.06103)
Verified: Crossref and arXiv API.
R-GCN uses relation-specific weight matrices, with basis and block-diagonal decomposition to control parameters, for multi-relational graphs. It was applied to entity classification and link prediction on knowledge bases. It is the template for our heterogeneous edges (co-bidding vs. shared identity).

**brody2022**: Brody, S., Alon, U., & Yahav, E. (2022). How attentive are graph attention networks? *ICLR 2022*. arXiv:2105.14491.
Verified: arXiv API (comment: "Published in ICLR 2022").
The authors show that GAT computes only "static" attention, where the neighbour ranking is the same for every query node. GATv2 fixes this by reordering operations to get "dynamic" attention, and it outperforms GAT across benchmarks.

**shi2021**: Shi, Y., Huang, Z., Feng, S., Zhong, H., Wang, W., & Sun, Y. (2021). Masked label prediction: Unified message passing model for semi-supervised classification. In *Proc. IJCAI-21* (pp. 1548–1554). https://doi.org/10.24963/ijcai.2021/214
Verified: Crossref.
UniMP is a graph Transformer that propagates both features and (embedded) labels. Training uses masked label prediction so the model doesn't leak labels. It reached top results on OGB node-property benchmarks. This is relevant if known sanctioned neighbours are used as inputs.

**huang2021**: Huang, Q., He, H., Singh, A., Lim, S.-N., & Benson, A. R. (2021). Combining label propagation and simple models out-performs graph neural networks. *ICLR 2021*. arXiv:2010.13993.
Verified: arXiv API; ICLR 2021 venue confirmed by web search (ICLR virtual poster page; Cornell author PDF "simple-LP-ICLR-2021").
Correct & Smooth post-processes predictions from a graph-agnostic base model (MLP or linear). It propagates residual errors (correct) and then predictions (smooth). This matches or beats state-of-the-art GNNs on transductive benchmarks with far fewer parameters, and it is a strong cheap baseline for our GNN.

**gorishniy2021**: Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. *Advances in Neural Information Processing Systems 34* (pp. 18932–18943). arXiv:2106.11959.
Verified: arXiv API and NeurIPS proceedings BibTeX.
The paper benchmarks tabular deep learning and proposes two strong baselines: a ResNet-style MLP and the FT-Transformer, which tokenizes each feature and applies a Transformer. FT-Transformer is the most universally strong DL model, but GBDT still wins on some datasets. It is the reference design for our tabular MLP.

**padhi2021**: Padhi, I., Schiff, Y., Melnyk, I., Rigotti, M., Mroueh, Y., Dognin, P., Ross, J., Nair, R., & Altman, E. (2021). Tabular transformers for modeling multivariate time series. In *ICASSP 2021* (pp. 3565–3569). https://doi.org/10.1109/ICASSP39728.2021.9414142
Verified: Crossref and arXiv API. *Note: nine authors, including Erik Altman.*
The paper introduces hierarchical tabular-sequence models. TabBERT is a BERT-like encoder pre-trainable on sequences of tabular rows, and TabGPT is used for synthetic generation. TabBERT representations are evaluated for fraud detection on a synthetic credit-card transaction dataset and for pollution forecasting. It is a direct analogue of our Transformer over each firm's sequence of bid rows.

**grinsztajn2022**: Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *Advances in Neural Information Processing Systems 35, Datasets and Benchmarks Track* (pp. 507–520). https://doi.org/10.52202/068431-0037 (arXiv:2207.08815)
Verified: NeurIPS proceedings BibTeX and arXiv API. *Note: the proceedings title adds "typical"; the arXiv title omits it.*
On 45 medium-sized tabular benchmarks, tree ensembles (XGBoost, random forests) beat deep models even after extensive tuning. The authors attribute this to NNs' bias toward overly smooth functions, sensitivity to uninformative features, and rotation invariance. This is why GBDT is a mandatory baseline for us.

**lin2017**: Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal loss for dense object detection. In *ICCV 2017* (pp. 2999–3007). https://doi.org/10.1109/ICCV.2017.324
Verified: Crossref and arXiv API (1708.02002).
Focal loss reshapes cross-entropy with a (1−p)^γ factor that down-weights easy, well-classified examples, addressing extreme foreground/background imbalance. It enabled the one-stage RetinaNet detector to match two-stage accuracy. We use it as a loss option for rare positive labels.

**loshchilov2019**: Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR 2019*. arXiv:1711.05101.
Verified: arXiv API (comment: "Published as a conference paper at ICLR 2019").
The authors show that L2 regularization and weight decay are not equivalent under Adam. AdamW decouples weight decay from the gradient update, which improves generalization and makes the learning rate and weight decay separately tunable. AdamW is our default optimizer.

**sundararajan2017**: Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic attribution for deep networks. In *Proc. ICML 2017*, PMLR 70, 3319–3328. https://proceedings.mlr.press/v70/sundararajan17a.html
Verified: PMLR v70 index and arXiv API (1703.01365).
Integrated Gradients attributes a prediction to input features by integrating gradients along a straight path from a baseline to the input. It satisfies the Sensitivity and Implementation Invariance axioms and needs no model changes. We use it for feature and timestep attributions of the MLP and Transformer.

---

## (d) Evaluation under imbalance / PU labels

**guo2017**: Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In *Proc. ICML 2017*, PMLR 70, 1321–1330. https://proceedings.mlr.press/v70/guo17a.html
Verified: PMLR v70 index and arXiv API (1706.04599).
Modern deep networks are poorly calibrated (over-confident), with depth, width, batch norm and reduced weight decay as contributing factors. Single-parameter temperature scaling is a simple and highly effective post-hoc fix, measured by expected calibration error (ECE) and reliability diagrams. It matters if our risk scores are to be read as probabilities by an authority.

**saito2015**: Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
Verified: Crossref.
Through simulations and a literature analysis, the authors show that ROC curves can look optimistic under class imbalance while precision-recall curves reflect real performance on the minority class. This justifies PR-AUC and precision@k as our primary metrics.

**bekker2020**: Bekker, J., & Davis, J. (2020). Learning from positive and unlabeled data: A survey. *Machine Learning*, 109(4), 719–760. https://doi.org/10.1007/s10994-020-05877-5
Verified: Crossref.
The survey covers PU learning: labelling assumptions (SCAR, SAR), class-prior estimation, and the main method families (two-step, biased learning, incorporating the class prior). It also covers evaluation. It frames our AMCU labels: sanctioned firms are positives, and unsanctioned firms are *unlabeled*, not clean negatives.

**lakkaraju2017**: Lakkaraju, H., Kleinberg, J., Leskovec, J., Ludwig, J., & Mullainathan, S. (2017). The selective labels problem: Evaluating algorithmic predictions in the presence of unobservables. In *Proc. KDD 2017* (pp. 275–284). https://doi.org/10.1145/3097983.3098066
Verified: Crossref.
Outcomes are only observed for cases that human decision-makers selected (e.g., bail decisions), so standard evaluation is biased. The authors propose "contraction", which uses variation across decision-makers to evaluate a model without counterfactual imputation. It applies to us because AMCU only investigates some firms, so the labels depend on enforcement selection.
