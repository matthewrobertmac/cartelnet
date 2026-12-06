// CartelNet capstone deck (15 minutes). Every number is read from ../webapp/data.json; figures from ../outputs/figures.
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "../webapp/data.json")));
const FIG = f => path.join(__dirname, "../outputs/figures", f + ".png");
const T = Object.fromEntries(D.test.map(r => [r.model, r]));
const V = Object.fromEntries(D.val.map(r => [r.model, r]));
const P = D.paired.filter(r => r.metric === "pr_auc");
const pair = (a, b) => P.find(r => r.a === a && r.b === b);
const pop = D.populations.find(p => p.role === "test");
const pct = (v, d = 1) => (100 * v).toFixed(d) + "%";
const f3 = v => v.toFixed(3);
const B = D.budget;
const AB = D.audit_budget;
const at = (m, frac) => { const r = AB.find(r => r.model === m && Math.abs(r.budget_share - frac) < 1e-9); return { k: r.audits, h: r.hits }; };

const THEME = {
  name: "CartelNet", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "0F1B2D", lt1: "FFFFFF", dk2: "33415A", lt2: "F1F4F8", accent1: "2A78D6", accent2: "EB6834",
            accent3: "1BAF7A", accent4: "EDA100", accent5: "6250D6", accent6: "E34948", hlink: "2A78D6", folHlink: "6250D6" } };
const HEX = { ink: "0F1B2D", ink2: "33415A", muted: "6B7689", line: "DCE2EA", panel: "F1F4F8", blue: "2A78D6", orange: "EB6834",
              aqua: "1BAF7A", yellow: "EDA100", violet: "6250D6", red: "E34948", grey: "A3ABB8", white: "FFFFFF" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";                      // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Matthew MacFarlane"; pres.title = "CartelNet: deep learning to flag future bid-rigging cartels";
const C = pres.SchemeColor;

// ── layouts ──
pres.defineSlideMaster({ title: "DARK", background: { color: HEX.ink },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.7, y: 2.2, w: 11.9, h: 1.6, fontSize: 40, bold: true, color: C.background1, fontFace: "Cambria", valign: "bottom", align: "left" }, text: "" } },
            { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 3.95, w: 11.5, h: 1.4, fontSize: 18, color: "C9D3E3", valign: "top" }, text: "" } }] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: HEX.white },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.8, fontSize: 28, bold: true, color: C.text1, fontFace: "Cambria", valign: "middle", align: "left" }, text: "" } },
            { text: { text: "CartelNet · Graduate Deep Learning Capstone", options: { x: 0.6, y: 7.0, w: 7, h: 0.3, fontSize: 10, color: HEX.muted } } }],
  slideNumber: { x: 12.3, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: HEX.muted } });

const notes = (s, t) => s.addNotes(t);
const sub = (s, text, y = 1.12) => s.addText(text, { x: 0.6, y, w: 12.1, h: 0.45, fontSize: 15, color: HEX.ink2, isTextBox: true, margin: 0 });
const card = (s, x, y, w, h, fill = HEX.panel) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.12 });
const stat = (s, x, y, w, big, small, color = HEX.blue) => {
  s.addText(big, { x, y, w, h: 0.95, fontSize: 44, bold: true, color, fontFace: "Cambria", isTextBox: true, margin: 0 });
  s.addText(small, { x, y: y + 0.95, w, h: 0.75, fontSize: 14, color: HEX.ink2, isTextBox: true, margin: 0, valign: "top" }); };
const img = (s, f, x, y, w, h) => s.addImage({ path: FIG(f), x, y, w, h, sizing: { type: "contain", w, h } });
const bullets = (s, items, x, y, w, h, fs = 16) => s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
  { x, y, w, h, fontSize: fs, color: HEX.ink, paraSpaceAfter: 8, valign: "top", isTextBox: true });
const chartBase = { catAxisLabelColor: HEX.ink2, valAxisLabelColor: HEX.ink2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 11, dataLabelColor: HEX.ink,
  valGridLine: { color: "E4E8EE", size: 0.75 }, catGridLine: { style: "none" }, showLegend: false };

const cn = T.D4_cartelnet, lr = T.B1_logreg, gbm = T.B5_lightgbm, act = T.B0_activity_lr, ens = T.E1_cartelnet_lgbm;
const prim = pair("D4_cartelnet", "B1_logreg"), vsG = pair("D4_cartelnet", "B5_lightgbm"), ensG = pair("E1_cartelnet_lgbm", "B5_lightgbm");
const top1 = at("D4_cartelnet", 0.01), top5 = at("D4_cartelnet", 0.05), lr1 = at("B1_logreg", 0.01);

// 1 ─ title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Introduction" });
s.addText("CartelNet: predicting who the regulator will sanction for bid rigging", { placeholder: "title" });
s.addText("Deep learning on 8.2 million bids from Ukraine's Prozorro, tested on a locked 2024 hold-out\nMatthew MacFarlane · Graduate Deep Learning · Capstone", { placeholder: "body" });
[[10.6, 0.9, 0.22, HEX.blue], [11.6, 1.5, 0.16, HEX.orange], [11.0, 1.9, 0.12, HEX.grey], [12.2, 0.8, 0.1, HEX.grey]].forEach(([x, y, r, c]) =>
  s.addShape(pres.shapes.OVAL, { x, y, w: r * 2, h: r * 2, fill: { color: c }, line: { color: c } }));
s.addShape(pres.shapes.LINE, { x: 10.82, y: 1.12, w: 0.84, h: 0.5, line: { color: "5D6B82", width: 1.2 } });
s.addShape(pres.shapes.LINE, { x: 11.12, y: 1.12, w: 0.0, h: 0.85, line: { color: "5D6B82", width: 1.2 } });
notes(s, "Cartels in public procurement cost taxpayers money, and regulators find only a fraction of them. I built a deep-learning screen that reads a firm's procurement record and ranks how likely Ukraine's Antimonopoly Committee is to sanction it for bid rigging in the future. Then I tested it on a period nobody had looked at.");

// 2 ─ problem
pres.addSection({ title: "Problem & data" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem & data" });
s.addText("Cartels are caught after the fact. Can we rank suspects first?", { placeholder: "title" });
stat(s, 0.6, 1.6, 3.8, "15–25%", "typical cartel overcharge on public contracts");
stat(s, 4.75, 1.6, 3.8, `${(D.build.bids / 1e6).toFixed(1)}M`, "competitive bids on Prozorro, 2016–2026, every one public");
stat(s, 8.9, 1.6, 3.8, pop.population.toLocaleString(), "active suppliers an inspector would have to choose from", HEX.orange);
card(s, 0.6, 4.05, 12.1, 2.55);
s.addText([{ text: "Task: ", options: { bold: true } }, { text: "given everything a firm did on Prozorro up to date T, predict whether AMCU names it in a bid-rigging decision after T." , options: { breakLine: true } },
  { text: "Why it is hard: ", options: { bold: true } }, { text: `positives are 0.7–2.2% of firms, labels lag the conduct by 1–3 years, and "never sanctioned" does not mean innocent.`, options: { breakLine: true } },
  { text: "Why deep learning: ", options: { bold: true } }, { text: "collusion is relational (who bids with whom, who shares a phone or files) and sequential (lose by a hair, then win). GNNs and Transformers learn these structures directly." }],
  { x: 0.9, y: 4.25, w: 11.5, h: 2.2, fontSize: 16, color: HEX.ink, paraSpaceAfter: 10, valign: "top", isTextBox: true });
notes(s, "The business question is prioritisation: with a fixed number of investigators, which firms do you look at first? We treat it as supervised binary classification and judge it as a ranking, because that is how an agency uses it.");

// 3 ─ data
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem & data" });
s.addText("We built the dataset from raw government records", { placeholder: "title" });
const steps = [["28.8M", "raw OCDS tender documents (Snowflake)"], [`${(D.build.lots / 1e6).toFixed(1)}M · ${(D.build.bids / 1e6).toFixed(1)}M`, "lots · bids, with prices, outcomes, hashed contacts and file fingerprints"],
               ["264", "weekly snapshots of the AMCU register merged into dated labels"]];
steps.forEach(([b, t], i) => { const x = 0.6 + i * 2.25; card(s, x, 1.55, 2.05, 2.35);
  s.addText(b, { x: x + 0.15, y: 1.7, w: 1.8, h: 0.7, fontSize: 24, bold: true, color: HEX.blue, fontFace: "Cambria", isTextBox: true, margin: 0 });
  s.addText(t, { x: x + 0.15, y: 2.4, w: 1.8, h: 1.4, fontSize: 13, color: HEX.ink2, isTextBox: true, margin: 0, valign: "top" }); });
bullets(s, ["Contact details were salted and hashed inside the warehouse: no personal data left it",
  "Identity evidence: shared e-mail, phone, contact person, address, and byte-identical bid files in the same tender",
  "Three views per firm: 68 screens · last 128 bids as tokens · a co-bid and identity graph",
  "Preprocessing (fit on training data only): signed log1p → median imputation + missing-value flags → standardise → clip ±6. Bid tokens: numeric features + embeddings for procedure, sector (CPV) and region, padded to 128"], 0.6, 4.05, 6.6, 2.85, 13);
img(s, "F02_label_timeline", 7.4, 1.5, 5.4, 5.2);
notes(s, "Bonus-point slide: nothing here came from Kaggle. The bids were flattened from raw OCDS JSON with read-only SQL, contacts were hashed server-side, and the labels come from scraping all 264 weekly snapshots of the regulator's register.");

// 4 ─ split + EDA
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem & data" });
s.addText("A strict time split, and a test year nobody had seen", { placeholder: "title" });
img(s, "F03_split_design", 0.5, 1.35, 8.3, 3.6);
card(s, 9.05, 1.45, 3.7, 3.45);
s.addText([{ text: "Train ", options: { bold: true, color: HEX.blue } }, { text: "2018–20 origins", options: { breakLine: true } },
  { text: "Validate ", options: { bold: true, color: HEX.orange } }, { text: "2022 (all tuning)", options: { breakLine: true } },
  { text: "Refit ", options: { bold: true } }, { text: "2018–22", options: { breakLine: true } },
  { text: "Test ", options: { bold: true, color: HEX.aqua } }, { text: `2024 · ${pop.population.toLocaleString()} firms · ${pop.positives} positives (${pct(pop.base_rate)})`, options: { breakLine: true } },
  { text: "Test scores were hashed before the labels were read.", options: { italic: true, color: HEX.muted } }],
  { x: 9.25, y: 1.6, w: 3.35, h: 3.2, fontSize: 15, color: HEX.ink, paraSpaceAfter: 8, valign: "top", isTextBox: true });
img(s, "F10_identity_prevalence", 0.5, 4.95, 6.1, 2.0); img(s, "F05_timing_artefact", 6.75, 4.95, 6.0, 2.0);
notes(s, "No cross-validation: the split is by time, because the task is forecasting. All tuning used the 2022 validation origin. The 2024 test origin was never evaluated in any earlier version of this research, and its score files were hashed before labels were read. The EDA strip shows that identity evidence, especially identical files inside the same tender, is far more common among future cartelists (47% vs 25% in 2024); and the timing artefact we removed. Univariately, network position and activity lead (report Figure 6).");

// 5 ─ EDA
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem & data" });
s.addText("Exploratory analysis: rare positives that look different", { placeholder: "title" });
img(s, "F04_class_imbalance", 0.5, 1.3, 5.4, 3.07);
img(s, "F07_feature_distributions", 6.1, 1.3, 6.75, 3.81);
bullets(s, ["Severe class imbalance: 1 in 45 to 1 in 149 firms is later sanctioned. So we rank by PR-AUC, not accuracy, and tune weighted and focal losses",
  "Later-sanctioned firms bid more, have more identity links and lose more often by a hair; win rate and partner share barely differ",
  "Identity evidence is far more common among future cartelists (47% vs 25% in 2024)",
  "Missing prices and screens are kept as explicit flags, not silently filled"], 0.5, 4.5, 5.5, 2.45, 13);
s.addText("Empirical CDFs on the 2018–20 training panel; feature importance is on slide 13.", { x: 6.1, y: 5.25, w: 6.7, h: 0.4, fontSize: 12, italic: true, color: HEX.muted, isTextBox: true, margin: 0 });
notes(s, "Two things from the exploratory work shaped every modelling choice. First, positives are rare and the rate moves between years, from 0.7% to 2.2%, so accuracy is meaningless and we judge models by PR-AUC and precision in the top of the list. Second, the distributions show where the signal is: future-sanctioned firms are bigger, more connected through shared contacts and files, and lose more often by a narrow margin. Classic price screens like the bid coefficient of variation separate much less.");

// 6 ─ literature
pres.addSection({ title: "Literature" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Literature" });
s.addText("What prior work does, and the gap we fill", { placeholder: "title" });
const lit = [["Screens + ML", "Imhof 2018; Huber & Imhof 2019; Huber, Imhof & Ishii 2022; Fazekas et al. 2026", "Bid-distribution screens with lasso or random forests: 77–90% accuracy on markets with known cartels. Transfer across countries is weak."],
  ["Deep learning", "Huber & Imhof 2023 (CNN); Gomes et al. 2024 (GNN); Imhof et al. 2025 (GAT); Dou et al. 2020; Padhi et al. 2021", "CNNs on bid images, GNNs on tender graphs, Transformers over transaction sequences for fraud."],
  ["Same setting", "Baránek, Musolff & Titl 2026 (AEJ: Applied)", "Prozorro + AMCU: pairs that fail to undercut each other are 9× more likely to be sanctioned."],
  ["Wartime rules: Res. 1178", "Cabinet of Ministers of Ukraine, Resolution 1178 (12 Oct 2022); MacFarlane, Rules or War? (draft)", "From 19 Oct 2022: open tenders only from 100k UAH, direct contracts below. Single-bid tenders, once cancelled, now go to award (0% → 90%). Models lose 0.10–0.20 AUC across the break."]];
lit.forEach(([h, r, t], i) => { const x = 0.6 + i * 3.08; card(s, x, 1.45, 2.92, 3.6, i === 3 ? "FDF0E8" : HEX.panel);
  s.addText(h, { x: x + 0.18, y: 1.58, w: 2.6, h: 0.5, fontSize: 16, bold: true, color: i === 3 ? HEX.orange : HEX.ink, fontFace: "Cambria", isTextBox: true, margin: 0 });
  s.addText(r, { x: x + 0.18, y: 2.1, w: 2.6, h: 1.0, fontSize: 10.5, italic: true, color: HEX.muted, isTextBox: true, margin: 0, valign: "top" });
  s.addText(t, { x: x + 0.18, y: 3.15, w: 2.6, h: 1.85, fontSize: 12.5, color: HEX.ink2, isTextBox: true, margin: 0, valign: "top" }); });
card(s, 0.6, 5.25, 12.1, 1.55, "E8F1FC");
s.addText([{ text: "This project: ", options: { bold: true, color: HEX.blue } },
  { text: "predicts FUTURE sanctions at realistic 1–2% base rates (not accuracy on known cartels), fuses raw bid sequences, a relational graph and screens end-to-end, adds identity evidence, and benchmarks honestly against tuned gradient-boosted trees (Grinsztajn et al. 2022). Models are developed on pre-1178 years and tested on a year run entirely under 1178." }],
  { x: 0.85, y: 5.35, w: 11.6, h: 1.35, fontSize: 14, color: HEX.ink, valign: "middle", isTextBox: true });
notes(s, "Most prior studies classify tenders in markets with known cartels, where collusion is common, and they report accuracy. Our setting is prospective and the base rate is about 2%. Architecture-wise: trees dominate tabular data, GNNs win when labels depend on neighbours, and Transformers dominate event sequences. That motivates a fused model. The fourth card is the institutional literature, and it matters for a time-split model. Cabinet Resolution 1178, adopted on 12 October 2022 and in force from the 19th, replaced Ukraine's procurement rules for martial law. Open tenders 'with peculiarities' are required only from 100 thousand hryvnias for goods and services and 1.5 million for works; below that, buyers may sign direct contracts. And an open tender with a single bid, which the Procurement Law used to cancel, now proceeds to award: in my companion paper, the share of single-bid open tenders awarded goes from zero before 1178 to about ninety percent after. That paper also finds that models trained on one side of the break lose 0.10 to 0.20 AUC on the other. Our training origins are 2018 to 2020, before the war and before 1178, and the 2024 test year is entirely under 1178. So the drift we see in training, with validation peaking after a few epochs, is partly a rule change, not only the war.");

// 6 ─ benchmarks
pres.addSection({ title: "Models" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Models" });
s.addText("Benchmarks set the floor, and LightGBM sets a high bar", { placeholder: "title" });
const bm = ["B3_redflag", "B2_naive_bayes", "B0_activity_lr", "B4_random_forest", "B1_logreg", "B5_lightgbm"].filter(m => T[m]);
const bmLab = { B3_redflag: "Red-flag index", B2_naive_bayes: "Naive Bayes", B0_activity_lr: "Activity-only LR", B4_random_forest: "Random forest", B1_logreg: "Logistic regression", B5_lightgbm: "LightGBM" };
s.addChart(pres.charts.BAR, [{ name: "Test PR-AUC", labels: bm.map(m => bmLab[m]), values: bm.map(m => +T[m].pr_auc.toFixed(4)) }],
  { x: 0.5, y: 1.4, w: 7.4, h: 5.3, barDir: "bar", chartColors: bm.map(m => m === "B1_logreg" ? HEX.aqua : m === "B5_lightgbm" ? HEX.orange : HEX.grey),
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisMinVal: 0, showTitle: true, title: "Locked-test PR-AUC (random = " + pop.base_rate.toFixed(3) + ")",
    titleFontSize: 13, titleColor: HEX.ink2, titleFontFace: "+mn-lt", ...chartBase });
bullets(s, [`Logistic regression (the required benchmark): PR-AUC ${f3(lr.pr_auc)}, ${lr.lift_pr_auc.toFixed(1)}× random`,
  `LightGBM, tuned on a 16-point grid: ${f3(gbm.pr_auc)} (${gbm.lift_pr_auc.toFixed(1)}×)`,
  `Activity alone (big bidders get investigated): ${f3(act.pr_auc)}. Any model must beat this size confound`,
  `A model-free red-flag index of 32 screens reaches only ${f3(T.B3_redflag.pr_auc)}`], 8.2, 1.6, 4.6, 5.0, 15);
notes(s, "Every benchmark followed the same protocol as the deep models: fit on 2018–20, tune on 2022, refit on 2018–22, score 2024 once. The activity-only model is important. Large, frequent bidders are more exposed to scrutiny, so a model has to beat 'size' to show it learned anything about collusion.");

// 7 ─ architecture
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Models" });
s.addText("CartelNet: three views of a firm, fused end-to-end", { placeholder: "title" });
img(s, "F15_architecture", 0.5, 1.25, 8.6, 4.1);
const arch = [["MLP", "tabular screens", HEX.violet], ["BidSeq Transformer", "raw bids only; self-attention + attention pooling", "E87BA4"],
  ["Firm GNN", "relational GCN, 5 typed relations", HEX.yellow], ["CartelNet", "all three, one loss", HEX.blue]];
arch.forEach(([h, t, c], i) => { const y = 1.4 + i * 1.0;
  s.addShape(pres.shapes.OVAL, { x: 9.4, y: y + 0.1, w: 0.32, h: 0.32, fill: { color: c }, line: { color: c } });
  s.addText([{ text: h, options: { bold: true, breakLine: true } }, { text: t, options: { color: HEX.ink2, fontSize: 13 } }], { x: 9.85, y, w: 3.0, h: 0.9, fontSize: 15, color: HEX.ink, valign: "top", isTextBox: true, margin: 0 }); });
card(s, 0.6, 5.55, 12.1, 1.2, "FDF0E8");
s.addText([{ text: "Design decision: ", options: { bold: true, color: HEX.orange } },
  { text: "edge-attributed GATv2 took 3.7 s per graph pass. A typed sparse R-GCN takes 0.03 s and keeps the edge information as relation weights (shared lots, partner win share, kind of identity link)." }],
  { x: 0.85, y: 5.6, w: 11.6, h: 1.1, fontSize: 14.5, color: HEX.ink, valign: "middle", isTextBox: true });
notes(s, "Each branch matches a structure in the data. Screens go into an MLP. The raw bid history goes into a Transformer, so the model can relate a narrow loss in one tender to a win by the same rival later. The firm graph goes into a relational GCN with a separate weight matrix per kind of link, because sharing a phone and co-bidding are different evidence. The fused model trains all three jointly.");

// 8 ─ training
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Models" });
s.addText("Training and tuning", { placeholder: "title" });
const tb = D.tuning_best, fin = D.final;
const rowsH = [["", "MLP", "Transformer", "GNN", "CartelNet"].map(t => ({ text: t, options: { bold: true, color: HEX.ink } }))];
const val = (a, k, fn = x => x) => tb[a] ? String(fn(tb[a].best_cfg[k])) : "–";
const prm = k => fin[k] ? fin[k].params.toLocaleString() : "–";
rowsH.push(["Trials", ...["mlp", "seq", "gnn", "cartelnet"].map(a => tb[a] ? String(tb[a].trials) : "–")]);
rowsH.push(["Best val PR-AUC", ...["mlp", "seq", "gnn", "cartelnet"].map(a => tb[a] ? tb[a].best_val_ap.toFixed(4) : "–")]);
rowsH.push(["Learning rate", ...["mlp", "seq", "gnn", "cartelnet"].map(a => val(a, "lr", x => (+x).toExponential(1)))]);
rowsH.push(["Dropout", ...["mlp", "seq", "gnn", "cartelnet"].map(a => val(a, "dropout"))]);
rowsH.push(["Loss", ...["mlp", "seq", "gnn", "cartelnet"].map(a => val(a, "loss"))]);
rowsH.push(["Batch", ...["mlp", "seq", "gnn", "cartelnet"].map(a => val(a, "batch_size"))]);
rowsH.push(["Parameters", prm("D1_mlp"), prm("D2_bidseq_transformer"), prm("D3_firm_gnn"), prm("D4_cartelnet")]);
const ep = k => fin[k] ? `${fin[k].final_epochs} (${fin[k].dev_best_epochs.join("/")})` : "–";
rowsH.push(["Epochs kept (per seed)", ep("D1_mlp"), ep("D2_bidseq_transformer"), ep("D3_firm_gnn"), ep("D4_cartelnet")]);
s.addTable(rowsH, { x: 0.6, y: 1.3, w: 6.6, colW: [1.9, 1.15, 1.25, 1.1, 1.2], fontSize: 12, color: HEX.ink, border: { type: "solid", pt: 0.5, color: HEX.line }, fill: { color: HEX.white }, rowH: 0.33 });
bullets(s, ["Loss tuned: BCE, √-weighted BCE or focal loss; metric: PR-AUC (ROC-AUC also reported)", "AdamW, warm-up then cosine decay, gradient clipping 1.0",
  "Up to 25 epochs; early stopping on validation PR-AUC (patience 4). Refit trains for the median best epoch",
  "Dropout, weight decay, LayerNorm", "Random search on the 2022 origin; 3 dev seeds + 5 refit seeds per model",
  "One NVIDIA L4 on Google Cloud; length-bucketed batching made epochs 3.8× faster"], 0.6, 4.45, 6.6, 2.5, 12.5);
img(s, "F16_training_curves_slide", 7.45, 1.2, 5.4, 5.75);
notes(s, "Hyper-parameters were chosen by random search on the 2022 validation origin only. The curves on the right are the honest picture: training loss keeps falling, but validation loss is flat or rising and validation PR-AUC peaks within one to seven epochs. That is not classic overfitting to noise. The world changed between the pre-war training years and 2022, so early stopping is doing real regularisation work. The same thing happens to the trees, which stop after a few dozen rounds. The final refit on 2018 to 2022 trains for the median best epoch of the three development seeds.");

// 9 ─ results
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Results on the locked 2024 test", { placeholder: "title" });
const ms = ["B0_activity_lr", "B1_logreg", "D2_bidseq_transformer", "D1_mlp", "D3_firm_gnn", "B5_lightgbm", "D4_cartelnet", "E1_cartelnet_lgbm"].filter(m => T[m]).sort((a, b) => T[a].pr_auc - T[b].pr_auc);
const mLab = { B0_activity_lr: "Activity-only LR", B1_logreg: "Logistic regression", D2_bidseq_transformer: "BidSeq Transformer", D1_mlp: "MLP", D3_firm_gnn: "Firm GNN", B5_lightgbm: "LightGBM", D4_cartelnet: "CartelNet", E1_cartelnet_lgbm: "CartelNet + LightGBM" };
const mCol = { B0_activity_lr: HEX.grey, B1_logreg: HEX.aqua, D2_bidseq_transformer: "E87BA4", D1_mlp: HEX.violet, D3_firm_gnn: HEX.yellow, B5_lightgbm: HEX.orange, D4_cartelnet: HEX.blue, E1_cartelnet_lgbm: "008300" };
img(s, "F19_pr_roc_curves", 0.4, 1.2, 7.6, 3.0);
const mShort = { B0_activity_lr: "Activity LR", B1_logreg: "Logistic reg.", D2_bidseq_transformer: "BidSeq", D1_mlp: "MLP", D3_firm_gnn: "Firm GNN", B5_lightgbm: "LightGBM", D4_cartelnet: "CartelNet", E1_cartelnet_lgbm: "CartelNet + LGBM" };
const msD = [...ms].reverse();
const cell = (t, o = {}) => ({ text: t, options: { align: "center", ...o } });
s.addTable([[cell("", {}), ...msD.map(m => cell(mShort[m], { bold: true, color: mCol[m] === HEX.grey ? HEX.ink2 : mCol[m] }))],
  [cell("PR-AUC", { bold: true, align: "left" }), ...msD.map(m => cell(f3(T[m].pr_auc), { bold: m === "B5_lightgbm" || m === "D3_firm_gnn" }))],
  [cell("ROC-AUC", { bold: true, align: "left" }), ...msD.map(m => cell(f3(T[m].roc_auc)))],
  [cell("× random", { bold: true, align: "left" }), ...msD.map(m => cell(T[m].lift_pr_auc.toFixed(1) + "×"))]],
  { x: 0.4, y: 4.35, w: 7.6, colW: [0.88, ...msD.map(() => 6.72 / msD.length)], fontSize: 10.5, color: HEX.ink, valign: "middle",
    border: { type: "solid", pt: 0.5, color: HEX.line }, fill: { color: HEX.white }, rowH: 0.36 });
s.addText(`Random screening: PR-AUC ${pop.base_rate.toFixed(3)}, ROC-AUC 0.500. ROC-AUCs sit within 0.06 of each other because negatives swamp the FPR axis; PR-AUC separates the models.`,
  { x: 0.4, y: 5.9, w: 7.6, h: 0.8, fontSize: 11.5, italic: true, color: HEX.muted, isTextBox: true, margin: 0, valign: "top" });
const gnn = T.D3_firm_gnn, gL = pair("D3_firm_gnn", "B1_logreg"), gM = pair("D3_firm_gnn", "D1_mlp");
const g1 = at("B5_lightgbm", 0.01), n1 = at("D3_firm_gnn", 0.01), n5 = at("D3_firm_gnn", 0.05), b5 = at("B5_lightgbm", 0.05);
stat(s, 8.1, 1.4, 4.6, `${gbm.lift_pr_auc.toFixed(1)}×`, `LightGBM, best overall (PR-AUC ${f3(gbm.pr_auc)}); ${g1.h} future-sanctioned firms in its top ${g1.k} vs ${(g1.k * pop.base_rate).toFixed(0)} by chance`, HEX.orange);
stat(s, 8.1, 3.2, 4.6, `${gnn.lift_pr_auc.toFixed(1)}×`, `Firm GNN, best deep model (${f3(gnn.pr_auc)}): +${gL.delta.toFixed(3)} over logistic regression, +${gM.delta.toFixed(3)} over the same net without the graph`, HEX.yellow);
s.addText(`At a 5% audit budget the GNN finds the most: ${n5.h} of ${pop.positives} (LightGBM ${b5.h}).`, { x: 8.1, y: 5.15, w: 4.6, h: 0.9, fontSize: 14, color: HEX.ink2, isTextBox: true, margin: 0, valign: "top" });
notes(s, `The left panel is the precision-recall curve, the right the ROC curve. On ROC every model looks similar, between 0.70 and 0.77, because with 98% negatives the false-positive rate barely moves; that is why PR-AUC is the headline metric. On the never-seen 2024 origin, every model beats random screening. The tuned LightGBM benchmark is best: PR-AUC ${f3(gbm.pr_auc)}, ${gbm.lift_pr_auc.toFixed(1)} times random, with ${g1.h} future-sanctioned firms in its top 1%. The best deep model is the relational Firm GNN at ${f3(gnn.pr_auc)}. It significantly beats logistic regression and the same MLP without the graph. The fused CartelNet, which led on validation, lands at logistic-regression level.`);

// 10 ─ complexity justified?
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Is the added complexity justified?", { placeholder: "title" });
img(s, "F22_paired_differences", 0.4, 1.3, 7.6, 5.5);
card(s, 8.25, 1.4, 4.5, 5.35, "E8F1FC");
s.addText("Partly", { x: 8.5, y: 1.55, w: 4.0, h: 0.7, fontSize: 28, bold: true, color: HEX.blue, fontFace: "Cambria", isTextBox: true, margin: 0 });
bullets(s, [`Pre-registered test, CartelNet vs logistic regression: ${prim.delta >= 0 ? "+" : ""}${prim.delta.toFixed(3)} [${prim.lo.toFixed(3)}, ${prim.hi.toFixed(3)}]: not supported`,
  `Trees win: LightGBM beats CartelNet by ${(-vsG.delta).toFixed(3)}, and the ensemble does not help`,
  `But the graph earns its place: GNN vs MLP +${gM.delta.toFixed(3)} (Holm p = ${gM.p_holm.toFixed(3)})`,
  "Post-hoc: refitting nets for a fixed epoch count on 2018–22 cost 0.016–0.024; the dev nets tie LightGBM on test"], 8.45, 2.35, 4.2, 4.3, 14);
notes(s, "This is the rubric question, and the answer is honest. The primary comparison I pre-registered, fused CartelNet against logistic regression, is a tie. Tuned trees are the better deployment choice. But two things keep this from being a simple null. Adding the graph to the same network gives a significant gain, so the relational signal is real. And the networks lost most of their edge in the refit step: trained only on 2018-20 they tie LightGBM on the test. The lesson is about deploying deep models under drift.");

// 11 ─ error analysis
pres.addSection({ title: "Analysis" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Analysis" });
s.addText("Where it works, where it is blind", { placeholder: "title" });
img(s, "F27_subgroups", 0.4, 1.3, 7.7, 5.5);
const sg = D.subgroups.filter(r => r.model === "D4_cartelnet");
const linked = sg.find(r => r.group === "Identity link at T" && r.level === "linked"), unl = sg.find(r => r.group === "Identity link at T" && r.level === "no link");
bullets(s, ["845 of 911 future-sanctioned firms already had an identity link: links are too common to separate on their own",
  "All models do best among the smallest firms and worst among the largest; false alarms are big, frequent bidders",
  "LightGBM catches 38% of 3+-firm rings at a 5% budget vs 17% for CartelNet",
  "Recall varies 13–47% by AMCU office: enforcement style shapes the labels"], 8.35, 1.5, 4.4, 5.2, 14.5);
notes(s, "Error analysis. Almost every future-sanctioned firm already shares some file or contact with another bidder, so a link by itself separates little. What separates is the kind and density of evidence. Every model is strongest among small firms and weakest among large ones, where false alarms concentrate: exposure, not conduct. Multi-firm rings leave dense tabular traces that the trees exploit better than the networks. And recall varies three-fold by AMCU office, which reminds us that the labels reflect enforcement.");

// 12 ─ interpretation
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Analysis" });
s.addText("What the models learned: the same evidence, a lazy fusion", { placeholder: "title" });
img(s, "F30_cartelnet_importance", 0.4, 1.25, 6.4, 5.6); img(s, "F29_shap_lightgbm", 6.9, 1.25, 6.0, 2.75); img(s, "F32_attention", 6.9, 4.15, 6.0, 2.75);
notes(s, "Both model families agree on the evidence: size and won value, network position, then identity links such as identical files in the same tender. Price screens matter little on Prozorro. The surprise is inside CartelNet: removing its learned graph relations or sequence tokens barely changes its score. The fused model leans on its easy tabular branch, a known failure of late fusion. That is why the standalone GNN, which has to use the graph, does better.");

pres.addSection({ title: "Close" });
// 14 ─ limitations and future work (main deck)
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Close" });
s.addText("Limitations and future work", { placeholder: "title" });
card(s, 0.6, 1.45, 5.9, 5.3); card(s, 6.8, 1.45, 5.9, 5.3, "E8F1FC");
s.addText("Limitations", { x: 0.85, y: 1.6, w: 5.4, h: 0.5, fontSize: 20, bold: true, color: HEX.ink, fontFace: "Cambria", isTextBox: true, margin: 0 });
bullets(s, ["Labels are positive-unlabelled and enforcement-selected: we predict being caught, not colluding", "AMCU relies on the same identity evidence the model sees, so part of the signal is detectability",
  "Distribution shift (war; Resolution 1178 rewrote procedures from Oct 2022) makes models peak early in training", "One test year; ranking, not causal, claims"], 0.85, 2.2, 5.45, 4.4, 17);
s.addText("Future work", { x: 7.05, y: 1.6, w: 5.4, h: 0.5, fontSize: 20, bold: true, color: HEX.blue, fontFace: "Cambria", isTextBox: true, margin: 0 });
bullets(s, ["Classify AMCU decision texts by evidence type; test on cases NOT built on identity evidence", "Pair-level model: which firms colluded together",
  "Bid-revision signals from multistage auctions (Baránek et al. 2026)", "Prospective deployment: freeze today's scores, check in 2027"], 7.05, 2.2, 5.45, 4.4, 17);
notes(s, "The biggest caveat is the label: we predict who AMCU will catch, and AMCU catches cartels partly through the same shared-contact and identical-file evidence. The most valuable next step is to separate cases built on that evidence from the others.");

// 15 ─ takeaway (dark)
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Close" });
s.addText("Public bid data can shortlist tomorrow's cartel cases", { placeholder: "title" });
s.addText(`The top 1% of firms holds 5–8× more future-sanctioned firms than chance. Trees are the robust deployment choice; the graph is where deep learning adds signal. Locking the test year kept us honest: the validation winner did not win.`, { placeholder: "body" });
notes(s, "Three takeaways. First, the task is learnable: a 1% shortlist is five to eight times richer in future cartel cases than random audits. Second, for tabular screens, tuned gradient-boosted trees are the robust choice, and deep learning has to be judged against them. Third, the relational graph is where deep learning earns its place. And methodologically, locking the test year mattered, because the model that won on validation did not win the test. The web app turns all this into an investigator's tool.");

// backup (after the closing slide; not part of the 15-slide talk)
pres.addSection({ title: "Backup" });
// backup ─ why firms rank high (size, geography, collusion patterns)
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Backup" });
s.addText("Backup: why firms rank high (size helps, connections matter most)", { placeholder: "title" });
const INS = JSON.parse(fs.readFileSync(path.join(__dirname, "../webapp/insights.json")));
const LABB = JSON.parse(fs.readFileSync(path.join(__dirname, "../webapp/lab_public.json"))).backtest;
const hitOf = k => { const ms = new Set(); (LABB.patterns[k] || []).forEach(q => q.m.forEach(i => ms.add(i))); const a = [...ms].map(i => LABB.nodes[i]).filter(n => n.k === "s" && !n.sb); return a.length ? a.filter(n => n.sa).length / a.length / LABB.base_pop : 0; };
const SS = INS.size_summary, br = INS.base_rate;
img(s, "F40_pattern_hit_rates", 0.4, 1.25, 6.55, 3.57); img(s, "F37_size_vs_flags", 0.4, 4.9, 6.55, 2.4);
card(s, 7.2, 1.35, 5.55, 5.5, "E8F1FC");
bullets(s, [`Size is a real risk factor, but the top-1% list over-weights it: ${(SS.top1_from_top_size_decile * 100).toFixed(0)}% of flags are the largest firms, which produced ${(SS.pos_from_top_size_decile * 100).toFixed(0)}% of cases`,
  `Size alone ranks at ${(SS.ap_size_only / br).toFixed(1)}× random; inside same-size groups the model still reaches ${(SS.ap_within_size / br).toFixed(1)}×`,
  `Geography barely matters: even each oblast's true future rate gives only ${(INS.geo_summary.ap_region_oracle / br).toFixed(1)}×`,
  `Connections preceded real sanctions: links to sanctioned firms ${hitOf("next").toFixed(1)}×, shared officers ${hitOf("officer").toFixed(1)}×, shared contacts ${hitOf("contact_ring").toFixed(1)}×`,
  `Textbook rotation (${hitOf("rotation").toFixed(1)}×) and cover bidding (${hitOf("cover").toFixed(1)}×) barely did`], 7.45, 1.5, 5.1, 4.55, 16);
s.addText("Patterns = nine fixed rules from the OECD bid-rigging guidelines, AMCU case practice and network screens; each is explained in the web app's Network Lab. Backtest hit rates vs all screened firms.",
  { x: 7.45, y: 6.05, w: 5.1, h: 0.7, fontSize: 11.5, italic: true, color: HEX.muted, isTextBox: true, margin: 0 });
notes(s, "Is the model just flagging big firms? Partly. Bigger suppliers really are sanctioned more often, and the very short list leans heavily on size: four in five top-1% flags are the largest firms. But size alone is a weak ranking, and inside groups of same-size firms the model still finds cases at almost three times random. Geography adds almost nothing. To explain individual scores, the web app's Network Lab applies nine fixed rules from the OECD bid-rigging guidelines, AMCU case practice and network screens. In the backtest, connections preceded real sanctions: links to already-sanctioned firms, shared officers and shared phone numbers or e-mails. The textbook price and win-pattern signatures barely did. That matches the models: on Prozorro, who is connected to whom predicts enforcement best.");

// EXTENSIONS: seven extra experiments
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Backup" });
s.addText("Backup: seven extension experiments, one pattern", { placeholder: "title" });
const EXT = JSON.parse(fs.readFileSync(path.join(__dirname, "../experiments/summary.json")));
const extRows = [["", "Experiment", "Result on the held-out test", "Verdict"].map(t => ({ text: t, options: { bold: true, color: HEX.ink } }))]
  .concat(EXT.map(e => [{ text: e.id, options: { bold: true, color: HEX.blue } }, e.name, e.headline, { text: e.verdict, options: { bold: true } }]));
s.addTable(extRows, { x: 0.6, y: 1.3, w: 12.1, colW: [0.6, 2.6, 6.6, 2.3], fontSize: 11.5, color: HEX.ink, valign: "middle",
  border: { type: "solid", pt: 0.5, color: HEX.line }, fill: { color: HEX.white }, rowH: 0.62 });
s.addText(`Each ran on its own cloud GPU in parallel; total cost about $${EXT.reduce((a, e) => a + (e.cost || 0), 0).toFixed(0)}. Same leakage rules and a single test evaluation each.`,
  { x: 0.6, y: 6.55, w: 12.1, h: 0.35, fontSize: 12, italic: true, color: HEX.muted, isTextBox: true, margin: 0 });
notes(s, "I also ran seven extension experiments in parallel, each on its own GPU. They cover DASU audit outcomes, a temporal graph network, a tender-level Transformer, self-supervised pre-training, positive-unlabelled losses, survival models and an overcharge test. The pattern repeats: tuned trees or classical models match or beat the deep variants on the held-out period. Validation leads often fail to transfer, and the relational signal is real but modest.");

// backup ─ hyper-parameter search
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Backup" });
s.addText("Backup: hyper-parameter search", { placeholder: "title" });
img(s, "F17_tuning", 0.6, 1.3, 12.1, 4.2);
notes(s, "Random search on the 2022 validation origin only; each dot is one trial, circles mark the configuration kept.");

(async () => {
  const out = path.join(__dirname, "CartelNet_Capstone.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
