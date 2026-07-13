# 🛡️ GlassBox IDS

### Explainable Machine Learning System for Network Intrusion Detection

GlassBox IDS classifies network connections as **Normal, DoS, Probe, R2L, or U2R**
— and, crucially, **explains *why*** it made each decision using SHAP. It pairs a
strong tree-ensemble classifier with per-prediction explainability and a polished,
animated Streamlit dashboard.

> A glass box, not a black box: every verdict ships with a reason, not just a label.

---

## ✨ Highlights

- **Model bake-off** — Random Forest, XGBoost, and an XGBoost + SMOTE variant are
  trained; the higher macro-F1 model is automatically selected and deployed.
- **SHAP explainability** — global feature importance + per-prediction attributions
  translated into a plain-English sentence any analyst can read.
- **Honest evaluation** — per-class precision / recall / F1 (not just a flattering
  accuracy number), so rare-class weaknesses are visible.
- **Premium dashboard** — animated, glassmorphic UI with a **dark / light** toggle,
  a live-detection tab, a performance tab, an animated pipeline walkthrough, and a guide.
- **No retraining on load** — the dashboard reads pre-trained artifacts from disk, so it opens instantly.

---

## 🧱 Tech Stack

`Python` · `scikit-learn` · `XGBoost` · `SHAP` · `Streamlit` · `pandas` · `NumPy` · `Matplotlib`

**Dataset:** [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) — the standard
benchmark for intrusion detection (41 features + label).

---

## 📁 Project Structure

```
glassbox_ids/
├── data/                     # dataset + processed .pkl arrays (generated)
├── models/                   # trained models, plots, encoders (generated)
├── src/
│   ├── download_data.py      # downloads the NSL-KDD dataset
│   ├── preprocess.py         # cleans, encodes, scales → .pkl arrays
│   ├── train.py              # trains Random Forest + XGBoost
│   ├── evaluate.py           # per-class metrics, confusion matrices, picks winner
│   ├── train_smote.py        # SMOTE experiment to lift rare-class recall
│   └── explain.py            # SHAP global summary + per-sample waterfalls
├── app.py                    # the Streamlit dashboard
├── theme.py                  # dashboard styling (dark/light themes + CSS)
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Build the models (run once, in order)
```bash
python src/download_data.py   # fetch NSL-KDD into data/
python src/preprocess.py      # encode, scale, save arrays
python src/train.py           # train RF + XGBoost
python src/evaluate.py        # metrics + confusion matrices + pick winner
python src/explain.py         # SHAP summary + waterfall plots
```

### 3. Launch the dashboard
```bash
streamlit run app.py
```
Then open **http://localhost:8501** in your browser.

---

## ☁️ Deploy a live link (Streamlit Community Cloud)

The repo is deploy-ready — the trained model and test files are committed, so the
hosted app runs without downloading or retraining anything.

1. Push this project to a public GitHub repo (already done).
2. Go to **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.
3. Click **New app** and select:
   - **Repository:** your `GlassBox-Ids` repo
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Python version:** `3.13` (also pinned in `.python-version`)
4. Click **Deploy**. First build takes a few minutes while it installs the
   pinned dependencies.
5. You'll get a public URL like `https://glassbox-ids.streamlit.app`.

> The dependency versions in `requirements.txt` are pinned to match the versions
> the models were trained with, so the pickled artifacts load cleanly in the cloud.

---

## 🖥️ The Dashboard

| Tab | What it does |
|-----|--------------|
| **🔍 Live Detection** | Pick a real test connection → see the color-coded prediction, confidence bars, a SHAP contribution chart, and a plain-English explanation of *why*. |
| **📊 Model Performance** | Dataset stats, per-class precision/recall/F1 table, the confusion matrix, and the global top-15 SHAP feature importance. |
| **🧠 How It Works** | Problem statement, our solution, an **animated end-to-end pipeline**, architecture, and what makes the project innovative. |
| **📖 Guide** | Step-by-step setup and a 30-second tour of the interface. |

A **dark / light** toggle in the sidebar restyles the entire UI — charts included — instantly.

---

## 🧠 How It Works

```
📥 Ingest → 🧹 Preprocess → 🌲 Classify → 🔬 Explain → 🛡️ Verdict
```

1. **Ingest** — load NSL-KDD connection records (41 features).
2. **Preprocess** — label-encode categoricals (`protocol_type`, `service`, `flag`),
   scale numerics with `StandardScaler` (fit on train only).
3. **Classify** — Random Forest & XGBoost predict one of five classes;
   the winner is chosen by macro F1.
4. **Explain** — SHAP `TreeExplainer` computes exact per-feature attributions.
5. **Verdict** — label + confidence + human-readable reasoning.

---

## 📊 Results

Three models were compared. The deployed model is **XGBoost + SMOTE**
(macro F1 ≈ **0.58**), chosen automatically for the best macro F1:

| Model | Macro F1 | Accuracy |
|-------|----------|----------|
| Random Forest (balanced) | 0.482 | 0.747 |
| XGBoost | 0.542 | 0.761 |
| **XGBoost + SMOTE** ✅ | **0.583** | **0.773** |

Per-class breakdown of the deployed model:

| Class  | Precision | Recall | F1     | Note |
|--------|-----------|--------|--------|------|
| DoS    | 0.96      | 0.81   | 0.88   | flooding attacks |
| Normal | 0.67      | 0.97   | 0.79   | legitimate traffic |
| Probe  | 0.85      | 0.70   | 0.77   | scanning / recon |
| R2L    | 0.98      | 0.09   | 0.16   | remote-to-local (rare) |
| U2R    | 0.61      | 0.21   | 0.31   | privilege escalation (rarest) |

> **The rare-class problem.** R2L and U2R make up **under 1%** of the training data,
> so a plain classifier barely detects them (R2L recall was ~0.002). Applying **SMOTE**
> — synthetic oversampling of those two classes — lifted R2L F1 from 0.004 → **0.158**
> and U2R F1 from 0.25 → **0.31**, raising macro F1 from 0.54 → **0.58**. Class
> imbalance in IDS is an active research challenge; SMOTE helps but doesn't fully solve
> it. We report **per-class F1** precisely so these gains (and remaining gaps) stay
> visible instead of being hidden by a flattering ~77% accuracy. Reproduce with
> `python src/train_smote.py`.

---

## 🎓 About

Built as a Machine Learning course project. This is a **pure ML** system — no deep
learning — focused on the combination of solid tree-ensemble classification with
first-class explainability.
