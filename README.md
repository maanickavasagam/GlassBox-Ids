# 🛡️ GlassBox IDS

### Explainable Machine Learning System for Network Intrusion Detection

GlassBox IDS classifies network connections as **Normal, DoS, Probe, R2L, or U2R**
— and, crucially, **explains *why*** it made each decision using SHAP. It pairs a
strong tree-ensemble classifier with per-prediction explainability and a polished,
animated Streamlit dashboard.

> A glass box, not a black box: every verdict ships with a reason, not just a label.

---

## ✨ Highlights

- **Two-model bake-off** — Random Forest *and* XGBoost are trained; the higher
  macro-F1 model is automatically selected and deployed.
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

The deployed model (**XGBoost**, macro F1 ≈ **0.54**) is strong on the common classes
and, as expected in intrusion detection, weaker on the rare ones:

| Class  | Precision | Recall | F1     | Note |
|--------|-----------|--------|--------|------|
| DoS    | 0.96      | 0.80   | 0.87   | flooding attacks |
| Normal | 0.66      | 0.97   | 0.79   | legitimate traffic |
| Probe  | 0.86      | 0.72   | 0.78   | scanning / recon |
| R2L    | 0.81      | 0.01   | 0.02   | remote-to-local (rare) |
| U2R    | 0.77      | 0.15   | 0.25   | privilege escalation (rarest) |

> **Why report per-class F1?** Overall accuracy (~76%) hides the fact that R2L and
> U2R are barely detected. Those classes make up **under 1%** of the training data —
> class imbalance in IDS is a known, active research challenge, not something fixable
> by tuning alone. The rare attacks (like U2R) are often the *most dangerous*, which
> is exactly why we surface the failure instead of averaging it away.

---

## 🎓 About

Built as a Machine Learning course project. This is a **pure ML** system — no deep
learning — focused on the combination of solid tree-ensemble classification with
first-class explainability.
