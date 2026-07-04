"""
GlassBox IDS — Explainable ML System for Network Intrusion Detection
====================================================================
A Streamlit dashboard that loads the pre-trained model from disk (it never
retrains on load) and lets the user:

  • Tab 1  Live Detection    — classify a connection + SHAP explanation
  • Tab 2  Model Performance — confusion matrix, per-class F1, global SHAP
  • Tab 3  How It Works      — problem, architecture, animated pipeline, flow
  • Tab 4  Guide             — how to run the project and use the dashboard

Run with:  streamlit run app.py
"""

import os
import pickle

import numpy as np
import pandas as pd
import joblib
import shap
import streamlit as st
import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt

from theme import get_css, get_palette, CLASS_COLORS

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# The 41 NSL-KDD feature names, in the exact order the model expects them
FEATURE_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serr_rate",
    "srv_serr_rate", "rerr_rate", "srv_rerr_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serr_rate",
    "dst_host_srv_serr_rate", "dst_host_rerr_rate",
    "dst_host_srv_rerr_rate",
]
RAW_COLUMNS = FEATURE_NAMES + ["label", "difficulty"]

# Short human-readable descriptions for the most-used features (plain English)
FEATURE_MEANING = {
    "src_bytes": "bytes sent from source to destination",
    "dst_bytes": "bytes sent from destination back to source",
    "count": "connections to the same host in the last 2 seconds",
    "srv_count": "connections to the same service in the last 2 seconds",
    "same_srv_rate": "fraction of connections to the same service",
    "diff_srv_rate": "fraction of connections to different services",
    "dst_host_same_src_port_rate": "rate of connections from the same source port",
    "dst_host_srv_count": "connections to the same service on the destination host",
    "dst_host_count": "connections to the destination host",
    "dst_host_serr_rate": "rate of SYN errors on the destination host",
    "dst_host_rerr_rate": "rate of REJ errors on the destination host",
    "serr_rate": "rate of SYN ('half-open') connection errors",
    "rerr_rate": "rate of rejected connection errors",
    "flag": "connection status flag",
    "service": "network service on the destination (http, ftp, ...)",
    "protocol_type": "transport protocol (tcp, udp, icmp)",
    "logged_in": "whether the session was successfully logged in",
    "duration": "length of the connection in seconds",
    "num_failed_logins": "number of failed login attempts",
    "hot": "number of 'hot' indicators (sensitive access)",
}


# ══════════════════════════════════════════════════════════════════════════════
#  Cached loaders — run once, then reused across every interaction
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_artifacts():
    """
    Loads the winning model, its metadata, and the class-label encoder.
    Cached as a 'resource' because these are live Python objects, not data.
    Returns (model, class_encoder, meta) or raises a clear error.
    """
    model         = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
    class_encoder = joblib.load(os.path.join(MODELS_DIR, "class_encoder.pkl"))
    with open(os.path.join(MODELS_DIR, "best_model_meta.pkl"), "rb") as fh:
        meta = pickle.load(fh)
    return model, class_encoder, meta


@st.cache_resource(show_spinner=False)
def build_explainer(_model):
    """
    Builds a SHAP TreeExplainer for the loaded model.
    The leading underscore tells Streamlit not to hash the model object.
    tree_path_dependent mode works for both XGBoost and Random Forest.
    """
    return shap.TreeExplainer(_model, feature_perturbation="tree_path_dependent")


@st.cache_data(show_spinner=False)
def load_test_data():
    """
    Loads the scaled test feature matrix and its string labels.
    Cached as 'data' since these are plain arrays.
    """
    with open(os.path.join(DATA_DIR, "X_test.pkl"), "rb") as fh:
        X_test = pickle.load(fh)
    with open(os.path.join(DATA_DIR, "y_test.pkl"), "rb") as fh:
        y_test = pickle.load(fh)
    return X_test, y_test


@st.cache_data(show_spinner=False)
def load_raw_test():
    """
    Loads the ORIGINAL, unscaled test file so we can show human-readable
    feature values in the UI (the model uses scaled values internally).
    Row order matches X_test because preprocessing preserved it.
    """
    path = os.path.join(DATA_DIR, "KDDTest+.txt")
    raw = pd.read_csv(path, header=None, names=RAW_COLUMNS)
    raw = raw.drop(columns=["difficulty"])
    return raw


# ══════════════════════════════════════════════════════════════════════════════
#  Prediction + explanation helpers
# ══════════════════════════════════════════════════════════════════════════════
def predict_row(model, class_encoder, x_row):
    """
    Predicts the class of a single scaled feature row.
    Returns (predicted_class_name, {class_name: probability}).
    """
    proba   = model.predict_proba(x_row.reshape(1, -1))[0]
    classes = list(class_encoder.classes_)
    pred    = classes[int(np.argmax(proba))]
    conf    = {cls: float(p) for cls, p in zip(classes, proba)}
    return pred, conf


def shap_for_row(explainer, x_row, class_idx):
    """
    Computes SHAP contributions for one row toward one output class.
    Returns a 1-D array of per-feature contributions (length 41).
    """
    sv = explainer(x_row.reshape(1, -1))
    values = sv.values  # shape (1, 41, n_classes) for multi-class trees
    if values.ndim == 3:
        return values[0, :, class_idx]
    return values[0]


def describe_value(feature, scaled_value, raw_value):
    """
    Turns a feature's value into a plain-English 'unusually high / low /
    typical' phrase by looking at how far its scaled value sits from 0
    (0 = average connection in the training data).
    """
    # Categorical features are described by their actual category, not high/low
    if feature in ("protocol_type", "service", "flag"):
        return f"was '{raw_value}'"
    if scaled_value >= 0.6:
        return "was unusually high"
    if scaled_value <= -0.6:
        return "was unusually low"
    return "was around normal levels"


def build_explanation(pred_class, shap_values, x_row_scaled, raw_row):
    """
    Produces the plain-English sentence describing WHY the model made its
    call, using the top SHAP contributors that pushed toward the prediction.
    Example: "flagged as DoS mainly because same_srv_rate was unusually low
    and count was unusually high."
    """
    # Rank features by how strongly they pushed TOWARD the predicted class
    order = np.argsort(shap_values)[::-1]          # most positive first
    top   = [i for i in order if shap_values[i] > 0][:2]
    if not top:                                     # fallback: largest magnitude
        top = np.argsort(np.abs(shap_values))[::-1][:2]

    # Build a readable clause for each of the top drivers
    clauses = []
    for idx in top:
        fname   = FEATURE_NAMES[idx]
        meaning = FEATURE_MEANING.get(fname, fname.replace("_", " "))
        phrase  = describe_value(fname, x_row_scaled[idx], raw_row[fname])
        clauses.append(f"<b>{fname}</b> ({meaning}) {phrase}")

    joined = " and ".join(clauses)
    verb = "looks like normal traffic" if pred_class == "Normal" \
           else f"was flagged as <b>{pred_class}</b>"
    return f"This connection {verb} mainly because {joined}."


# ══════════════════════════════════════════════════════════════════════════════
#  Chart builders (themed to match the active dark/light palette)
# ══════════════════════════════════════════════════════════════════════════════
def shap_waterfall_fig(shap_values, x_row_scaled, raw_row, pred_class, theme, top_n=12):
    """
    Builds a themed horizontal SHAP contribution chart (a waterfall-style
    view): red bars push the prediction up, blue bars pull it down.
    Only the top_n most influential features are shown, biggest first.
    """
    pal = get_palette(theme)

    # Select the top_n features by absolute contribution
    order = np.argsort(np.abs(shap_values))[::-1][:top_n]
    order = order[::-1]  # reverse so the biggest ends up at the top of the plot

    contribs = shap_values[order]
    # Label each bar with the feature name and its human-readable value
    labels = []
    for i in order:
        fname = FEATURE_NAMES[i]
        val   = raw_row[fname]
        # Keep numeric labels compact
        val_str = val if isinstance(val, str) else f"{val:g}"
        labels.append(f"{fname} = {val_str}")

    # Positive contributions get the class colour; negative get a cool blue
    up_color   = CLASS_COLORS.get(pred_class, pal["accent"])
    down_color = "#3b82f6"
    colors = [up_color if c > 0 else down_color for c in contribs]

    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=130)
    fig.patch.set_alpha(0)          # transparent so the card shows through
    ax.set_facecolor("none")

    y_pos = np.arange(len(contribs))
    ax.barh(y_pos, contribs, color=colors, height=0.68, zorder=3)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9, color=pal["text"])
    ax.axvline(0, color=pal["faint"], linewidth=1)
    ax.set_xlabel("SHAP contribution  (→ pushes toward prediction)",
                  fontsize=9.5, color=pal["muted"])

    # Strip chart junk for a clean, modern look
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(pal["grid"])
    ax.tick_params(colors=pal["muted"], length=0)
    ax.grid(axis="x", color=pal["grid"], linewidth=0.6, alpha=0.5, zorder=0)
    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  Small HTML render helpers
# ══════════════════════════════════════════════════════════════════════════════
def confidence_bars_html(conf):
    """Builds the animated per-class confidence bars as an HTML string."""
    rows = ""
    # Sort so the most likely class appears at the top
    for cls, prob in sorted(conf.items(), key=lambda kv: kv[1], reverse=True):
        color = CLASS_COLORS.get(cls, "#64748b")
        pct   = prob * 100
        rows += f"""
        <div class="conf-row">
            <div class="conf-name">{cls}</div>
            <div class="conf-track">
                <div class="conf-fill" style="width:{pct:.1f}%; --cc:{color};"></div>
            </div>
            <div class="conf-pct">{pct:.1f}%</div>
        </div>"""
    return f'<div class="conf-wrap">{rows}</div>'


def feature_table_html(raw_row, highlight=None):
    """Builds a compact HTML table of a connection's raw feature values."""
    highlight = highlight or set()
    rows = ""
    for fname in FEATURE_NAMES:
        val = raw_row[fname]
        val_str = val if isinstance(val, str) else f"{val:g}"
        rows += f"<tr><td>{fname}</td><td>{val_str}</td></tr>"
    return f'<table class="ftable">{rows}</table>'


# ══════════════════════════════════════════════════════════════════════════════
#  Page setup + theme
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="GlassBox IDS",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme lives in session state so the toggle persists across reruns
if "theme" not in st.session_state:
    st.session_state.theme = "dark"

# Inject the full themed stylesheet
st.markdown(get_css(st.session_state.theme), unsafe_allow_html=True)


# ── Sidebar: branding, theme toggle, live status ─────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div style="padding:6px 2px 14px;">
          <div style="display:flex; align-items:center; gap:11px;">
            <div style="width:40px;height:40px;border-radius:12px;
                 background:linear-gradient(135deg,var(--accent),var(--accent2));
                 display:flex;align-items:center;justify-content:center;
                 font-size:21px;box-shadow:0 8px 20px -8px var(--accent);">🛡️</div>
            <div>
              <div style="font-family:'Space Grotesk';font-weight:700;
                   font-size:19px;color:var(--text);line-height:1;">GlassBox IDS</div>
              <div style="font-size:11px;color:var(--muted);letter-spacing:.05em;
                   margin-top:3px;">EXPLAINABLE INTRUSION DETECTION</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Theme selector — flips the palette instantly on change
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    theme_choice = st.radio(
        "Appearance",
        options=["🌙  Dark", "☀️  Light"],
        index=0 if st.session_state.theme == "dark" else 1,
        label_visibility="collapsed",
    )
    new_theme = "dark" if theme_choice.strip().startswith("🌙") else "light"
    if new_theme != st.session_state.theme:
        st.session_state.theme = new_theme
        st.rerun()

    st.markdown("<hr class='hr' style='margin:18px 0'>", unsafe_allow_html=True)

    # Try loading everything up front so the sidebar can show live status
    load_error = None
    try:
        model, class_encoder, meta = load_artifacts()
        X_test, y_test = load_test_data()
        raw_test = load_raw_test()
        explainer = build_explainer(model)
    except Exception as err:  # surface a friendly message instead of a stack trace
        load_error = str(err)

    if load_error is None:
        st.markdown(
            f"""
            <div style="font-size:12px;color:var(--muted);line-height:1.9;">
              <div style="display:flex;align-items:center;gap:8px;margin-bottom:10px;">
                <span class="hero-dot"></span>
                <span style="color:var(--accent);font-weight:600;">System online</span>
              </div>
              <div>Active model &nbsp;·&nbsp; <b style="color:var(--text)">{meta['name']}</b></div>
              <div>Macro F1 &nbsp;·&nbsp; <b style="color:var(--text)">{meta['macro_f1']:.3f}</b></div>
              <div>Test records &nbsp;·&nbsp; <b style="color:var(--text)">{len(X_test):,}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.error("Model files not found. Run the pipeline first (see Guide tab).")

    st.markdown("<hr class='hr' style='margin:18px 0'>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:11px;color:var(--faint);line-height:1.7;'>"
        "Random Forest · XGBoost · SHAP<br>NSL-KDD benchmark dataset<br>"
        "Built for ML coursework</div>",
        unsafe_allow_html=True,
    )

# If loading failed, stop here with guidance (the Guide explains the fix)
if load_error is not None:
    st.markdown(get_css(st.session_state.theme), unsafe_allow_html=True)
    st.error(
        "⚠️ Could not load model artifacts.\n\n"
        "Run the pipeline once before launching the dashboard:\n\n"
        "```\npython src/preprocess.py\npython src/train.py\n"
        "python src/evaluate.py\npython src/explain.py\n```"
    )
    st.stop()


# ── Hero header ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
      <div class="hero-badge"><span class="hero-dot"></span> Machine Learning · Explainable AI</div>
      <div class="hero-title">See <span class="grad">why</span> the model<br>flags an intrusion.</div>
      <div class="hero-sub">
        GlassBox IDS classifies network connections as Normal, DoS, Probe, R2L or U2R —
        and opens the black box with SHAP so every decision comes with a reason,
        not just a label.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
#  TABS
# ══════════════════════════════════════════════════════════════════════════════
tab_detect, tab_perf, tab_how, tab_guide = st.tabs([
    "🔍  Live Detection",
    "📊  Model Performance",
    "🧠  How It Works",
    "📖  Guide",
])


# ──────────────────────────────────────────────────────────────────────────────
#  TAB 1 — LIVE DETECTION
# ──────────────────────────────────────────────────────────────────────────────
with tab_detect:
    # Sample picker: let the user jump to a real example of each class
    pick_col, btn_col = st.columns([3, 1])

    with pick_col:
        # Build a friendly list of sample options grouped by their true class
        class_choice = st.selectbox(
            "Choose a connection to inspect",
            options=["Normal", "DoS", "Probe", "R2L", "U2R", "— Any / by index —"],
            index=1,
            help="Pick a class and we'll load a real test connection of that type.",
        )

    with btn_col:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        shuffle = st.button("🎲  Random sample", use_container_width=True)

    # Resolve which test-set row index to explain
    valid_mask = y_test != "Unknown"
    if class_choice == "— Any / by index —":
        row_index = st.slider("Test record index", 0, len(X_test) - 1, 0)
    else:
        # Find all indices of the chosen class, then pick one (random or first)
        candidates = np.where((y_test == class_choice) & valid_mask)[0]
        if len(candidates) == 0:
            st.warning(f"No '{class_choice}' samples in the test set.")
            st.stop()
        if shuffle or f"idx_{class_choice}" not in st.session_state:
            st.session_state[f"idx_{class_choice}"] = int(np.random.choice(candidates))
        row_index = st.session_state[f"idx_{class_choice}"]

    # ── Run the model on the selected row ─────────────────────────────────────
    x_row    = X_test[row_index]
    raw_row  = raw_test.iloc[row_index]
    true_lbl = y_test[row_index]
    pred_class, conf = predict_row(model, class_encoder, x_row)
    top_conf = conf[pred_class]

    # Layout: verdict + confidence on the left, raw features on the right
    left, right = st.columns([1.15, 1])

    with left:
        vc = CLASS_COLORS.get(pred_class, "#64748b")
        correct = "✓ matches ground truth" if pred_class == true_lbl \
                  else f"✗ ground truth: {true_lbl}"
        st.markdown(
            f"""
            <div class="verdict" style="--vc:{vc};">
              <div class="verdict-label">Prediction</div>
              <div class="verdict-class">{pred_class}</div>
              <div class="verdict-tag">{top_conf*100:.1f}% confidence</div>
              <div style="margin-top:14px;font-size:12.5px;color:var(--muted);">{correct}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='eyebrow'>Class probabilities</div>", unsafe_allow_html=True
        )
        st.markdown(confidence_bars_html(conf), unsafe_allow_html=True)

    with right:
        st.markdown("<div class='eyebrow'>Raw connection features</div>",
                    unsafe_allow_html=True)
        st.markdown(
            "<div style='max-height:360px;overflow-y:auto;border:1px solid var(--border);"
            "border-radius:12px;'>" + feature_table_html(raw_row) + "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<hr class='hr'>", unsafe_allow_html=True)

    # ── SHAP explanation for this specific prediction ────────────────────────
    st.markdown(
        "<div class='eyebrow'>Explainability</div>"
        "<div class='section-title'>Which features drove this decision?</div>",
        unsafe_allow_html=True,
    )

    class_idx   = list(class_encoder.classes_).index(pred_class)
    shap_vals   = shap_for_row(explainer, x_row, class_idx)

    chart_col, text_col = st.columns([1.4, 1])
    with chart_col:
        fig = shap_waterfall_fig(
            shap_vals, x_row, raw_row, pred_class, st.session_state.theme
        )
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with text_col:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        explanation = build_explanation(pred_class, shap_vals, x_row, raw_row)
        st.markdown(f"<div class='explain'>{explanation}</div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='margin-top:14px;font-size:12.5px;color:var(--muted);"
            "line-height:1.6;'>Red bars push the model <b style='color:var(--text)'>toward</b> "
            "this class; blue bars push <b style='color:var(--text)'>away</b>. "
            "Bar length = strength of influence.</div>",
            unsafe_allow_html=True,
        )


# ──────────────────────────────────────────────────────────────────────────────
#  TAB 2 — MODEL PERFORMANCE
# ──────────────────────────────────────────────────────────────────────────────
with tab_perf:
    # ── Dataset / model stat cards ────────────────────────────────────────────
    total   = int(valid_mask.sum())
    n_normal = int((y_test == "Normal").sum())
    n_attack = total - n_normal
    attack_pct = 100 * n_attack / total

    c1, c2, c3, c4 = st.columns(4)
    stat_cards = [
        (c1, "Connections evaluated", f"{total:,}", "held-out test set", False),
        (c2, "Attack traffic", f"{attack_pct:.0f}%", f"{n_attack:,} malicious", False),
        (c3, "Active model", meta["name"], "selected by macro F1", True),
        (c4, "Macro F1 score", f"{meta['macro_f1']:.3f}", "unweighted across 5 classes", True),
    ]
    for col, label, value, foot, accent in stat_cards:
        with col:
            cls = "stat-value accent" if accent else "stat-value"
            st.markdown(
                f"""<div class="stat">
                      <div class="stat-label">{label}</div>
                      <div class="{cls}">{value}</div>
                      <div class="stat-foot">{foot}</div>
                    </div>""",
                unsafe_allow_html=True,
            )

    st.markdown("<hr class='hr'>", unsafe_allow_html=True)

    # ── Per-class metrics table (computed live from the saved model) ─────────
    from sklearn.metrics import classification_report

    st.markdown(
        "<div class='eyebrow'>Per-class breakdown</div>"
        "<div class='section-title'>Precision · Recall · F1</div>"
        "<div class='section-desc'>Accuracy alone hides failure on rare classes — "
        "so we report each class separately. R2L and U2R are hard by design: "
        "together they are under 1% of the training data.</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # Predict the whole test set once to build the report
    @st.cache_data(show_spinner=False)
    def full_report():
        """Runs the model on the full test set and returns a metrics DataFrame."""
        preds_int = model.predict(X_test)
        preds = class_encoder.inverse_transform(preds_int.astype(int))
        mask  = y_test != "Unknown"
        report = classification_report(
            y_test[mask], preds[mask], output_dict=True, zero_division=0
        )
        rows = []
        for cls in ["Normal", "DoS", "Probe", "R2L", "U2R"]:
            if cls in report:
                r = report[cls]
                rows.append({
                    "Class": cls,
                    "Precision": round(r["precision"], 3),
                    "Recall": round(r["recall"], 3),
                    "F1": round(r["f1-score"], 3),
                    "Support": int(r["support"]),
                })
        return pd.DataFrame(rows)

    report_df = full_report()
    # Colour the Class column dots via a styled dataframe
    st.dataframe(
        report_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Precision": st.column_config.ProgressColumn(
                "Precision", min_value=0, max_value=1, format="%.3f"),
            "Recall": st.column_config.ProgressColumn(
                "Recall", min_value=0, max_value=1, format="%.3f"),
            "F1": st.column_config.ProgressColumn(
                "F1", min_value=0, max_value=1, format="%.3f"),
        },
    )

    st.markdown("<hr class='hr'>", unsafe_allow_html=True)

    # ── Confusion matrix + global SHAP summary side by side ──────────────────
    cm_col, shap_col = st.columns(2)

    with cm_col:
        st.markdown(
            "<div class='eyebrow'>Confusion matrix</div>"
            "<div class='section-title'>Where predictions land</div>",
            unsafe_allow_html=True,
        )
        # Show the matrix for whichever model is active
        cm_file = "confusion_matrix_xgb.png" if meta["name"] == "XGBoost" \
                  else "confusion_matrix_rf.png"
        cm_path = os.path.join(MODELS_DIR, cm_file)
        if os.path.exists(cm_path):
            st.image(cm_path, use_container_width=True)
        else:
            st.info("Run evaluate.py to generate the confusion matrix.")

    with shap_col:
        st.markdown(
            "<div class='eyebrow'>Global explainability</div>"
            "<div class='section-title'>Top 15 features overall</div>",
            unsafe_allow_html=True,
        )
        shap_path = os.path.join(MODELS_DIR, "shap_summary.png")
        if os.path.exists(shap_path):
            st.image(shap_path, use_container_width=True)
        else:
            st.info("Run explain.py to generate the SHAP summary.")


# ──────────────────────────────────────────────────────────────────────────────
#  TAB 3 — HOW IT WORKS
# ──────────────────────────────────────────────────────────────────────────────
with tab_how:
    # ── Problem statement ─────────────────────────────────────────────────────
    st.markdown(
        """
        <div class="card">
          <div class="eyebrow">The problem</div>
          <div class="section-title">Intrusion detectors are accurate but silent</div>
          <div class="section-desc">
            Traditional ML-based intrusion detection systems output a verdict —
            "attack" or "normal" — with no justification. A security analyst
            staring at thousands of alerts can't act on a black box: they need to
            know <i>why</i> a connection was flagged before they trust it, escalate
            it, or dismiss it as a false alarm. Opacity is a real barrier to
            adoption in security operations.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    # ── Our solution ──────────────────────────────────────────────────────────
    st.markdown(
        """
        <div class="card">
          <div class="eyebrow">Our solution</div>
          <div class="section-title">A glass box, not a black box</div>
          <div class="section-desc">
            GlassBox IDS pairs a strong tree-ensemble classifier with SHAP
            (SHapley Additive exPlanations). Every prediction ships with a
            per-feature breakdown of what drove it, plus a plain-English sentence
            an analyst can read at a glance. Same accuracy — full transparency.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)

    # ── Animated pipeline ─────────────────────────────────────────────────────
    st.markdown(
        "<div class='eyebrow'>End-to-end flow</div>"
        "<div class='section-title' style='margin-bottom:18px'>The live pipeline</div>",
        unsafe_allow_html=True,
    )

    # Five animated nodes connected by moving light beams
    pipeline_nodes = [
        ("01", "📥", "Ingest", "Load NSL-KDD connection records (41 features)", "var(--c-normal)"),
        ("02", "🧹", "Preprocess", "Encode categoricals · scale numerics", "var(--accent)"),
        ("03", "🌲", "Classify", "XGBoost / Random Forest → 5 classes", "var(--accent2)"),
        ("04", "🔬", "Explain", "SHAP TreeExplainer computes attributions", "var(--c-probe)"),
        ("05", "🛡️", "Verdict", "Label + confidence + reasoning", "var(--c-dos)"),
    ]
    nodes_html = ""
    for i, (step, ico, title, desc, color) in enumerate(pipeline_nodes):
        nodes_html += f"""
          <div class="pipe-node" style="--pc:{color}; animation-delay:{i*0.12}s">
            <div class="pstep">{step}</div>
            <div class="ico">{ico}</div>
            <div class="pt">{title}</div>
            <div class="pd">{desc}</div>
          </div>"""
        if i < len(pipeline_nodes) - 1:
            nodes_html += '<div class="pipe-arrow"><div class="beam"></div></div>'

    st.markdown(
        f"<div class='pipe'><div class='pipe-track'>{nodes_html}</div></div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)

    # ── Architecture + innovation, two columns ───────────────────────────────
    arch_col, innov_col = st.columns(2)

    with arch_col:
        st.markdown("<div class='eyebrow'>Architecture</div>"
                    "<div class='section-title' style='margin-bottom:6px'>Stack & components</div>",
                    unsafe_allow_html=True)
        arch_items = [
            ("🧮", "Two-model bake-off",
             "Random Forest and XGBoost are both trained; the higher macro-F1 model is auto-selected as the deployed model."),
            ("⚖️", "Imbalance handling",
             "Balanced class weights lift rare attack classes (R2L, U2R) that make up under 1% of the data."),
            ("🔬", "SHAP TreeExplainer",
             "Exact Shapley values for tree ensembles — global importance and per-prediction attributions."),
            ("🖥️", "Streamlit front-end",
             "Loads pre-trained artifacts from disk; never retrains on page load, so the UI is instant."),
        ]
        rows = ""
        for ico, h, p in arch_items:
            rows += f"""<div class="feat-row">
                <div class="feat-ico">{ico}</div>
                <div class="feat-txt"><h4>{h}</h4><p>{p}</p></div></div>"""
        st.markdown(f"<div class='card'>{rows}</div>", unsafe_allow_html=True)

    with innov_col:
        st.markdown("<div class='eyebrow'>What's innovative</div>"
                    "<div class='section-title' style='margin-bottom:6px'>Why it stands out</div>",
                    unsafe_allow_html=True)
        innov_items = [
            ("💡", "Explanation as a first-class output",
             "The reasoning isn't an afterthought — every verdict carries a SHAP breakdown and a natural-language cause."),
            ("🗣️", "Human-readable narration",
             "SHAP values are auto-translated into a sentence any analyst can read without ML background."),
            ("🎯", "Honest evaluation",
             "Per-class F1 instead of a flattering accuracy number — we surface where the model genuinely struggles."),
            ("🔁", "Reproducible pipeline",
             "Five decoupled scripts (download → preprocess → train → evaluate → explain) make results easy to rerun and audit."),
        ]
        rows = ""
        for ico, h, p in innov_items:
            rows += f"""<div class="feat-row">
                <div class="feat-ico">{ico}</div>
                <div class="feat-txt"><h4>{h}</h4><p>{p}</p></div></div>"""
        st.markdown(f"<div class='card'>{rows}</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    # ── Tech stack pills ──────────────────────────────────────────────────────
    st.markdown(
        """
        <div class="card">
          <div class="eyebrow">Built with</div>
          <div style="margin-top:10px;">
            <span class="pill on">Python</span>
            <span class="pill on">scikit-learn</span>
            <span class="pill on">XGBoost</span>
            <span class="pill on">SHAP</span>
            <span class="pill on">Streamlit</span>
            <span class="pill">pandas</span>
            <span class="pill">NumPy</span>
            <span class="pill">Matplotlib</span>
            <span class="pill">NSL-KDD</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
#  TAB 4 — GUIDE
# ──────────────────────────────────────────────────────────────────────────────
with tab_guide:
    g_left, g_right = st.columns(2)

    with g_left:
        st.markdown("<div class='eyebrow'>Setup</div>"
                    "<div class='section-title' style='margin-bottom:6px'>Run the pipeline once</div>"
                    "<div class='section-desc'>These build the models the dashboard reads. "
                    "You only need to run them a single time.</div>",
                    unsafe_allow_html=True)
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        steps = [
            ("Install dependencies",
             "From the project folder run <code>pip install -r requirements.txt</code>."),
            ("Download the dataset",
             "<code>python src/download_data.py</code> — fetches NSL-KDD into <code>data/</code>."),
            ("Preprocess",
             "<code>python src/preprocess.py</code> — encodes, scales, saves <code>.pkl</code> arrays."),
            ("Train models",
             "<code>python src/train.py</code> — fits Random Forest + XGBoost."),
            ("Evaluate",
             "<code>python src/evaluate.py</code> — picks the winner, saves confusion matrices."),
            ("Generate SHAP",
             "<code>python src/explain.py</code> — builds the global + per-sample plots."),
            ("Launch the dashboard",
             "<code>streamlit run app.py</code> — opens this interface in your browser."),
        ]
        body = ""
        for i, (h, p) in enumerate(steps, 1):
            body += f"""<div class="gstep">
                <div class="gnum">{i}</div>
                <div class="gbody"><h4>{h}</h4><p>{p}</p></div></div>"""
        st.markdown(f"<div class='card'>{body}</div>", unsafe_allow_html=True)

    with g_right:
        st.markdown("<div class='eyebrow'>Using the dashboard</div>"
                    "<div class='section-title' style='margin-bottom:6px'>Your 30-second tour</div>"
                    "<div class='section-desc'>Everything you can do, in order.</div>",
                    unsafe_allow_html=True)
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        tour = [
            ("Pick a connection",
             "In <b>Live Detection</b>, choose an attack class (or a specific index) and hit "
             "<b>Random sample</b> to load a real test record."),
            ("Read the verdict",
             "The big colour-coded label is the prediction; the tag shows confidence, and the "
             "bars below break down probability across all five classes."),
            ("Understand the reasoning",
             "The SHAP chart ranks the features that drove the call — red pushes toward the "
             "class, blue pushes away — with a plain-English summary beside it."),
            ("Check overall quality",
             "<b>Model Performance</b> shows per-class precision/recall/F1, the confusion "
             "matrix, and the global top-15 feature importance."),
            ("Learn the internals",
             "<b>How It Works</b> walks through the problem, architecture, and the animated "
             "end-to-end pipeline."),
            ("Switch the theme",
             "Use the <b>Dark / Light</b> toggle in the sidebar anytime — the whole UI and "
             "charts adapt instantly."),
        ]
        body = ""
        for i, (h, p) in enumerate(tour, 1):
            body += f"""<div class="gstep">
                <div class="gnum">{i}</div>
                <div class="gbody"><h4>{h}</h4><p>{p}</p></div></div>"""
        st.markdown(f"<div class='card'>{body}</div>", unsafe_allow_html=True)

        st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="card">
              <div class="eyebrow">Reading the classes</div>
              <div style="margin-top:12px;font-size:13.5px;line-height:2.1;color:var(--muted);">
                <span class="pill" style="--accent:#10b981;color:#10b981;border-color:#10b98155;">● Normal</span> legitimate traffic<br>
                <span class="pill" style="color:#ef4444;border-color:#ef444455;">● DoS</span> denial-of-service flood<br>
                <span class="pill" style="color:#f59e0b;border-color:#f59e0b55;">● Probe</span> scanning / reconnaissance<br>
                <span class="pill" style="color:#f97316;border-color:#f9731655;">● R2L</span> remote-to-local access attempt<br>
                <span class="pill" style="color:#d946ef;border-color:#d946ef55;">● U2R</span> privilege escalation to root
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<hr class='hr' style='margin-top:40px'>", unsafe_allow_html=True)
st.markdown(
    "<div style='text-align:center;color:var(--faint);font-size:12.5px;padding-bottom:10px;'>"
    "GlassBox IDS · Explainable Machine Learning for Network Intrusion Detection · "
    "NSL-KDD benchmark</div>",
    unsafe_allow_html=True,
)
