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

from theme import get_css, get_palette, icon, logo, CLASS_COLORS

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
    tree_path_dependent mode works for both XGBoost and Random Forest.
    """
    return shap.TreeExplainer(_model, feature_perturbation="tree_path_dependent")


@st.cache_data(show_spinner=False)
def load_test_data():
    """Loads the scaled test feature matrix and its string labels."""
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
    """
    path = os.path.join(DATA_DIR, "KDDTest+.txt")
    raw = pd.read_csv(path, header=None, names=RAW_COLUMNS)
    return raw.drop(columns=["difficulty"])


@st.cache_resource(show_spinner=False)
def load_transformers():
    """
    Loads the fitted StandardScaler and the categorical LabelEncoders so the
    custom-input mode can turn a hand-edited raw connection into the exact
    scaled vector the model expects. Falls back to the models/ copies.
    """
    def _first_existing(name):
        for folder in (MODELS_DIR, DATA_DIR):
            path = os.path.join(folder, name)
            if os.path.exists(path):
                return joblib.load(path)
        raise FileNotFoundError(name)

    scaler         = _first_existing("scaler.pkl")
    label_encoders = _first_existing("label_encoders.pkl")
    return scaler, label_encoders


def encode_and_scale(raw_values, label_encoders, scaler):
    """
    Converts a full dict of 41 raw feature values into one scaled row.
    Categorical columns are label-encoded with the fitted encoders (unseen
    categories fall back to the first known class); everything is then scaled
    with the fitted StandardScaler — identical to the training pipeline.
    """
    frame = pd.DataFrame([raw_values])[FEATURE_NAMES].copy()
    for col in ("protocol_type", "service", "flag"):
        encoder = label_encoders[col]
        known = set(encoder.classes_)
        frame[col] = frame[col].apply(lambda v: v if v in known else encoder.classes_[0])
        frame[col] = encoder.transform(frame[col])
    scaled = scaler.transform(frame.values.astype(float))
    return scaled[0]


# ══════════════════════════════════════════════════════════════════════════════
#  Prediction + explanation helpers
# ══════════════════════════════════════════════════════════════════════════════
def predict_row(model, class_encoder, x_row):
    """Predicts one scaled row. Returns (class_name, {class: probability})."""
    proba   = model.predict_proba(x_row.reshape(1, -1))[0]
    classes = list(class_encoder.classes_)
    pred    = classes[int(np.argmax(proba))]
    conf    = {cls: float(p) for cls, p in zip(classes, proba)}
    return pred, conf


def shap_for_row(explainer, x_row, class_idx):
    """Computes SHAP contributions for one row toward one output class."""
    sv = explainer(x_row.reshape(1, -1))
    values = sv.values
    if values.ndim == 3:
        return values[0, :, class_idx]
    return values[0]


def describe_value(feature, scaled_value, raw_value):
    """Turns a feature value into a plain-English 'high / low / typical' phrase."""
    if feature in ("protocol_type", "service", "flag"):
        return f"was '{raw_value}'"
    if scaled_value >= 0.6:
        return "was unusually high"
    if scaled_value <= -0.6:
        return "was unusually low"
    return "was around normal levels"


def build_explanation(pred_class, shap_values, x_row_scaled, raw_row):
    """Produces the plain-English sentence describing WHY the model decided."""
    order = np.argsort(shap_values)[::-1]
    top   = [i for i in order if shap_values[i] > 0][:2]
    if not top:
        top = np.argsort(np.abs(shap_values))[::-1][:2]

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
#  Themed SHAP chart
# ══════════════════════════════════════════════════════════════════════════════
def shap_waterfall_fig(shap_values, x_row_scaled, raw_row, pred_class, theme, top_n=12):
    """
    Builds a themed horizontal SHAP contribution chart: bars in the class
    colour push toward the prediction, muted bars pull away. Top_n features only.
    """
    pal = get_palette(theme)

    order = np.argsort(np.abs(shap_values))[::-1][:top_n][::-1]
    contribs = shap_values[order]

    labels = []
    for i in order:
        fname = FEATURE_NAMES[i]
        val   = raw_row[fname]
        val_str = val if isinstance(val, str) else f"{val:g}"
        labels.append(f"{fname} = {val_str}")

    up_color   = CLASS_COLORS.get(pred_class, pal["accent"])
    down_color = pal["faint"]
    colors = [up_color if c > 0 else down_color for c in contribs]

    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=130)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    y_pos = np.arange(len(contribs))
    ax.barh(y_pos, contribs, color=colors, height=0.62, zorder=3)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9, color=pal["muted"])
    ax.axvline(0, color=pal["border"], linewidth=1)
    ax.set_xlabel("SHAP contribution", fontsize=9, color=pal["faint"])

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(pal["grid"])
    ax.tick_params(colors=pal["faint"], length=0)
    ax.grid(axis="x", color=pal["grid"], linewidth=0.6, alpha=0.5, zorder=0)
    fig.tight_layout()
    return fig


def confusion_matrix_fig(cm, class_labels, theme):
    """
    Renders a confusion matrix as a themed heatmap that follows the active
    dark/light palette (transparent background, palette-coloured text). Cells
    are annotated with counts; the diagonal (correct calls) uses the accent.
    """
    pal = get_palette(theme)

    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=130)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    # Row-normalise for the colour intensity so rare classes stay visible,
    # but annotate with the raw counts.
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    # Build a simple accent-tinted colormap from transparent → accent
    from matplotlib.colors import LinearSegmentedColormap
    accent = pal["accent"]
    cmap = LinearSegmentedColormap.from_list("acc", [(0, "#00000000"), (1, accent)])

    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    n = len(class_labels)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(class_labels, color=pal["muted"], fontsize=10)
    ax.set_yticklabels(class_labels, color=pal["muted"], fontsize=10)
    ax.set_xlabel("Predicted", color=pal["faint"], fontsize=10)
    ax.set_ylabel("Actual", color=pal["faint"], fontsize=10)

    # Annotate every cell with its count; pick readable text colour per cell
    for i in range(n):
        for j in range(n):
            val = int(cm[i, j])
            strong = norm[i, j] > 0.55
            color = "#ffffff" if strong else pal["muted"]
            weight = "bold" if i == j else "normal"
            ax.text(j, i, f"{val:,}", ha="center", va="center",
                    color=color, fontsize=9, fontweight=weight)

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n, 1), minor=True)
    ax.grid(which="minor", color=pal["grid"], linewidth=1)
    fig.tight_layout()
    return fig


def shap_summary_fig(mean_abs_shap, theme, top_n=15):
    """
    Renders a themed global feature-importance bar chart (mean |SHAP| across
    the sampled test set), top_n features. Replaces the static white-background
    beeswarm PNG so it matches whichever theme is active.
    """
    pal = get_palette(theme)

    order = np.argsort(mean_abs_shap)[::-1][:top_n][::-1]
    values = mean_abs_shap[order]
    labels = [FEATURE_NAMES[i] for i in order]

    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=130)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    y_pos = np.arange(len(values))
    ax.barh(y_pos, values, color=pal["accent"], height=0.66, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9, color=pal["muted"])
    ax.set_xlabel("mean |SHAP value|", fontsize=9, color=pal["faint"])

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(pal["grid"])
    ax.tick_params(colors=pal["faint"], length=0)
    ax.grid(axis="x", color=pal["grid"], linewidth=0.6, alpha=0.5, zorder=0)
    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  HTML render helpers
# ══════════════════════════════════════════════════════════════════════════════
def confidence_bars_html(conf):
    """Builds the animated per-class confidence bars as an HTML string."""
    rows = ""
    for cls, prob in sorted(conf.items(), key=lambda kv: kv[1], reverse=True):
        color = CLASS_COLORS.get(cls, "#71717a")
        pct   = prob * 100
        rows += f"""
        <div class="conf-row">
            <div class="conf-name">{cls}</div>
            <div class="conf-track">
                <div class="conf-fill" style="width:{pct:.1f}%; --cc:{color};"></div>
            </div>
            <div class="conf-pct">{pct:.1f}%</div>
        </div>"""
    return rows


def feature_table_html(raw_row):
    """Builds a compact HTML table of a connection's raw feature values."""
    rows = ""
    for fname in FEATURE_NAMES:
        val = raw_row[fname]
        val_str = val if isinstance(val, str) else f"{val:g}"
        rows += f"<tr><td>{fname}</td><td>{val_str}</td></tr>"
    return f'<table class="ftable">{rows}</table>'


def section_head(eyebrow, title, desc=None):
    """Returns standard eyebrow + title (+ optional description) markup."""
    html = (f'<div class="eyebrow"><span class="dot"></span>{eyebrow}</div>'
            f'<div class="h-title">{title}</div>')
    if desc:
        html += f'<div class="h-desc">{desc}</div>'
    return html


# ══════════════════════════════════════════════════════════════════════════════
#  Page setup + theme
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="GlassBox IDS",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Persisted UI state: colour theme + whether we're past the launch screen
if "theme" not in st.session_state:
    st.session_state.theme = "dark"
if "entered" not in st.session_state:
    st.session_state.entered = False

st.markdown(get_css(st.session_state.theme), unsafe_allow_html=True)


def theme_toggle(label_visibility="visible"):
    """
    Renders a single on/off switch that flips between dark and light.
    One click does it — no separate buttons. The on_change callback updates
    the theme and Streamlit reruns, re-injecting the matching stylesheet.
    """
    # Seed the widget's state from the current theme exactly once
    if "theme_switch" not in st.session_state:
        st.session_state.theme_switch = (st.session_state.theme == "light")

    def _flip():
        st.session_state.theme = "light" if st.session_state.theme_switch else "dark"

    st.toggle("Light mode", key="theme_switch", on_change=_flip,
              label_visibility=label_visibility)


def render_landing():
    """
    Full-screen launch page: shows what GlassBox IDS is, then an Enter button
    that drops the user into the dashboard. The sidebar is hidden here so the
    intro reads as a standalone splash.
    """
    # Hide the sidebar + widen the canvas for the splash only
    st.markdown(
        """<style>
           section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display:none; }
           .block-container { max-width: 860px; }
        </style>""",
        unsafe_allow_html=True,
    )

    # Small theme switch, top-right, so users can preview before entering
    _, tog = st.columns([6, 1.3])
    with tog:
        theme_toggle(label_visibility="collapsed")

    st.markdown(
        f"""
        <div class="land">
          <div class="land-mark">{logo(42, 2)}</div>
          <div class="land-name">GlassBox IDS</div>
          <div class="land-title">See <span class="serif accent">why</span> the model<br>flags an intrusion.</div>
          <div class="land-sub">
            An explainable machine-learning intrusion detection system. It sorts network
            connections into five traffic classes — Normal, DoS, Probe, R2L, U2R — and uses
            SHAP to reveal exactly which features drove every decision. Accuracy, with the
            reasoning shown.
          </div>
          <div class="land-chips">
            <span class="pill"><span class="d" style="background:var(--accent)"></span>5-class detection</span>
            <span class="pill">SHAP explanations</span>
            <span class="pill">Random Forest · XGBoost</span>
            <span class="pill">NSL-KDD benchmark</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Centered Enter button
    _, mid, _ = st.columns([1, 1.1, 1])
    with mid:
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        if st.button("Enter dashboard  →", type="primary", use_container_width=True):
            st.session_state.entered = True
            st.rerun()

    st.markdown(
        "<div class='foot' style='margin-top:26px'>Machine Learning coursework · "
        "Explainable AI · NSL-KDD</div>",
        unsafe_allow_html=True,
    )


# Show the launch screen until the user chooses to enter
if not st.session_state.entered:
    render_landing()
    st.stop()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        f"""
        <div class="side-logo">
          <div class="mark">{logo(22, 2)}</div>
          <div>
            <div class="side-name">GlassBox IDS</div>
            <div class="side-tag">Explainable IDS</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    # Single-click light/dark switch
    theme_toggle()

    st.markdown("<div class='hr' style='margin:16px 0'></div>", unsafe_allow_html=True)

    # Load everything up front so the sidebar can show live status
    load_error = None
    try:
        model, class_encoder, meta = load_artifacts()
        X_test, y_test = load_test_data()
        raw_test = load_raw_test()
        explainer = build_explainer(model)
        scaler, label_encoders = load_transformers()
    except Exception as err:
        load_error = str(err)

    if load_error is None:
        st.markdown(
            f"""
            <div class="online"><span class="d"></span>System online</div>
            <div class="side-stat"><span>Active model</span><b>{meta['name']}</b></div>
            <div class="side-stat"><span>Macro F1</span><b>{meta['macro_f1']:.3f}</b></div>
            <div class="side-stat"><span>Test records</span><b>{len(X_test):,}</b></div>
            <div class="side-stat"><span>Classes</span><b>5</b></div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.error("Model files not found. See the Guide tab.")

    st.markdown("<div class='hr' style='margin:18px 0'></div>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:11px;color:var(--faint);line-height:1.8;'>"
        "Random Forest · XGBoost · SHAP<br>NSL-KDD benchmark dataset</div>",
        unsafe_allow_html=True,
    )

if load_error is not None:
    st.error(
        "Could not load model artifacts. Run the pipeline once first:\n\n"
        "```\npython src/preprocess.py\npython src/train.py\n"
        "python src/evaluate.py\npython src/explain.py\n```"
    )
    st.stop()


# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
      <div class="hero-ey"><span class="live"></span> Explainable AI · Network Security</div>
      <div class="hero-title">See <span class="serif accent">why</span> the model<br>flags an intrusion.</div>
      <div class="hero-sub">
        GlassBox IDS classifies network connections as Normal, DoS, Probe, R2L or U2R —
        then opens the black box with SHAP, so every decision arrives with a reason,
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
    "Live Detection", "Model Performance", "How It Works", "Guide",
])


# ──────────────────────────────────────────────────────────────────────────────
#  TAB 1 — LIVE DETECTION
# ──────────────────────────────────────────────────────────────────────────────
with tab_detect:
    valid_mask = y_test != "Unknown"

    # Source of the connection to analyse: a real test record, or a hand-built one
    mode = st.radio(
        "Input source", options=["Test sample", "Custom connection"],
        horizontal=True, label_visibility="collapsed",
    )

    # ── Mode A: pick a real record from the test set ──────────────────────────
    if mode == "Test sample":
        pick_col, btn_col = st.columns([3, 1])
        with pick_col:
            class_choice = st.selectbox(
                "Choose a connection to inspect",
                options=["Normal", "DoS", "Probe", "R2L", "U2R", "By index"],
                index=1,
                help="Pick a class and we'll load a real test connection of that type.",
            )
        with btn_col:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            shuffle = st.button("Random sample", use_container_width=True)

        if class_choice == "By index":
            row_index = st.slider("Test record index", 0, len(X_test) - 1, 0)
        else:
            candidates = np.where((y_test == class_choice) & valid_mask)[0]
            if len(candidates) == 0:
                st.warning(f"No '{class_choice}' samples in the test set.")
                st.stop()
            if shuffle or f"idx_{class_choice}" not in st.session_state:
                st.session_state[f"idx_{class_choice}"] = int(np.random.choice(candidates))
            row_index = st.session_state[f"idx_{class_choice}"]

        x_row    = X_test[row_index]
        raw_row  = raw_test.iloc[row_index]
        true_lbl = y_test[row_index]

    # ── Mode B: build a connection by hand ────────────────────────────────────
    else:
        st.markdown(
            "<div style='font-size:13px;color:var(--muted);margin:2px 0 14px;'>"
            "Start from a template and edit the key fields — the rest are held at "
            "typical values. We encode &amp; scale it exactly like the training data, "
            "then classify it live.</div>",
            unsafe_allow_html=True,
        )

        # Template: the first Normal record, so untouched fields stay realistic
        base_idx = int(np.where((y_test == "Normal") & valid_mask)[0][0])
        base = raw_test.iloc[base_idx].to_dict()

        # Curated, interpretable subset the user can edit
        c1, c2, c3 = st.columns(3)
        edited = dict(base)  # start from template, override below
        with c1:
            edited["protocol_type"] = st.selectbox(
                "protocol_type", list(label_encoders["protocol_type"].classes_),
                index=list(label_encoders["protocol_type"].classes_).index(base["protocol_type"])
                if base["protocol_type"] in label_encoders["protocol_type"].classes_ else 0)
            edited["src_bytes"] = st.number_input("src_bytes", min_value=0, value=int(base["src_bytes"]), step=10)
            edited["count"] = st.number_input("count", min_value=0, max_value=511, value=int(base["count"]))
            edited["logged_in"] = st.selectbox("logged_in", [0, 1], index=int(base["logged_in"]))
        with c2:
            svc_opts = list(label_encoders["service"].classes_)
            edited["service"] = st.selectbox(
                "service", svc_opts,
                index=svc_opts.index(base["service"]) if base["service"] in svc_opts else 0)
            edited["dst_bytes"] = st.number_input("dst_bytes", min_value=0, value=int(base["dst_bytes"]), step=10)
            edited["srv_count"] = st.number_input("srv_count", min_value=0, max_value=511, value=int(base["srv_count"]))
            edited["duration"] = st.number_input("duration", min_value=0, value=int(base["duration"]))
        with c3:
            flag_opts = list(label_encoders["flag"].classes_)
            edited["flag"] = st.selectbox(
                "flag", flag_opts,
                index=flag_opts.index(base["flag"]) if base["flag"] in flag_opts else 0)
            edited["same_srv_rate"] = st.slider("same_srv_rate", 0.0, 1.0, float(base["same_srv_rate"]))
            edited["dst_host_srv_count"] = st.number_input(
                "dst_host_srv_count", min_value=0, max_value=255, value=int(base["dst_host_srv_count"]))
            edited["dst_host_same_srv_rate"] = st.slider(
                "dst_host_same_srv_rate", 0.0, 1.0, float(base["dst_host_same_srv_rate"]))

        # Encode + scale the constructed connection, exactly like training
        x_row    = encode_and_scale(edited, label_encoders, scaler)
        raw_row  = pd.Series(edited)
        true_lbl = None  # no ground truth for a hand-built connection

    # ── Run the model (shared by both modes) ──────────────────────────────────
    pred_class, conf = predict_row(model, class_encoder, x_row)
    top_conf = conf[pred_class]

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.1, 1], gap="large")

    with left:
        vc = CLASS_COLORS.get(pred_class, "#71717a")
        if true_lbl is None:
            truth = (f"{icon('sliders', 15, 2)}"
                     f"<span>Hand-built connection · no ground truth</span>")
        elif pred_class == true_lbl:
            truth = (f"{icon('shield_check', 15, 2)}"
                     f"<span style='color:var(--c-normal)'>Matches ground truth</span>")
        else:
            truth = (f"{icon('target', 15, 2)}"
                     f"<span>Ground truth: <b style='color:var(--text)'>{true_lbl}</b></span>")

        st.markdown(
            f"""
            <div class="verdict" style="--vc:{vc};">
              <div class="verdict-bar"></div>
              <div class="verdict-body">
                <div class="verdict-top">
                  <span class="verdict-label">Prediction</span>
                  <span class="verdict-chip"><span class="d"></span>{top_conf*100:.1f}% confidence</span>
                </div>
                <div class="verdict-class">{pred_class}</div>
                <div class="verdict-conf">classified by <b>{meta['name']}</b></div>
                <div class="verdict-truth">{truth}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
        st.markdown("<div class='eyebrow'><span class='dot'></span>Class probabilities</div>",
                    unsafe_allow_html=True)
        st.markdown(confidence_bars_html(conf), unsafe_allow_html=True)

    with right:
        st.markdown("<div class='eyebrow'><span class='dot'></span>Raw connection features</div>",
                    unsafe_allow_html=True)
        st.markdown(
            f"<div class='scrollbox'>{feature_table_html(raw_row)}</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div class='hr'></div>", unsafe_allow_html=True)

    # ── SHAP explanation ──────────────────────────────────────────────────────
    st.markdown(
        section_head("Explainability", "Which features drove this decision?"),
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    class_idx = list(class_encoder.classes_).index(pred_class)
    shap_vals = shap_for_row(explainer, x_row, class_idx)

    chart_col, text_col = st.columns([1.4, 1], gap="large")
    with chart_col:
        fig = shap_waterfall_fig(shap_vals, x_row, raw_row, pred_class, st.session_state.theme)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with text_col:
        explanation = build_explanation(pred_class, shap_vals, x_row, raw_row)
        st.markdown(
            f"<div class='explain'><div class='q'>{icon('message',13,2)} In plain English</div>"
            f"{explanation}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div style='margin-top:14px;font-size:12.5px;color:var(--muted);line-height:1.6;'>"
            f"Coloured bars push the model <b style='color:var(--text)'>toward</b> this class; "
            f"muted bars push <b style='color:var(--text)'>away</b>. Bar length is the strength "
            f"of each feature's influence.</div>",
            unsafe_allow_html=True,
        )


# ──────────────────────────────────────────────────────────────────────────────
#  TAB 2 — MODEL PERFORMANCE
# ──────────────────────────────────────────────────────────────────────────────
with tab_perf:
    total    = int(valid_mask.sum())
    n_normal = int((y_test == "Normal").sum())
    n_attack = total - n_normal
    attack_pct = 100 * n_attack / total

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "database", "Connections evaluated", f"{total:,}", "held-out test set", False),
        (c2, "activity", "Attack traffic", f"{attack_pct:.0f}%", f"{n_attack:,} malicious", False),
        (c3, "cpu", "Active model", meta["name"], "selected by macro F1", True),
        (c4, "target", "Macro F1 score", f"{meta['macro_f1']:.3f}", "unweighted, 5 classes", True),
    ]
    for col, ic, label, value, foot, accent in cards:
        with col:
            cls = "stat-value accent" if accent else "stat-value"
            st.markdown(
                f"""<div class="stat">
                      <div class="stat-label">{icon(ic,14,2)}{label}</div>
                      <div class="{cls}">{value}</div>
                      <div class="stat-foot">{foot}</div>
                    </div>""",
                unsafe_allow_html=True,
            )

    st.markdown("<div class='hr'></div>", unsafe_allow_html=True)

    from sklearn.metrics import classification_report

    st.markdown(
        section_head(
            "Per-class breakdown", "Precision · Recall · F1",
            "Accuracy alone hides failure on rare classes — so each class is reported "
            "separately. R2L and U2R are hard by design: together they are under 1% of "
            "the training data.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    from sklearn.metrics import confusion_matrix as sk_confusion_matrix

    PERF_CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]

    @st.cache_data(show_spinner=False)
    def full_report():
        """
        Runs the model on the full test set once and returns both the per-class
        metrics DataFrame and the confusion matrix (cached so it computes once).
        """
        preds_int = model.predict(X_test)
        preds = class_encoder.inverse_transform(preds_int.astype(int))
        mask  = y_test != "Unknown"
        y_true, y_pred = y_test[mask], preds[mask]

        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        rows = []
        for cls in PERF_CLASSES:
            if cls in report:
                r = report[cls]
                rows.append({
                    "Class": cls,
                    "Precision": round(r["precision"], 3),
                    "Recall": round(r["recall"], 3),
                    "F1": round(r["f1-score"], 3),
                    "Support": int(r["support"]),
                })
        cm = sk_confusion_matrix(y_true, y_pred, labels=PERF_CLASSES)
        return pd.DataFrame(rows), cm

    @st.cache_data(show_spinner=False)
    def global_shap_importance():
        """Mean |SHAP| per feature over a 400-row test subset (cached once)."""
        rng = np.random.default_rng(0)
        idx = rng.choice(len(X_test), size=min(400, len(X_test)), replace=False)
        sv = explainer(X_test[idx]).values          # (n, 41, n_classes) or (n, 41)
        if sv.ndim == 3:
            return np.abs(sv).mean(axis=(0, 2))       # average over samples + classes
        return np.abs(sv).mean(axis=0)

    report_df, conf_mat = full_report()

    st.dataframe(
        report_df, use_container_width=True, hide_index=True,
        column_config={
            "Precision": st.column_config.ProgressColumn("Precision", min_value=0, max_value=1, format="%.3f"),
            "Recall": st.column_config.ProgressColumn("Recall", min_value=0, max_value=1, format="%.3f"),
            "F1": st.column_config.ProgressColumn("F1", min_value=0, max_value=1, format="%.3f"),
        },
    )

    st.markdown("<div class='hr'></div>", unsafe_allow_html=True)

    cm_col, shap_col = st.columns(2, gap="large")
    with cm_col:
        st.markdown(section_head("Confusion matrix", "Where predictions land"),
                    unsafe_allow_html=True)
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        # Rendered live so it follows the active dark/light theme
        cm_fig = confusion_matrix_fig(conf_mat, PERF_CLASSES, st.session_state.theme)
        st.pyplot(cm_fig, use_container_width=True)
        plt.close(cm_fig)
    with shap_col:
        st.markdown(section_head("Global explainability", "Top 15 features overall"),
                    unsafe_allow_html=True)
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        mean_abs = global_shap_importance()
        shap_fig = shap_summary_fig(mean_abs, st.session_state.theme, top_n=15)
        st.pyplot(shap_fig, use_container_width=True)
        plt.close(shap_fig)


# ──────────────────────────────────────────────────────────────────────────────
#  TAB 3 — HOW IT WORKS
# ──────────────────────────────────────────────────────────────────────────────
with tab_how:
    st.markdown(
        f"""
        <div class="card">
          {section_head("The problem", "Intrusion detectors are accurate but silent",
            "Traditional ML-based intrusion detection outputs a verdict — 'attack' or "
            "'normal' — with no justification. An analyst facing thousands of alerts can't "
            "act on a black box: they need to know <i>why</i> a connection was flagged before "
            "they trust it, escalate it, or dismiss it. Opacity is a real barrier to adoption "
            "in security operations.")}
        </div>
        <div class="card">
          {section_head("The solution", "A glass box, not a black box",
            "GlassBox IDS pairs a strong tree-ensemble classifier with SHAP (SHapley Additive "
            "exPlanations). Every prediction ships with a per-feature breakdown of what drove "
            "it, plus a plain-English sentence an analyst can read at a glance — same accuracy, "
            "full transparency.")}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div class='hr'></div>", unsafe_allow_html=True)
    st.markdown(section_head("End-to-end flow", "The live pipeline"), unsafe_allow_html=True)
    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    nodes = [
        ("01", "inbox",   "Ingest",     "Load NSL-KDD records (41 features)"),
        ("02", "sliders", "Preprocess", "Encode categoricals, scale numerics"),
        ("03", "cpu",     "Classify",   "XGBoost / RF predict 5 classes"),
        ("04", "search",  "Explain",    "SHAP computes feature attributions"),
        ("05", "shield_check", "Verdict","Label + confidence + reasoning"),
    ]
    pipe = '<div class="pipe">'
    for i, (step, ic, title, desc) in enumerate(nodes):
        pipe += f"""
          <div class="pnode" style="animation-delay:{i*0.08}s">
            <div class="ps">{step}</div>
            <div class="pi">{icon(ic, 18, 2)}</div>
            <div class="pt">{title}</div>
            <div class="pd">{desc}</div>
          </div>"""
        if i < len(nodes) - 1:
            pipe += '<div class="pconn"><div class="track"></div></div>'
    pipe += '</div>'
    st.markdown(pipe, unsafe_allow_html=True)

    st.markdown("<div class='hr'></div>", unsafe_allow_html=True)

    arch_col, innov_col = st.columns(2, gap="large")
    with arch_col:
        st.markdown(section_head("Architecture", "Stack & components"), unsafe_allow_html=True)
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        arch = [
            ("layers", "Two-model bake-off",
             "Random Forest and XGBoost are both trained; the higher macro-F1 model is auto-selected as deployed."),
            ("scale", "Imbalance handling",
             "Balanced class weights lift rare attack classes (R2L, U2R) that make up under 1% of the data."),
            ("search", "SHAP TreeExplainer",
             "Exact Shapley values for tree ensembles — global importance and per-prediction attributions."),
            ("monitor", "Streamlit front-end",
             "Loads pre-trained artifacts from disk; never retrains on load, so the UI is instant."),
        ]
        rows = "".join(
            f'<div class="frow"><div class="fic">{icon(ic,18,2)}</div>'
            f'<div class="ftx"><h4>{h}</h4><p>{p}</p></div></div>' for ic, h, p in arch)
        st.markdown(f"<div class='card'>{rows}</div>", unsafe_allow_html=True)

    with innov_col:
        st.markdown(section_head("What's innovative", "Why it stands out"), unsafe_allow_html=True)
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        innov = [
            ("bulb", "Explanation as a first-class output",
             "Reasoning isn't an afterthought — every verdict carries a SHAP breakdown and a natural-language cause."),
            ("message", "Human-readable narration",
             "SHAP values are auto-translated into a sentence any analyst can read without an ML background."),
            ("target", "Honest evaluation",
             "Per-class F1 instead of a flattering accuracy number — we surface where the model genuinely struggles."),
            ("refresh", "Reproducible pipeline",
             "Five decoupled scripts (download → preprocess → train → evaluate → explain) make results easy to audit."),
        ]
        rows = "".join(
            f'<div class="frow"><div class="fic">{icon(ic,18,2)}</div>'
            f'<div class="ftx"><h4>{h}</h4><p>{p}</p></div></div>' for ic, h, p in innov)
        st.markdown(f"<div class='card'>{rows}</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    pills = ["Python", "scikit-learn", "XGBoost", "SHAP", "Streamlit",
             "pandas", "NumPy", "Matplotlib", "NSL-KDD"]
    pill_html = "".join(f'<span class="pill">{p}</span>' for p in pills)
    st.markdown(
        f"<div class='card'>{section_head('Built with', 'Technology stack')}"
        f"<div style='margin-top:12px'>{pill_html}</div></div>",
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
#  TAB 4 — GUIDE
# ──────────────────────────────────────────────────────────────────────────────
with tab_guide:
    g_left, g_right = st.columns(2, gap="large")

    with g_left:
        st.markdown(section_head("Setup", "Run the pipeline once",
                    "These build the models the dashboard reads. You only need to run them once."),
                    unsafe_allow_html=True)
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        steps = [
            ("Install dependencies", "Run <code>pip install -r requirements.txt</code>."),
            ("Download the dataset", "<code>python src/download_data.py</code> — fetches NSL-KDD into <code>data/</code>."),
            ("Preprocess", "<code>python src/preprocess.py</code> — encodes, scales, saves arrays."),
            ("Train models", "<code>python src/train.py</code> — fits Random Forest + XGBoost."),
            ("Evaluate", "<code>python src/evaluate.py</code> — picks the winner, saves matrices."),
            ("Generate SHAP", "<code>python src/explain.py</code> — builds the explanation plots."),
            ("Launch", "<code>streamlit run app.py</code> — opens this dashboard."),
        ]
        body = "".join(
            f'<div class="gstep"><div class="gnum">{i}</div>'
            f'<div class="gbody"><h4>{h}</h4><p>{p}</p></div></div>'
            for i, (h, p) in enumerate(steps, 1))
        st.markdown(f"<div class='card'>{body}</div>", unsafe_allow_html=True)

    with g_right:
        st.markdown(section_head("Using the dashboard", "Your 30-second tour",
                    "Everything you can do, in order."),
                    unsafe_allow_html=True)
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        tour = [
            ("Pick a connection", "In <b>Live Detection</b>, choose a class (or an index) and hit <b>Random sample</b> to load a real record."),
            ("Read the verdict", "The large label is the prediction; the chip shows confidence, and the bars break down probability across all five classes."),
            ("Understand the reasoning", "The SHAP chart ranks the features that drove the call, with a plain-English summary beside it."),
            ("Check overall quality", "<b>Model Performance</b> shows per-class metrics, the confusion matrix, and global feature importance."),
            ("Learn the internals", "<b>How It Works</b> covers the problem, architecture, and the animated pipeline."),
            ("Switch the theme", "Use the <b>Dark / Light</b> toggle in the sidebar — the whole UI adapts instantly."),
        ]
        body = "".join(
            f'<div class="gstep"><div class="gnum">{i}</div>'
            f'<div class="gbody"><h4>{h}</h4><p>{p}</p></div></div>'
            for i, (h, p) in enumerate(tour, 1))
        st.markdown(f"<div class='card'>{body}</div>", unsafe_allow_html=True)

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        legend = [
            ("Normal", "#22c55e", "legitimate traffic"),
            ("DoS", "#f43f5e", "denial-of-service flood"),
            ("Probe", "#f59e0b", "scanning / reconnaissance"),
            ("R2L", "#fb923c", "remote-to-local access attempt"),
            ("U2R", "#e879f9", "privilege escalation to root"),
        ]
        rows = "".join(
            f'<div class="legend-row"><span class="d" style="background:{c}"></span>'
            f'<b>{name}</b> {desc}</div>' for name, c, desc in legend)
        st.markdown(
            f"<div class='card'>{section_head('Reading the classes', 'What each label means')}"
            f"<div style='margin-top:8px'>{rows}</div></div>",
            unsafe_allow_html=True,
        )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<div class='hr' style='margin-top:44px'></div>", unsafe_allow_html=True)
st.markdown(
    "<div class='foot'>GlassBox IDS · Explainable Machine Learning for Network "
    "Intrusion Detection · NSL-KDD benchmark</div>",
    unsafe_allow_html=True,
)
