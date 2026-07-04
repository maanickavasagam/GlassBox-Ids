"""
Central styling module for the GlassBox IDS dashboard.

Keeps every bit of CSS, the colour palettes for both themes, and the
per-class colour mapping in one place so app.py stays focused on logic.
The get_css() function returns a full <style> block tailored to whichever
theme (dark / light) is currently active.
"""

# ── Per-class colours (consistent across the whole app) ───────────────────────
# Each traffic class gets one signature colour used for badges, bars and charts.
CLASS_COLORS = {
    "Normal": "#10b981",  # emerald — safe
    "DoS":    "#ef4444",  # red     — flooding attack
    "Probe":  "#f59e0b",  # amber   — reconnaissance
    "R2L":    "#f97316",  # orange  — remote-to-local
    "U2R":    "#d946ef",  # magenta — privilege escalation (rarest, most severe)
    "Unknown":"#64748b",  # slate   — unmapped
}

# ── Theme palettes ────────────────────────────────────────────────────────────
# Two complete palettes. Every colour the CSS needs is defined here so a theme
# switch is just a matter of swapping which dictionary we read from.
DARK = {
    "bg":        "#0a0e14",
    "bg2":       "#0d1219",
    "surface":   "#121822",
    "elevated":  "#1a2230",
    "border":    "#232d3d",
    "text":      "#e6edf3",
    "muted":     "#8b98a9",
    "faint":     "#5b6673",
    "accent":    "#2dd4bf",
    "accent2":   "#818cf8",
    "glass":     "rgba(18, 24, 34, 0.55)",
    "glassbrd":  "rgba(255, 255, 255, 0.07)",
    "shadow":    "rgba(0, 0, 0, 0.45)",
    "grid":      "#1c2634",
}
LIGHT = {
    "bg":        "#eef2f7",
    "bg2":       "#e6ecf3",
    "surface":   "#ffffff",
    "elevated":  "#ffffff",
    "border":    "#d9e0ea",
    "text":      "#0f1722",
    "muted":     "#556072",
    "faint":     "#8894a6",
    "accent":    "#0d9488",
    "accent2":   "#6366f1",
    "glass":     "rgba(255, 255, 255, 0.65)",
    "glassbrd":  "rgba(15, 23, 42, 0.08)",
    "shadow":    "rgba(15, 23, 42, 0.12)",
    "grid":      "#e2e8f0",
}


def get_palette(theme_name):
    """Returns the colour dictionary for the requested theme ('dark'/'light')."""
    return DARK if theme_name == "dark" else LIGHT


def get_css(theme_name):
    """
    Builds the complete <style> block for the given theme.

    We compute a palette, drop its values into CSS custom properties on :root,
    then append a large static stylesheet that references those variables.
    This is what gives the app its glassmorphism, gradients and animations.
    """
    p = get_palette(theme_name)

    # ── CSS variables derived from the active palette ─────────────────────────
    variables = f"""
    :root {{
        --bg: {p['bg']};
        --bg2: {p['bg2']};
        --surface: {p['surface']};
        --elevated: {p['elevated']};
        --border: {p['border']};
        --text: {p['text']};
        --muted: {p['muted']};
        --faint: {p['faint']};
        --accent: {p['accent']};
        --accent2: {p['accent2']};
        --glass: {p['glass']};
        --glassbrd: {p['glassbrd']};
        --shadow: {p['shadow']};
        --grid: {p['grid']};
        --c-normal: {CLASS_COLORS['Normal']};
        --c-dos: {CLASS_COLORS['DoS']};
        --c-probe: {CLASS_COLORS['Probe']};
        --c-r2l: {CLASS_COLORS['R2L']};
        --c-u2r: {CLASS_COLORS['U2R']};
    }}
    """

    # ── Static stylesheet (references the variables above) ────────────────────
    # Kept as a plain string (no f-string) so CSS braces don't need escaping.
    static = """
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    /* ── Global reset / base ─────────────────────────────────────────────── */
    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, sans-serif;
        color: var(--text);
    }
    .stApp {
        background:
            radial-gradient(1100px 600px at 12% -8%, color-mix(in srgb, var(--accent) 11%, transparent), transparent 60%),
            radial-gradient(1000px 620px at 92% 0%, color-mix(in srgb, var(--accent2) 12%, transparent), transparent 62%),
            linear-gradient(180deg, var(--bg) 0%, var(--bg2) 100%);
        background-attachment: fixed;
    }

    /* Hide Streamlit default chrome for a clean, app-like surface */
    #MainMenu, header[data-testid="stHeader"], footer { visibility: hidden; }
    .stDeployButton { display: none; }
    .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }

    /* Fade + rise entrance used across content blocks */
    @keyframes riseIn {
        from { opacity: 0; transform: translateY(14px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
    @keyframes pulse {
        0%   { box-shadow: 0 0 0 0 color-mix(in srgb, var(--accent) 55%, transparent); }
        70%  { box-shadow: 0 0 0 12px transparent; }
        100% { box-shadow: 0 0 0 0 transparent; }
    }
    @keyframes gradientShift {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes flowDot {
        0%   { offset-distance: 0%;   opacity: 0; }
        10%  { opacity: 1; }
        90%  { opacity: 1; }
        100% { offset-distance: 100%; opacity: 0; }
    }
    @keyframes spinSlow { to { transform: rotate(360deg); } }

    /* ── Hero header ─────────────────────────────────────────────────────── */
    .hero {
        animation: riseIn 0.7s cubic-bezier(.2,.7,.2,1) both;
        margin-bottom: 1.6rem;
    }
    .hero-badge {
        display: inline-flex; align-items: center; gap: 8px;
        padding: 5px 13px; border-radius: 999px;
        background: var(--glass); border: 1px solid var(--glassbrd);
        backdrop-filter: blur(10px);
        font-size: 12px; font-weight: 600; letter-spacing: .04em;
        color: var(--muted); text-transform: uppercase;
        margin-bottom: 16px;
    }
    .hero-dot {
        width: 8px; height: 8px; border-radius: 50%;
        background: var(--accent); animation: pulse 2s infinite;
    }
    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 3.05rem; font-weight: 700; line-height: 1.02;
        letter-spacing: -0.02em; margin: 0 0 10px 0;
    }
    .hero-title .grad {
        background: linear-gradient(110deg, var(--accent), var(--accent2), var(--accent));
        background-size: 220% auto;
        -webkit-background-clip: text; background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: gradientShift 6s ease infinite;
    }
    .hero-sub {
        font-size: 1.06rem; color: var(--muted); max-width: 680px;
        line-height: 1.6; font-weight: 400;
    }

    /* ── Cards / glass panels ────────────────────────────────────────────── */
    .card {
        background: var(--glass); border: 1px solid var(--glassbrd);
        border-radius: 18px; padding: 22px 24px;
        backdrop-filter: blur(14px);
        box-shadow: 0 10px 34px -18px var(--shadow);
        animation: riseIn 0.6s cubic-bezier(.2,.7,.2,1) both;
    }
    .card:hover { border-color: color-mix(in srgb, var(--accent) 35%, var(--glassbrd)); }
    .card, .card:hover { transition: border-color .3s ease, transform .3s ease; }

    .eyebrow {
        font-size: 11px; font-weight: 700; letter-spacing: .12em;
        text-transform: uppercase; color: var(--accent); margin-bottom: 6px;
    }
    .section-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.5rem; font-weight: 600; letter-spacing: -0.01em;
        margin: 4px 0 4px 0; color: var(--text);
    }
    .section-desc { color: var(--muted); font-size: .96rem; line-height: 1.6; }

    /* ── Metric stat cards ───────────────────────────────────────────────── */
    .stat {
        background: var(--surface); border: 1px solid var(--border);
        border-radius: 15px; padding: 18px 20px; height: 100%;
        transition: transform .25s ease, border-color .25s ease;
        animation: riseIn .6s both;
    }
    .stat:hover { transform: translateY(-3px); border-color: color-mix(in srgb, var(--accent) 40%, var(--border)); }
    .stat-label { font-size: 12px; font-weight: 600; letter-spacing: .05em;
        text-transform: uppercase; color: var(--faint); margin-bottom: 8px; }
    .stat-value { font-family: 'Space Grotesk', sans-serif;
        font-size: 2rem; font-weight: 700; line-height: 1; color: var(--text); }
    .stat-value.accent { color: var(--accent); }
    .stat-foot { font-size: 12px; color: var(--muted); margin-top: 8px; }

    /* ── Prediction badge (big result) ───────────────────────────────────── */
    .verdict {
        border-radius: 20px; padding: 30px 28px; text-align: center;
        border: 1px solid var(--vc); position: relative; overflow: hidden;
        background: color-mix(in srgb, var(--vc) 12%, var(--surface));
        animation: riseIn .55s cubic-bezier(.2,.7,.2,1) both;
    }
    .verdict::before {
        content: ""; position: absolute; inset: 0;
        background: radial-gradient(420px 180px at 50% 0%, color-mix(in srgb, var(--vc) 24%, transparent), transparent 70%);
        pointer-events: none;
    }
    .verdict-label { font-size: 11px; font-weight: 700; letter-spacing: .16em;
        text-transform: uppercase; color: var(--muted); margin-bottom: 10px; }
    .verdict-class {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 3.2rem; font-weight: 700; line-height: 1;
        color: var(--vc); letter-spacing: -0.01em;
        text-shadow: 0 0 34px color-mix(in srgb, var(--vc) 45%, transparent);
    }
    .verdict-tag { display: inline-block; margin-top: 12px; padding: 5px 14px;
        border-radius: 999px; font-size: 13px; font-weight: 600;
        background: color-mix(in srgb, var(--vc) 18%, transparent);
        color: var(--vc); border: 1px solid color-mix(in srgb, var(--vc) 40%, transparent); }

    /* ── Confidence bar ──────────────────────────────────────────────────── */
    .conf-wrap { margin-top: 6px; }
    .conf-row { display: flex; align-items: center; gap: 12px; margin: 9px 0; }
    .conf-name { width: 74px; font-size: 13px; font-weight: 600; color: var(--muted);
        font-family: 'JetBrains Mono', monospace; }
    .conf-track { flex: 1; height: 10px; border-radius: 999px;
        background: var(--border); overflow: hidden; }
    .conf-fill { height: 100%; border-radius: 999px;
        background: linear-gradient(90deg, color-mix(in srgb, var(--cc) 60%, transparent), var(--cc));
        animation: growBar 1s cubic-bezier(.2,.8,.2,1) both; }
    @keyframes growBar { from { width: 0 !important; } }
    .conf-pct { width: 52px; text-align: right; font-size: 13px; font-weight: 700;
        color: var(--text); font-family: 'JetBrains Mono', monospace; }

    /* ── Plain-English explanation box ───────────────────────────────────── */
    .explain {
        border-left: 3px solid var(--accent);
        background: color-mix(in srgb, var(--accent) 8%, var(--surface));
        border-radius: 0 14px 14px 0; padding: 16px 20px; margin-top: 4px;
        font-size: 1.02rem; line-height: 1.65; color: var(--text);
        animation: fadeIn .8s both;
    }
    .explain b { color: var(--accent); font-weight: 700; }

    /* ── Tabs ────────────────────────────────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px; background: var(--surface); padding: 6px;
        border-radius: 14px; border: 1px solid var(--border);
    }
    .stTabs [data-baseweb="tab"] {
        height: 42px; border-radius: 10px; padding: 0 18px;
        font-weight: 600; font-size: 14px; color: var(--muted);
        background: transparent; border: none;
    }
    .stTabs [data-baseweb="tab"]:hover { color: var(--text); background: var(--elevated); }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
        color: #04121a !important; box-shadow: 0 6px 18px -8px var(--accent);
    }
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

    /* ── Inputs / selects / buttons ──────────────────────────────────────── */
    div[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input {
        background: var(--surface) !important; border: 1px solid var(--border) !important;
        border-radius: 11px !important; color: var(--text) !important;
    }
    div[data-baseweb="select"] > div:hover { border-color: var(--accent) !important; }
    .stButton > button, .stDownloadButton > button {
        border-radius: 11px; border: 1px solid var(--border);
        background: var(--surface); color: var(--text);
        font-weight: 600; padding: 8px 18px; transition: all .2s ease;
    }
    .stButton > button:hover {
        border-color: var(--accent); color: var(--accent);
        transform: translateY(-1px); box-shadow: 0 8px 20px -12px var(--accent);
    }

    /* ── Feature table ───────────────────────────────────────────────────── */
    .ftable { width: 100%; border-collapse: collapse; font-size: 13px;
        font-family: 'JetBrains Mono', monospace; }
    .ftable td { padding: 7px 12px; border-bottom: 1px solid var(--border); }
    .ftable td:first-child { color: var(--muted); }
    .ftable td:last-child { text-align: right; color: var(--text); font-weight: 600; }
    .ftable tr:hover td { background: var(--elevated); }

    /* ── Pipeline animation (How It Works) ───────────────────────────────── */
    .pipe { position: relative; padding: 10px 0; }
    .pipe-track { display: flex; align-items: stretch; justify-content: space-between;
        gap: 10px; flex-wrap: nowrap; }
    .pipe-node {
        flex: 1; min-width: 0; text-align: center; padding: 20px 10px;
        border-radius: 16px; background: var(--surface);
        border: 1px solid var(--border); position: relative;
        animation: riseIn .6s both; transition: transform .3s ease, border-color .3s ease;
    }
    .pipe-node:hover { transform: translateY(-4px); border-color: var(--pc); }
    .pipe-node .ico {
        width: 46px; height: 46px; margin: 0 auto 12px; border-radius: 13px;
        display: flex; align-items: center; justify-content: center; font-size: 22px;
        background: color-mix(in srgb, var(--pc) 16%, transparent);
        border: 1px solid color-mix(in srgb, var(--pc) 40%, transparent);
        color: var(--pc);
        animation: pulse 2.6s infinite;
    }
    .pipe-node .pt { font-weight: 700; font-size: 14px; color: var(--text);
        margin-bottom: 4px; font-family: 'Space Grotesk', sans-serif; }
    .pipe-node .pd { font-size: 11.5px; color: var(--muted); line-height: 1.4; }
    .pipe-node .pstep { position: absolute; top: 10px; right: 12px;
        font-size: 10px; font-weight: 700; color: var(--faint);
        font-family: 'JetBrains Mono', monospace; }
    .pipe-arrow { display: flex; align-items: center; color: var(--accent);
        font-size: 20px; animation: fadeIn 1s both; }
    .pipe-arrow .beam {
        width: 26px; height: 2px; position: relative; overflow: hidden;
        background: var(--border); border-radius: 2px;
    }
    .pipe-arrow .beam::after {
        content: ""; position: absolute; top: 0; left: -40%; width: 40%; height: 100%;
        background: linear-gradient(90deg, transparent, var(--accent), transparent);
        animation: beamMove 1.6s linear infinite;
    }
    @keyframes beamMove { to { left: 120%; } }

    /* ── Info / architecture list ────────────────────────────────────────── */
    .feat-row { display: flex; gap: 14px; padding: 14px 0;
        border-bottom: 1px solid var(--border); animation: riseIn .5s both; }
    .feat-row:last-child { border-bottom: none; }
    .feat-ico { flex-shrink: 0; width: 40px; height: 40px; border-radius: 11px;
        display: flex; align-items: center; justify-content: center; font-size: 19px;
        background: color-mix(in srgb, var(--accent) 14%, transparent);
        border: 1px solid color-mix(in srgb, var(--accent) 32%, transparent); }
    .feat-txt h4 { margin: 0 0 3px 0; font-size: 15px; font-weight: 600; color: var(--text);
        font-family: 'Space Grotesk', sans-serif; }
    .feat-txt p { margin: 0; font-size: 13.5px; color: var(--muted); line-height: 1.55; }

    /* Step chips for the guide */
    .gstep { display: flex; gap: 16px; padding: 16px 0; animation: riseIn .5s both; }
    .gnum { flex-shrink: 0; width: 34px; height: 34px; border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        font-weight: 700; font-size: 14px; font-family: 'Space Grotesk', sans-serif;
        background: linear-gradient(135deg, var(--accent), var(--accent2));
        color: #04121a; }
    .gbody h4 { margin: 4px 0 4px 0; font-size: 15px; color: var(--text); font-weight: 600; }
    .gbody p { margin: 0; color: var(--muted); font-size: 13.5px; line-height: 1.6; }
    .gbody code { background: var(--elevated); padding: 2px 8px; border-radius: 6px;
        font-family: 'JetBrains Mono', monospace; font-size: 12.5px; color: var(--accent);
        border: 1px solid var(--border); }

    /* Pills */
    .pill { display: inline-block; padding: 4px 12px; border-radius: 999px;
        font-size: 12px; font-weight: 600; margin: 3px 5px 3px 0;
        background: var(--elevated); border: 1px solid var(--border); color: var(--muted); }
    .pill.on { background: color-mix(in srgb, var(--accent) 16%, transparent);
        color: var(--accent); border-color: color-mix(in srgb, var(--accent) 40%, transparent); }

    /* Divider */
    .hr { height: 1px; background: var(--border); border: none; margin: 26px 0; }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background: var(--surface); border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] .stRadio label { color: var(--text); }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 10px; height: 10px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 10px; }
    ::-webkit-scrollbar-thumb:hover { background: var(--faint); }
    """

    return f"<style>{variables}{static}</style>"
