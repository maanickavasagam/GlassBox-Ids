"""
Styling module for the GlassBox IDS dashboard.

Design language: restrained and editorial — near-black canvas, hairline
borders, a single accent colour used sparingly, real SVG line icons (no
emoji), and only tasteful, finite motion. get_css() returns a full <style>
block for the active theme; icon() returns inline SVG glyphs.
"""

# ── Semantic per-class colours (used for small dots / chips, not big glows) ──
CLASS_COLORS = {
    "Normal": "#22c55e",  # green   — safe
    "DoS":    "#f43f5e",  # rose    — flooding attack
    "Probe":  "#f59e0b",  # amber   — reconnaissance
    "R2L":    "#fb923c",  # orange  — remote-to-local
    "U2R":    "#e879f9",  # magenta — privilege escalation (rarest)
    "Unknown":"#71717a",  # zinc    — unmapped
}

# ── Theme palettes ────────────────────────────────────────────────────────────
DARK = {
    "bg":       "#0a0a0c",
    "bg2":      "#0c0c10",
    "surface":  "#121216",
    "elevated": "#17171d",
    "border":   "#232329",
    "hair":     "#1c1c22",
    "text":     "#fafafa",
    "muted":    "#a1a1ab",
    "faint":    "#63636e",
    "accent":   "#7c6cf6",
    "accentmut":"#9a8dff",
    "shadow":   "rgba(0, 0, 0, 0.55)",
    "grid":     "#20202a",
}
LIGHT = {
    "bg":       "#fbfbfd",
    "bg2":      "#f4f4f6",
    "surface":  "#ffffff",
    "elevated":  "#ffffff",
    "border":   "#e6e6ea",
    "hair":     "#eeeef1",
    "text":     "#0b0b0f",
    "muted":    "#52525b",
    "faint":    "#8a8a94",
    "accent":   "#6a58e8",
    "accentmut":"#5445c8",
    "shadow":   "rgba(11, 11, 15, 0.08)",
    "grid":     "#ececf0",
}


def get_palette(theme_name):
    """Returns the colour dictionary for the requested theme ('dark'/'light')."""
    return DARK if theme_name == "dark" else LIGHT


# ── Inline SVG line icons (Lucide-style, stroke = currentColor) ───────────────
# Each entry is the inner markup of a 24×24 viewBox with no fill.
_ICON_PATHS = {
    "shield":   '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "shield_check": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/>',
    "inbox":    '<path d="M12 3v11"/><path d="M8 10l4 4 4-4"/><path d="M4 15v3a2 2 0 002 2h12a2 2 0 002-2v-3"/>',
    "sliders":  '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>',
    "cpu":      '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "layers":   '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "scale":    '<path d="M12 3v18"/><path d="M5 21h14"/><path d="M6 8l-4 8h8z"/><path d="M18 8l-4 8h8z"/><path d="M6 8l6-2 6 2"/>',
    "search":   '<circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>',
    "monitor":  '<rect x="2" y="3" width="20" height="14" rx="2"/><line x1="8" y1="21" x2="16" y2="21"/><line x1="12" y1="17" x2="12" y2="21"/>',
    "bulb":     '<path d="M9 18h6"/><path d="M10 22h4"/><path d="M12 2a7 7 0 00-4 12c.6.6 1 1.4 1 2h6c0-.6.4-1.4 1-2a7 7 0 00-4-12z"/>',
    "message":  '<path d="M21 15a2 2 0 01-2 2H7l-4 4V5a2 2 0 012-2h14a2 2 0 012 2z"/>',
    "target":   '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
    "refresh":  '<polyline points="23 4 23 10 17 10"/><polyline points="1 20 1 14 7 14"/><path d="M3.5 9a9 9 0 0114.9-3.4L23 10"/><path d="M1 14l4.6 4.4A9 9 0 0020.5 15"/>',
    "moon":     '<path d="M21 12.8A9 9 0 1111.2 3 7 7 0 0021 12.8z"/>',
    "sun":      '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
    "dice":     '<rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.3" fill="currentColor" stroke="none"/><circle cx="15.5" cy="15.5" r="1.3" fill="currentColor" stroke="none"/><circle cx="12" cy="12" r="1.3" fill="currentColor" stroke="none"/>',
    "chevron":  '<polyline points="9 18 15 12 9 6"/>',
    "database": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>',
    "book":     '<path d="M4 19.5A2.5 2.5 0 016.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 014 19.5v-15A2.5 2.5 0 016.5 2z"/>',
    "grid":     '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/>',
    "brain":    '<path d="M9.5 2a3 3 0 00-3 3 3 3 0 00-1.5 5.6A3 3 0 006 16a3 3 0 003 3 2.5 2.5 0 003-2.5V4.5A2.5 2.5 0 009.5 2z"/><path d="M14.5 2a3 3 0 013 3 3 3 0 011.5 5.6A3 3 0 0118 16a3 3 0 01-3 3 2.5 2.5 0 01-3-2.5"/>',
}


def icon(name, size=20, stroke=2, cls=""):
    """
    Returns an inline SVG string for the named line icon.
    Colour follows the surrounding text (stroke = currentColor), so the
    same glyph adapts to whatever context colour it sits in.
    """
    inner = _ICON_PATHS.get(name, "")
    return (
        f'<svg class="ic {cls}" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="currentColor" stroke-width="{stroke}" '
        f'stroke-linecap="round" stroke-linejoin="round">{inner}</svg>'
    )


def logo(size=28, stroke=2):
    """
    The GlassBox mark: a wireframe cube (the 'box') with a single lit core
    node visible inside it — a literal glass box you can see into. Custom
    geometry, no generic shield, colour follows currentColor.
    """
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 32 32" fill="none" '
        f'stroke="currentColor" stroke-width="{stroke}" stroke-linejoin="round" '
        f'stroke-linecap="round">'
        f'<path d="M16 3 L27 9 L27 23 L16 29 L5 23 L5 9 Z"/>'   # cube silhouette
        f'<path d="M5 9 L16 15 L27 9"/>'                        # top face fold
        f'<path d="M16 15 L16 18.4"/>'                          # stem to core
        f'<circle cx="16" cy="21.6" r="2.5" fill="currentColor" stroke="none"/>'  # lit core
        f'</svg>'
    )


def get_css(theme_name):
    """Builds the complete <style> block for the given theme."""
    p = get_palette(theme_name)

    variables = f"""
    :root {{
        --bg:{p['bg']}; --bg2:{p['bg2']}; --surface:{p['surface']};
        --elevated:{p['elevated']}; --border:{p['border']}; --hair:{p['hair']};
        --text:{p['text']}; --muted:{p['muted']}; --faint:{p['faint']};
        --accent:{p['accent']}; --accentmut:{p['accentmut']};
        --shadow:{p['shadow']}; --grid:{p['grid']};
        --c-normal:{CLASS_COLORS['Normal']}; --c-dos:{CLASS_COLORS['DoS']};
        --c-probe:{CLASS_COLORS['Probe']}; --c-r2l:{CLASS_COLORS['R2L']};
        --c-u2r:{CLASS_COLORS['U2R']};
    }}
    """

    static = """
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;450;500;600;700&family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500&display=swap');

    /* ── Base ────────────────────────────────────────────────────────────── */
    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text);
        -webkit-font-smoothing: antialiased;
        letter-spacing: -0.006em;
    }
    .stApp { background: var(--bg); }
    /* Faint top glow that breathes slowly — sits behind everything */
    .stApp::before {
        content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
        background:
            radial-gradient(720px 340px at 50% -170px,
                color-mix(in srgb, var(--accent) 11%, transparent), transparent 70%);
        animation: breathe 9s ease-in-out infinite;
    }
    /* Subtle grid that slowly drifts up — texture without noise */
    .stApp::after {
        content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
        background-image:
            linear-gradient(var(--grid) 1px, transparent 1px),
            linear-gradient(90deg, var(--grid) 1px, transparent 1px);
        background-size: 46px 46px;
        -webkit-mask-image: radial-gradient(680px 420px at 50% -40px, #000 0%, transparent 72%);
        mask-image: radial-gradient(680px 420px at 50% -40px, #000 0%, transparent 72%);
        opacity: .5; animation: gridDrift 22s linear infinite;
    }
    @keyframes breathe { 0%,100% { opacity: .8; } 50% { opacity: 1; } }
    @keyframes gridDrift { to { background-position: 0 -46px, 0 0; } }
    .block-container { padding-top: 2.4rem; padding-bottom: 4rem; max-width: 1120px; position: relative; z-index: 1; }

    #MainMenu, header[data-testid="stHeader"], footer { visibility: hidden; }
    .stDeployButton, [data-testid="stStatusWidget"] { display: none; }

    .ic { display: inline-block; vertical-align: middle; flex-shrink: 0; }

    /* ── Motion (finite, restrained) ─────────────────────────────────────── */
    @keyframes riseIn { from { opacity:0; transform: translateY(10px); } to { opacity:1; transform:none; } }
    @keyframes fadeIn { from { opacity:0; } to { opacity:1; } }
    @keyframes softPulse {
        0%,100% { opacity: 1; box-shadow: 0 0 0 0 color-mix(in srgb, var(--accent) 45%, transparent); }
        50%     { opacity: .55; box-shadow: 0 0 0 5px transparent; }
    }
    @keyframes growBar { from { transform: scaleX(0); } to { transform: scaleX(1); } }
    @keyframes beam { 0% { left:-30%; } 100% { left:110%; } }
    .rise { animation: riseIn .5s cubic-bezier(.2,.7,.2,1) both; }

    /* ── Type scale ──────────────────────────────────────────────────────── */
    .eyebrow {
        font-size: 11.5px; font-weight: 600; letter-spacing: .14em;
        text-transform: uppercase; color: var(--faint);
        display: inline-flex; align-items: center; gap: 7px; margin-bottom: 10px;
    }
    .eyebrow .dot { width:5px; height:5px; border-radius:50%; background:var(--accent); }
    .h-title {
        font-size: 1.42rem; font-weight: 600; letter-spacing: -0.02em;
        color: var(--text); margin: 0 0 6px 0; line-height: 1.2;
    }
    .h-desc { color: var(--muted); font-size: .95rem; line-height: 1.6; max-width: 62ch; }

    /* ── Hero ────────────────────────────────────────────────────────────── */
    .hero { animation: riseIn .6s cubic-bezier(.2,.7,.2,1) both; margin: 6px 0 30px; }
    .hero-ey {
        display:inline-flex; align-items:center; gap:8px;
        font-size: 12px; font-weight:600; letter-spacing:.12em; text-transform:uppercase;
        color: var(--muted); padding:6px 12px; border:1px solid var(--border);
        border-radius: 999px; background: var(--surface); margin-bottom: 22px;
    }
    .hero-ey .live { width:7px; height:7px; border-radius:50%; background:var(--accent);
        animation: softPulse 2.4s ease-in-out infinite; }
    .hero-title {
        font-size: 3.4rem; font-weight: 600; line-height: 1.03;
        letter-spacing: -0.035em; margin: 0 0 18px 0; color: var(--text);
    }
    .hero-title .accent { color: var(--accent); }
    .hero-title .serif { font-family: 'Instrument Serif', Georgia, serif;
        font-weight: 400; font-style: italic; letter-spacing: -0.01em; }
    .hero-sub { font-size: 1.08rem; color: var(--muted); max-width: 60ch; line-height: 1.65; font-weight: 400; }

    /* ── Cards ───────────────────────────────────────────────────────────── */
    .card {
        background: var(--surface); border: 1px solid var(--border);
        border-radius: 16px; padding: 22px 24px;
        box-shadow: 0 1px 0 color-mix(in srgb, var(--text) 4%, transparent),
                    0 12px 32px -24px var(--shadow);
        animation: riseIn .5s cubic-bezier(.2,.7,.2,1) both;
    }
    .card + .card { margin-top: 14px; }
    .hr { height: 1px; background: var(--hair); border: none; margin: 30px 0; }

    /* ── Stat cards ──────────────────────────────────────────────────────── */
    .stat {
        background: var(--surface); border: 1px solid var(--border);
        border-radius: 14px; padding: 18px 20px; height: 100%;
        transition: border-color .2s ease; animation: riseIn .5s both;
    }
    .stat:hover { border-color: color-mix(in srgb, var(--accent) 45%, var(--border)); }
    .stat-label { font-size: 11.5px; font-weight: 550; letter-spacing: .03em;
        color: var(--faint); margin-bottom: 10px; display:flex; align-items:center; gap:7px; }
    .stat-label .ic { color: var(--faint); }
    .stat-value { font-size: 1.85rem; font-weight: 650; line-height: 1; color: var(--text);
        letter-spacing: -0.02em; }
    .stat-value.accent { color: var(--accent); }
    .stat-foot { font-size: 12px; color: var(--muted); margin-top: 9px; }

    /* ── Verdict ─────────────────────────────────────────────────────────── */
    .verdict {
        border: 1px solid var(--border); border-radius: 18px;
        background: var(--surface); padding: 0; overflow: hidden;
        animation: riseIn .5s cubic-bezier(.2,.7,.2,1) both;
    }
    .verdict-bar { height: 3px; background: var(--vc); }
    .verdict-body { padding: 26px 26px 24px; }
    .verdict-top { display:flex; align-items:center; justify-content:space-between; margin-bottom: 18px; }
    .verdict-label { font-size: 11px; font-weight: 600; letter-spacing: .14em;
        text-transform: uppercase; color: var(--faint); }
    .verdict-chip { display:inline-flex; align-items:center; gap:7px; font-size:12px;
        font-weight:600; color:var(--vc); padding:4px 11px; border-radius:999px;
        background: color-mix(in srgb, var(--vc) 12%, transparent);
        border: 1px solid color-mix(in srgb, var(--vc) 32%, transparent); }
    .verdict-chip .d { width:6px; height:6px; border-radius:50%; background:var(--vc); }
    .verdict-class { font-size: 2.9rem; font-weight: 650; line-height: 1;
        color: var(--text); letter-spacing: -0.03em; margin-bottom: 6px; }
    .verdict-conf { font-size: 14px; color: var(--muted); font-family:'JetBrains Mono',monospace; }
    .verdict-conf b { color: var(--text); font-weight: 500; }
    .verdict-truth { margin-top: 14px; padding-top: 14px; border-top: 1px solid var(--hair);
        font-size: 12.5px; color: var(--muted); display:flex; align-items:center; gap:7px; }

    /* ── Confidence bars ─────────────────────────────────────────────────── */
    .conf-row { display:flex; align-items:center; gap:12px; margin:11px 0; }
    .conf-name { width:64px; font-size:12.5px; font-weight:500; color:var(--muted);
        font-family:'JetBrains Mono',monospace; }
    .conf-track { flex:1; height:7px; border-radius:999px; background:var(--hair); overflow:hidden; }
    .conf-fill { height:100%; border-radius:999px; background:var(--cc);
        transform-origin:left; animation: growBar .8s cubic-bezier(.2,.8,.2,1) both; }
    .conf-pct { width:46px; text-align:right; font-size:12.5px; font-weight:600; color:var(--text);
        font-family:'JetBrains Mono',monospace; }

    /* ── Explanation ─────────────────────────────────────────────────────── */
    .explain {
        border: 1px solid var(--border); border-radius: 14px;
        background: var(--elevated); padding: 18px 20px;
        font-size: 1rem; line-height: 1.65; color: var(--text); animation: fadeIn .7s both;
    }
    .explain .q { display:flex; align-items:center; gap:8px; font-size:11px; font-weight:600;
        letter-spacing:.12em; text-transform:uppercase; color:var(--accent); margin-bottom:12px; }
    .explain b { color: var(--text); font-weight: 600;
        border-bottom: 1.5px solid color-mix(in srgb, var(--accent) 55%, transparent); }

    /* ── Tabs ────────────────────────────────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px; background: transparent; padding: 0; border-bottom: 1px solid var(--border);
        margin-bottom: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 44px; border-radius: 0; padding: 0 16px; font-weight: 500; font-size: 14px;
        color: var(--muted); background: transparent !important; border: none;
        border-bottom: 2px solid transparent; margin-bottom: -1px;
    }
    .stTabs [data-baseweb="tab"]:hover { color: var(--text); }
    .stTabs [aria-selected="true"] {
        color: var(--text) !important; border-bottom: 2px solid var(--accent) !important;
        background: transparent !important;
    }
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }
    .stTabs [data-baseweb="tab-panel"] { padding-top: 20px; }

    /* ── Inputs / buttons ────────────────────────────────────────────────── */
    div[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input {
        background: var(--surface) !important; border: 1px solid var(--border) !important;
        border-radius: 10px !important; color: var(--text) !important; font-size: 14px !important;
    }
    div[data-baseweb="select"] > div:hover { border-color: color-mix(in srgb,var(--accent) 55%,var(--border)) !important; }
    div[data-baseweb="popover"] li:hover { background: var(--elevated) !important; }
    .stButton > button {
        border-radius: 10px; border: 1px solid var(--border); background: var(--surface);
        color: var(--text); font-weight: 500; font-size: 13.5px; padding: 9px 16px;
        transition: all .18s ease;
    }
    .stButton > button:hover { border-color: var(--accent); color: var(--accent); background: var(--elevated); }
    .stButton > button:active { transform: translateY(1px); }
    /* Slider accent */
    .stSlider [data-baseweb="slider"] div[role="slider"] { background: var(--accent) !important; }

    /* ── Feature table ───────────────────────────────────────────────────── */
    .ftable { width:100%; border-collapse:collapse; font-size:12.5px; font-family:'JetBrains Mono',monospace; }
    .ftable td { padding:8px 14px; border-bottom:1px solid var(--hair); }
    .ftable tr:last-child td { border-bottom:none; }
    .ftable td:first-child { color: var(--muted); }
    .ftable td:last-child { text-align:right; color:var(--text); font-weight:500; }
    .ftable tr:hover td { background: var(--elevated); }
    .scrollbox { max-height: 380px; overflow-y:auto; border:1px solid var(--border);
        border-radius:12px; background: var(--surface); }

    /* ── Pipeline ────────────────────────────────────────────────────────── */
    .pipe { display:flex; align-items:stretch; gap:0; }
    .pnode { flex:1; min-width:0; padding:22px 16px; border:1px solid var(--border);
        border-radius:14px; background:var(--surface); position:relative; text-align:left;
        animation: riseIn .5s both; transition: border-color .25s ease, transform .25s ease; }
    .pnode:hover { border-color: color-mix(in srgb,var(--accent) 45%,var(--border)); transform: translateY(-2px); }
    .pnode .pi { width:38px; height:38px; border-radius:10px; display:flex; align-items:center;
        justify-content:center; color:var(--accent); background: color-mix(in srgb,var(--accent) 10%,transparent);
        border:1px solid color-mix(in srgb,var(--accent) 22%,transparent); margin-bottom:14px; }
    .pnode .ps { position:absolute; top:16px; right:16px; font-size:11px; font-weight:600;
        color:var(--faint); font-family:'JetBrains Mono',monospace; }
    .pnode .pt { font-weight:600; font-size:14px; color:var(--text); margin-bottom:5px; letter-spacing:-0.01em; }
    .pnode .pd { font-size:12px; color:var(--muted); line-height:1.5; }
    .pconn { flex:0 0 34px; display:flex; align-items:center; justify-content:center; }
    .pconn .track { width:100%; height:1.5px; background:var(--border); position:relative; overflow:hidden; }
    .pconn .track::after { content:""; position:absolute; top:0; left:-30%; width:30%; height:100%;
        background: linear-gradient(90deg, transparent, var(--accent), transparent); animation: beam 2.2s linear infinite; }

    /* ── Feature list rows ───────────────────────────────────────────────── */
    .frow { display:flex; gap:14px; padding:15px 0; border-bottom:1px solid var(--hair); animation: riseIn .5s both; }
    .frow:last-child { border-bottom:none; }
    .fic { flex-shrink:0; width:38px; height:38px; border-radius:10px; display:flex; align-items:center;
        justify-content:center; color:var(--accent); background: color-mix(in srgb,var(--accent) 9%,transparent);
        border:1px solid color-mix(in srgb,var(--accent) 20%,transparent); }
    .ftx h4 { margin:1px 0 4px; font-size:14.5px; font-weight:600; color:var(--text); letter-spacing:-0.01em; }
    .ftx p { margin:0; font-size:13px; color:var(--muted); line-height:1.55; }

    /* ── Guide steps ─────────────────────────────────────────────────────── */
    .gstep { display:flex; gap:15px; padding:15px 0; animation: riseIn .5s both; }
    .gnum { flex-shrink:0; width:28px; height:28px; border-radius:8px; display:flex; align-items:center;
        justify-content:center; font-weight:600; font-size:13px; color:var(--accent);
        background: color-mix(in srgb,var(--accent) 10%,transparent);
        border:1px solid color-mix(in srgb,var(--accent) 22%,transparent);
        font-family:'JetBrains Mono',monospace; }
    .gbody h4 { margin:3px 0 5px; font-size:14px; color:var(--text); font-weight:600; letter-spacing:-0.01em; }
    .gbody p { margin:0; color:var(--muted); font-size:13px; line-height:1.6; }
    .gbody code, .icode { background: var(--elevated); padding:2px 7px; border-radius:6px;
        font-family:'JetBrains Mono',monospace; font-size:12px; color:var(--accent); border:1px solid var(--border); }

    /* ── Pills / legend ──────────────────────────────────────────────────── */
    .pill { display:inline-flex; align-items:center; gap:7px; padding:5px 12px; border-radius:8px;
        font-size:12.5px; font-weight:500; margin:4px 6px 4px 0; background:var(--surface);
        border:1px solid var(--border); color:var(--muted); }
    .pill .d { width:7px; height:7px; border-radius:50%; }
    .legend-row { display:flex; align-items:center; gap:10px; padding:9px 0; font-size:13px; color:var(--muted); }
    .legend-row .d { width:8px; height:8px; border-radius:50%; flex-shrink:0; }
    .legend-row b { color:var(--text); font-weight:600; width:58px; display:inline-block; }

    /* ── Sidebar ─────────────────────────────────────────────────────────── */
    section[data-testid="stSidebar"] { background: var(--bg2); border-right: 1px solid var(--border); }
    section[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }
    .side-logo { display:flex; align-items:center; gap:11px; }
    .side-logo .mark { width:40px; height:40px; border-radius:11px; display:flex; align-items:center;
        justify-content:center; color:var(--accent); background: var(--surface);
        border:1px solid color-mix(in srgb, var(--accent) 32%, var(--border)); }
    .side-name { font-weight:650; font-size:16px; color:var(--text); line-height:1; letter-spacing:-0.01em; }
    .side-tag { font-size:10.5px; color:var(--faint); letter-spacing:.08em; margin-top:4px; text-transform:uppercase; }
    .side-stat { display:flex; align-items:center; justify-content:space-between; font-size:12.5px;
        padding:7px 0; border-bottom:1px solid var(--hair); }
    .side-stat:last-child { border-bottom:none; }
    .side-stat span { color:var(--muted); }
    .side-stat b { color:var(--text); font-weight:600; }
    .online { display:flex; align-items:center; gap:8px; font-size:12.5px; font-weight:600;
        color:var(--accent); margin-bottom:12px; }
    .online .d { width:7px; height:7px; border-radius:50%; background:var(--accent);
        animation: softPulse 2.4s ease-in-out infinite; }

    /* Segmented theme toggle (radio restyle) */
    section[data-testid="stSidebar"] .stRadio > div { flex-direction: row; gap:6px;
        background: var(--surface); padding:4px; border-radius:10px; border:1px solid var(--border); }
    section[data-testid="stSidebar"] .stRadio label { flex:1; justify-content:center; margin:0;
        padding:6px 8px; border-radius:7px; font-size:13px; color:var(--muted); cursor:pointer; }
    section[data-testid="stSidebar"] .stRadio label:has(input:checked) {
        background: var(--elevated); color: var(--text); box-shadow: 0 1px 3px -1px var(--shadow); }
    section[data-testid="stSidebar"] .stRadio [data-testid="stMarkdownContainer"] { display:flex; }

    /* Dataframe polish */
    [data-testid="stDataFrame"] { border:1px solid var(--border); border-radius:12px; }

    /* ── Primary (accent-filled) buttons ─────────────────────────────────── */
    .stButton > button[kind="primary"] {
        background: var(--accent); border: 1px solid var(--accent); color: #ffffff;
        font-weight: 600; font-size: 14.5px; padding: 12px 22px; border-radius: 11px;
    }
    .stButton > button[kind="primary"]:hover {
        background: var(--accentmut); border-color: var(--accentmut); color: #ffffff;
        transform: translateY(-1px); box-shadow: 0 12px 30px -12px var(--accent);
    }

    /* ── Compact theme toggle (single switch) ────────────────────────────── */
    [data-testid="stToggle"] { align-items: center; }
    [data-testid="stToggle"] label { font-size: 13px; color: var(--muted); font-weight: 500; }

    /* ── Launch / landing page ───────────────────────────────────────────── */
    .land { max-width: 720px; margin: 4vh auto 0; text-align: center;
        animation: riseIn .7s cubic-bezier(.2,.7,.2,1) both; }
    .land-mark { width: 78px; height: 78px; border-radius: 20px; display: flex;
        align-items: center; justify-content: center; margin: 0 auto 26px; color: var(--accent);
        background: var(--surface); border: 1px solid color-mix(in srgb, var(--accent) 30%, var(--border));
        box-shadow: 0 26px 64px -30px var(--accent); }
    .land-name { font-size: 12.5px; letter-spacing: .18em; text-transform: uppercase;
        color: var(--muted); font-weight: 600; margin-bottom: 20px; }
    .land-title { font-size: 3.35rem; font-weight: 600; letter-spacing: -0.035em;
        line-height: 1.05; color: var(--text); margin: 0 0 22px; }
    .land-title .serif { font-family: 'Instrument Serif', Georgia, serif; font-weight: 400; font-style: italic; }
    .land-title .accent { color: var(--accent); }
    .land-sub { font-size: 1.06rem; color: var(--muted); line-height: 1.65; max-width: 56ch; margin: 0 auto 28px; }
    .land-chips { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; margin-bottom: 4px; }

    /* Scrollbar */
    ::-webkit-scrollbar { width:9px; height:9px; }
    ::-webkit-scrollbar-track { background:transparent; }
    ::-webkit-scrollbar-thumb { background:var(--border); border-radius:10px; }
    ::-webkit-scrollbar-thumb:hover { background:var(--faint); }

    /* Footer */
    .foot { text-align:center; color:var(--faint); font-size:12px; padding-bottom:8px; }
    """

    return f"<style>{variables}{static}</style>"
