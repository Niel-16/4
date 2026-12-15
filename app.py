from __future__ import annotations

import json
import math
import warnings
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from streamlit_extras.metric_cards import style_metric_cards
except Exception:  # Optional styling enhancement.
    style_metric_cards = None


# -----------------------------------------------------------------------------
# App configuration and design system
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "assets"
DATA_PATH = BASE_DIR / "hotel_clean.csv"
MODEL_PATH = BASE_DIR / "model.joblib"
RESULTS_PATH = BASE_DIR / "results.json"
BACKGROUND_PATH = ASSET_DIR / "hotel_lobby_bg.webp"

st.set_page_config(
    page_title="LUXE | Hotel Reservation Intelligence",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

GOLD = "#D8B778"
GOLD_LIGHT = "#F0D9A7"
CREAM = "#F5F0E7"
MUTED = "#A9B5C3"
NAVY = "#101B29"
PANEL = "#152436"
TEAL = "#70C4B2"
BLUE = "#86ACD7"
RED = "#E47D78"
PURPLE = "#B4A0E8"
STATUS_COLORS = {"Canceled": RED, "Not_Canceled": TEAL}
MONTH_NAMES = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]
PLOTLY_TEMPLATE = "plotly_dark"


@st.cache_data(show_spinner=False)
def _background_base64(path_string: str) -> str:
    import base64

    path = Path(path_string)
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def apply_theme() -> None:
    bg64 = _background_base64(str(BACKGROUND_PATH))
    image_css = (
        f'url("data:image/webp;base64,{bg64}")'
        if bg64
        else "linear-gradient(135deg, #101b29, #24384b)"
    )
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

        :root {{
            --hotel-gold: {GOLD};
            --hotel-cream: {CREAM};
            --hotel-muted: {MUTED};
            --hotel-panel: rgba(16, 29, 44, .88);
            --hotel-border: rgba(216, 183, 120, .24);
        }}
        html, body, [class*="css"] {{ font-family: 'DM Sans', sans-serif; }}
        [data-testid="stAppViewContainer"] {{
            background-image: linear-gradient(115deg, rgba(7, 15, 25, .70), rgba(8, 18, 29, .48)), {image_css};
            background-size: cover;
            background-position: center 34%;
            background-attachment: fixed;
        }}
        [data-testid="stHeader"] {{ background: rgba(8, 16, 26, .18); }}
        [data-testid="stToolbar"] {{ right: 1rem; }}
        [data-testid="stMain"] {{ background: transparent; }}
        .block-container {{ max-width: 1560px; padding-top: 1.8rem; padding-bottom: 3.2rem; }}
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, rgba(10, 22, 35, .97), rgba(12, 28, 43, .95));
            border-right: 1px solid rgba(216, 183, 120, .20);
        }}
        [data-testid="stSidebar"] * {{ color: {CREAM}; }}
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{ color: #C3CCD6; }}
        h1, h2, h3 {{ color: {CREAM}; letter-spacing: -.02em; }}
        h1 {{ font-family: 'Playfair Display', serif !important; font-weight: 600 !important; }}
        h2, h3 {{ font-family: 'DM Sans', sans-serif !important; }}
        p, label, li, .stCaption {{ color: #D3DCE5; }}
        [data-testid="stMetric"] {{
            background: linear-gradient(145deg, rgba(23, 41, 59, .94), rgba(13, 27, 42, .94));
            border: 1px solid var(--hotel-border);
            border-radius: 16px;
            padding: 17px 18px;
            box-shadow: 0 10px 28px rgba(0,0,0,.18);
        }}
        [data-testid="stMetricLabel"] p {{ color: #BEC9D3 !important; font-size: .83rem !important; }}
        [data-testid="stMetricValue"] {{ color: {CREAM} !important; font-weight: 700; }}
        [data-testid="stMetricDelta"] {{ font-size: .78rem; }}
        div[data-testid="stVerticalBlockBorderWrapper"] > div {{
            border-color: rgba(216, 183, 120, .24) !important;
            background: rgba(13, 27, 42, .74);
            border-radius: 16px;
        }}
        div[data-testid="stExpander"] {{ border-color: rgba(216, 183, 120, .23); background: rgba(15, 31, 47, .76); border-radius: 12px; }}
        .hotel-hero {{
            position: relative; overflow: hidden; border: 1px solid rgba(216,183,120,.38);
            border-radius: 22px; padding: 30px 34px; margin-bottom: 20px;
            background-image: linear-gradient(90deg, rgba(5,13,22,.82) 0%, rgba(7,17,28,.58) 52%, rgba(7,17,28,.24) 100%), {image_css};
            background-size: cover;
            background-position: center 48%;
            min-height: 260px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            box-shadow: 0 22px 55px rgba(0,0,0,.32), inset 0 0 0 1px rgba(255,255,255,.025);
        }}
        .hotel-hero:after {{ content:''; position:absolute; width:260px; height:260px; right:-60px; top:-85px; border:1px solid rgba(240,217,167,.34); border-radius:50%; box-shadow:0 0 0 22px rgba(216,183,120,.07), 0 0 0 54px rgba(216,183,120,.045), 0 0 75px rgba(216,183,120,.12); pointer-events:none; }}
        .hotel-hero > * {{ position:relative; z-index:1; }}
        .eyebrow {{ color:{GOLD_LIGHT}; text-transform:uppercase; letter-spacing:.20em; font-size:.70rem; font-weight:700; margin-bottom:8px; }}
        .hero-title {{ color:{CREAM}; font-family:'Playfair Display',serif; font-size:clamp(1.8rem,3vw,2.65rem); line-height:1.12; margin:0 0 9px 0; }}
        .hero-copy {{ color:#C5D0DA; font-size:.94rem; max-width:720px; margin:0; line-height:1.65; }}
        .hero-chip {{ display:inline-block; border:1px solid rgba(216,183,120,.36); color:{GOLD_LIGHT}; background:rgba(216,183,120,.09); padding:6px 11px; border-radius:100px; font-size:.72rem; margin-top:17px; margin-right:6px; }}
        .section-kicker {{ color:{GOLD_LIGHT}; font-size:.72rem; font-weight:700; letter-spacing:.17em; text-transform:uppercase; margin-bottom:4px; }}
        .section-title {{ font-family:'Playfair Display',serif; color:{CREAM}; font-size:1.5rem; margin:0 0 4px 0; }}
        .section-subtitle {{ color:#AEBBC8; font-size:.87rem; margin:0 0 14px 0; }}
        .insight-card {{ background:linear-gradient(135deg, rgba(25,44,61,.91), rgba(13,27,41,.90)); border:1px solid rgba(216,183,120,.22); border-radius:15px; padding:17px 19px; height:100%; }}
        .insight-label {{ color:#AEBBC8; font-size:.75rem; letter-spacing:.08em; text-transform:uppercase; margin-bottom:7px; }}
        .insight-value {{ color:{CREAM}; font-size:1.28rem; font-weight:700; margin-bottom:5px; }}
        .insight-note {{ color:#B7C4CF; font-size:.80rem; line-height:1.5; }}
        .status-pill {{ display:inline-block; border-radius:50px; padding:5px 10px; font-size:.75rem; font-weight:700; }}
        .gold-divider {{ border:0; height:1px; background:linear-gradient(90deg,rgba(216,183,120,.55),rgba(216,183,120,0)); margin:18px 0; }}
        .small-note {{ font-size:.78rem; color:#9FADBA; line-height:1.55; }}
        div.stButton > button, div.stDownloadButton > button {{
            border:1px solid rgba(216,183,120,.6); border-radius:11px; color:#101B29;
            background:linear-gradient(135deg, #E8CB92, #CBA86A); font-weight:700;
            min-height:2.65rem; transition:all .18s ease;
        }}
        div.stButton > button:hover, div.stDownloadButton > button:hover {{
            border-color:#F2DCA9; color:#0D1722; transform:translateY(-1px);
            box-shadow:0 8px 20px rgba(216,183,120,.18);
        }}
        div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, div[data-baseweb="textarea"] > div {{
            background:rgba(20,37,53,.92); border-color:rgba(216,183,120,.25); border-radius:10px;
        }}
        [data-testid="stDataFrame"] {{ border:1px solid rgba(216,183,120,.20); border-radius:12px; overflow:hidden; }}
        [data-testid="stAlert"] {{ border-radius:12px; }}
        .stProgress > div > div > div > div {{ background:linear-gradient(90deg,#C9A66A,#E7D19F); }}
        a {{ color:{GOLD_LIGHT} !important; }}

        /* Premium masthead and top navigation */
        .brandbar {{ display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap; margin:0 0 12px 0; padding:4px 2px 12px 2px; border-bottom:1px solid rgba(216,183,120,.20); }}
        .brand-name {{ color:{GOLD_LIGHT}; font-family:'Playfair Display',serif; font-size:1.22rem; letter-spacing:.08em; font-weight:700; }}
        .brand-sub {{ color:#AEBBC8; font-size:.64rem; letter-spacing:.22em; text-transform:uppercase; margin-top:2px; }}
        .brand-status {{ color:#D9E2E9; font-size:.74rem; letter-spacing:.05em; }}
        div[data-testid="stRadio"] div[role="radiogroup"] {{ display:flex; flex-wrap:wrap; gap:8px; }}
        div[data-testid="stRadio"] div[role="radiogroup"] label {{
            background:rgba(16,31,47,.82); border:1px solid rgba(216,183,120,.24); border-radius:999px;
            padding:8px 14px; min-height:42px; transition:all .22s ease; cursor:pointer;
        }}
        div[data-testid="stRadio"] div[role="radiogroup"] label:hover {{
            border-color:rgba(240,217,167,.8); background:rgba(216,183,120,.13); transform:translateY(-2px);
            box-shadow:0 7px 20px rgba(216,183,120,.12);
        }}
        div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {{
            border-color:rgba(240,217,167,.82); background:linear-gradient(135deg,rgba(216,183,120,.24),rgba(216,183,120,.09));
            box-shadow:inset 0 0 0 1px rgba(240,217,167,.12),0 6px 18px rgba(0,0,0,.14);
        }}
        .control-deck-title {{ color:{GOLD_LIGHT}; font-size:.70rem; font-weight:800; letter-spacing:.18em; text-transform:uppercase; margin-bottom:3px; }}
        .control-deck-copy {{ color:#AEBBC8; font-size:.82rem; margin-bottom:14px; }}
        .filter-summary {{ display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; padding:10px 14px; border:1px solid rgba(216,183,120,.20); border-radius:12px; background:rgba(10,22,35,.66); margin:10px 0 22px 0; }}
        .filter-summary strong {{ color:{GOLD_LIGHT}; }}
        .filter-summary span {{ color:#B9C5D0; font-size:.78rem; }}

        /* Smooth scrolling, sticky top navigation, and polished dropdown menus. */
        html, body {{ scroll-behavior:smooth; scroll-padding-top:6.5rem; }}
        div[class*="st-key-top_navigation"] {{
            position:sticky; top:.5rem; z-index:1001; padding:9px 164px 9px 11px;
            border:1px solid rgba(216,183,120,.20); border-radius:16px;
            background:rgba(8,19,31,.88); backdrop-filter:blur(18px); -webkit-backdrop-filter:blur(18px);
            box-shadow:0 10px 26px rgba(0,0,0,.20); margin:0 0 14px 0;
        }}
        div[class*="st-key-top_navigation"]::after {{
            content:attr(data-luxe-motion-state); position:absolute; right:12px; top:50%; transform:translateY(-50%);
            display:inline-flex; align-items:center; padding:8px 10px; border:1px solid rgba(112,196,178,.34);
            border-radius:999px; color:#9EDBCB; background:rgba(54,116,102,.14);
            font-size:.61rem; font-weight:800; letter-spacing:.10em; white-space:nowrap;
        }}
        div[data-baseweb="select"] > div {{ transition:border-color .2s ease, box-shadow .2s ease, background .2s ease; }}
        div[data-baseweb="select"] > div:hover {{ border-color:rgba(240,217,167,.82) !important; box-shadow:0 0 0 3px rgba(216,183,120,.12); }}
        div[data-baseweb="tag"] {{ background:linear-gradient(135deg,#E8CB92,#CBA86A) !important; border:1px solid rgba(255,238,199,.70) !important; border-radius:8px !important; }}
        div[data-baseweb="tag"] span, div[data-baseweb="tag"] svg {{ color:#182535 !important; fill:#182535 !important; }}
        div[data-baseweb="tag"] button:hover {{ background:rgba(18,35,52,.12) !important; }}
        input[type="radio"], input[type="checkbox"] {{ accent-color:{GOLD} !important; }}
        div[data-testid="stSlider"] [role="slider"] {{ border-color:{GOLD_LIGHT} !important; box-shadow:0 0 0 3px rgba(216,183,120,.16) !important; }}
        div[data-testid="stSlider"] [data-baseweb="slider"] > div > div {{ background:{GOLD} !important; }}
        div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"] {{
            background:#132438 !important; border:1px solid rgba(216,183,120,.35) !important;
            border-radius:12px !important; box-shadow:0 18px 42px rgba(0,0,0,.42) !important;
        }}
        li[role="option"] {{ color:#F5F0E7 !important; transition:background .16s ease, color .16s ease; }}
        li[role="option"]:hover, li[role="option"][aria-selected="true"] {{
            background:rgba(216,183,120,.18) !important; color:#F0D9A7 !important;
        }}
        [data-baseweb="popover"] [data-testid="stMarkdownContainer"] p {{ color:#F5F0E7; }}
        [data-testid="stTextInput"] input:focus, [data-testid="stNumberInput"] input:focus {{
            border-color:rgba(240,217,167,.85) !important; box-shadow:0 0 0 3px rgba(216,183,120,.12) !important;
        }}

        /* Scroll reveal is activated by the interaction script only; content stays visible without JS. */
        /* Reveal never hides content by default: GSAP animates elements only after JS is confirmed. */
        .luxe-reveal {{ will-change:transform,opacity; }}
        .luxe-tilt {{ transform-style:preserve-3d; will-change:transform; }}
        .luxe-motion-status {{ display:inline-flex; align-items:center; gap:7px; padding:6px 10px; border:1px solid rgba(216,183,120,.30); border-radius:999px; color:{GOLD_LIGHT}; background:rgba(216,183,120,.08); font-size:.64rem; letter-spacing:.10em; white-space:nowrap; }}
        .luxe-motion-dot {{ width:7px; height:7px; display:inline-block; border-radius:50%; background:#93A4B5; box-shadow:0 0 0 4px rgba(147,164,181,.10); }}
        .luxe-motion-status.is-active .luxe-motion-dot {{ background:#70C4B2; box-shadow:0 0 0 4px rgba(112,196,178,.12),0 0 13px rgba(112,196,178,.40); }}
        .luxe-motion-status.is-fallback .luxe-motion-dot {{ background:#E2B66F; box-shadow:0 0 0 4px rgba(226,182,111,.11); }}
        .luxe-scroll-progress {{ position:fixed; inset:0 auto auto 0; width:100%; height:3px; z-index:100008; pointer-events:none; background:rgba(216,183,120,.10); }}
        .luxe-scroll-progress-fill {{ width:100%; height:100%; transform:scaleX(0); transform-origin:left center; background:linear-gradient(90deg,#B58A4B,#F5DDAA,#FFFFFF); box-shadow:0 0 14px rgba(240,217,167,.65); }}

        /* Hover shine: cards lift slightly and a soft light sweep passes over them. */
        [data-testid="stMetric"], .insight-card, .filter-summary, div[data-testid="stPlotlyChart"],
        [data-testid="stDataFrame"], div[data-testid="stVerticalBlockBorderWrapper"] {{
            position:relative; isolation:isolate; overflow:hidden;
            transition:transform .28s ease, box-shadow .28s ease, border-color .28s ease;
        }}
        [data-testid="stMetric"]::after, .insight-card::after, .filter-summary::after, div[data-testid="stPlotlyChart"]::after,
        [data-testid="stDataFrame"]::after, div[data-testid="stVerticalBlockBorderWrapper"]::after {{
            content:""; position:absolute; inset:-70% -55%; z-index:5; pointer-events:none;
            background:linear-gradient(112deg,transparent 40%,rgba(255,255,255,.035) 45%,rgba(240,217,167,.28) 50%,rgba(255,255,255,.07) 54%,transparent 61%);
            transform:translateX(-125%) rotate(7deg); transition:transform .85s cubic-bezier(.2,.75,.2,1);
        }}
        [data-testid="stMetric"]:hover, .insight-card:hover, .filter-summary:hover, div[data-testid="stPlotlyChart"]:hover,
        [data-testid="stDataFrame"]:hover, div[data-testid="stVerticalBlockBorderWrapper"]:hover {{
            border-color:rgba(240,217,167,.72) !important;
            box-shadow:0 16px 34px rgba(0,0,0,.34),0 0 26px rgba(216,183,120,.19) !important;
        }}
        [data-testid="stMetric"]:hover::after, .insight-card:hover::after, .filter-summary:hover::after, div[data-testid="stPlotlyChart"]:hover::after,
        [data-testid="stDataFrame"]:hover::after, div[data-testid="stVerticalBlockBorderWrapper"]:hover::after {{
            transform:translateX(125%) rotate(7deg);
        }}
        [data-testid="stMetric"] {{ overflow:hidden; }}
        div[data-testid="stPlotlyChart"] {{ border:1px solid rgba(216,183,120,.15); border-radius:16px; background:rgba(10,22,35,.22); }}
        .insight-card {{ position:relative; overflow:hidden; transition:transform .28s ease, box-shadow .28s ease, border-color .28s ease; }}
        div.stButton > button, div.stDownloadButton > button {{ position:relative; overflow:hidden; }}
        div.stButton > button:focus-visible, div.stDownloadButton > button:focus-visible {{ outline:3px solid {GOLD_LIGHT}; outline-offset:3px; }}
        @media (max-width: 760px) {{
            .block-container {{ padding-left:1rem; padding-right:1rem; }}
            .hotel-hero {{ padding:22px 20px; }}
            .hero-copy {{ font-size:.86rem; }}
        }}
        @media (prefers-reduced-motion: reduce) {{ * {{ transition:none !important; animation:none !important; scroll-behavior:auto !important; }} }}
        @media (max-width:760px) {{
            .luxe-motion-status {{ display:none; }}
            div[class*="st-key-top_navigation"] {{ padding-right:11px; }}
            div[class*="st-key-top_navigation"]::after {{ position:static; transform:none; margin:7px 0 0 3px; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(eyebrow: str, title: str, description: str, tags: list[str] | None = None) -> None:
    chips = "".join(f'<span class="hero-chip">{tag}</span>' for tag in (tags or []))
    st.markdown(
        f"""
        <div class="hotel-hero">
            <div class="eyebrow">{eyebrow}</div>
            <div class="hero-title">{title}</div>
            <p class="hero-copy">{description}</p>
            {chips}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(kicker: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div><div class="section-subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def insight_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f'<div class="insight-card"><div class="insight-label">{label}</div><div class="insight-value">{value}</div><div class="insight-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def style_chart(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "DM Sans, sans-serif", "color": CREAM, "size": 12},
        title={"font": {"size": 15, "color": CREAM}, "x": 0.02, "xanchor": "left"},
        margin={"l": 20, "r": 20, "t": 58, "b": 25},
        legend={"orientation": "h", "y": 1.10, "x": 0, "font": {"size": 10}},
        hoverlabel={"bgcolor": "#142638", "font": {"color": CREAM}},
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="rgba(255,255,255,.10)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,.08)", zeroline=False)
    return fig


def chart(fig: go.Figure, height: int = 360) -> None:
    st.plotly_chart(style_chart(fig, height), width="stretch", config={"displayModeBar": "hover", "responsive": True, "scrollZoom": True, "displaylogo": False})


# -----------------------------------------------------------------------------
# Premium interaction layer: magnetic buttons, cursor spotlight, tilt, reveal,
# custom cursor, smooth scrolling, dropdown polish, and back-to-top control.
# The script enhances the active Streamlit document and safely degrades on
# touch devices or when reduced motion is requested.
# -----------------------------------------------------------------------------
def install_interaction_layer() -> None:
    """Install GSAP micro-interactions in the active Streamlit document.

    `st.html` inserts markup directly into the app document (not an iframe), so
    all selectors and event listeners must target `window`/`document`, not
    `window.parent`. GSAP is bundled locally to avoid a CDN dependency.
    """
    gsap_path = ASSET_DIR / "vendor" / "gsap.min.js"
    if not gsap_path.exists():
        st.html(
            '<script>(()=>{const s=document.getElementById("luxe-motion-status");if(s){s.classList.add("is-fallback");const t=s.querySelector(".luxe-motion-text");if(t)t.textContent="MOTION · FALLBACK";}const n=document.querySelector("div[class*=st-key-top_navigation]");if(n)n.setAttribute("data-luxe-motion-state","MOTION FALLBACK");})();</script>',
            unsafe_allow_javascript=True,
        )
        return

    gsap_source = gsap_path.read_text(encoding="utf-8")
    gsap_json = json.dumps(gsap_source)

    boot = r"""(() => {
      'use strict';
      const win = window;
      const doc = document;
      const status = () => doc.getElementById('luxe-motion-status');
      const setStatus = (label, mode = 'active') => {
        const node = status();
        if (!node) return;
        node.classList.toggle('is-active', mode === 'active');
        node.classList.toggle('is-fallback', mode !== 'active');
        const textNode = node.querySelector('.luxe-motion-text');
        if (textNode) textNode.textContent = label;
        const nav = doc.querySelector('div[class*="st-key-top_navigation"]');
        if (nav) {
          const active = mode === 'active' && label.includes('MOTION ACTIVE');
          nav.setAttribute('data-luxe-motion-state', active ? 'GSAP ACTIVE' : (label.includes('ACCESSIBLE') ? 'REDUCED MOTION' : 'MOTION FALLBACK'));
        }
      };

      try {
        if (!win.gsap) {
          setStatus('MOTION ENGINE · GSAP MISSING', 'fallback');
          return;
        }
        const gsap = win.gsap;

        const existing = win.__luxeHotelMotionV4;
        if (existing && typeof existing.refresh === 'function') {
          existing.refresh();
          setStatus(`GSAP ${gsap.version} · MOTION ACTIVE`);
          return;
        }
        if (existing) delete win.__luxeHotelMotionV4;

        const reduceMotion = win.matchMedia('(prefers-reduced-motion: reduce)').matches;
        const finePointer = win.matchMedia('(hover: hover) and (pointer: fine)').matches;
        const state = { observer: null, mutationObserver: null, refreshFrame: 0, backTop: null, progress: null };
        win.__luxeHotelMotionV4 = state;

        const style = doc.createElement('style');
        style.id = 'luxe-hotel-motion-v4-style';
        style.textContent = `
          .luxe-back-top {
            position:fixed; right:24px; bottom:82px; z-index:100007;
            display:flex; align-items:center; gap:10px; min-height:48px; padding:12px 17px;
            border:1px solid rgba(255,242,210,.86); border-radius:999px;
            color:#142235; background:linear-gradient(135deg,#F7E4B8,#C99D55);
            box-shadow:0 14px 34px rgba(0,0,0,.36),0 0 25px rgba(216,183,120,.28);
            font:800 11px/1 'DM Sans',sans-serif; letter-spacing:.13em;
            opacity:0; visibility:hidden; pointer-events:none; transform:translateY(14px) scale(.96);
            transition:opacity .25s ease, transform .25s ease, visibility .25s ease, box-shadow .25s ease;
          }
          .luxe-back-top.is-visible { opacity:1; visibility:visible; pointer-events:auto; transform:translateY(0) scale(1); }
          .luxe-back-top:hover { box-shadow:0 18px 42px rgba(0,0,0,.43),0 0 35px rgba(216,183,120,.42); }
          .luxe-cursor-spotlight { position:fixed; inset:0 auto auto 0; width:500px; height:500px; border-radius:50%; pointer-events:none; z-index:99994; opacity:.95; background:radial-gradient(circle,rgba(255,231,177,.20) 0%,rgba(216,183,120,.09) 30%,rgba(216,183,120,0) 72%); mix-blend-mode:screen; transform:translate3d(-1000px,-1000px,0); }
          .luxe-cursor-ring,.luxe-cursor-dot { position:fixed; left:0; top:0; border-radius:50%; pointer-events:none; z-index:100006; opacity:0; transform:translate3d(-1000px,-1000px,0); }
          .luxe-cursor-ring { width:34px; height:34px; margin:-17px 0 0 -17px; border:1px solid rgba(255,232,184,.95); background:rgba(216,183,120,.07); box-shadow:0 0 18px rgba(216,183,120,.22); }
          .luxe-cursor-ring.is-hover { background:rgba(240,217,167,.18); border-color:#FFF0C9; }
          .luxe-cursor-dot { width:5px; height:5px; margin:-2.5px 0 0 -2.5px; background:#FFF0C9; box-shadow:0 0 12px rgba(255,240,201,.9); }
          html.luxe-custom-cursor-on, html.luxe-custom-cursor-on body, html.luxe-custom-cursor-on body * { cursor:none !important; }
          html.luxe-custom-cursor-on input, html.luxe-custom-cursor-on textarea, html.luxe-custom-cursor-on [contenteditable="true"] { cursor:text !important; }
          body.luxe-cursor-over-text .luxe-cursor-ring, body.luxe-cursor-over-text .luxe-cursor-dot { opacity:0 !important; }
          .luxe-magnetic { will-change:transform; }
          @media(max-width:760px) { .luxe-back-top { right:14px; bottom:72px; padding:11px 14px; } }
          @media(prefers-reduced-motion:reduce) { .luxe-back-top { transition:none !important; } }
        `;
        if (!doc.getElementById(style.id)) doc.head.appendChild(style);

        // Scroll progress is a subtle but always-visible confirmation that GSAP is alive.
        if (!doc.querySelector('.luxe-scroll-progress')) {
          const bar = doc.createElement('div');
          bar.className = 'luxe-scroll-progress';
          bar.setAttribute('aria-hidden', 'true');
          bar.innerHTML = '<div class="luxe-scroll-progress-fill"></div>';
          doc.body.appendChild(bar);
          state.progress = bar.querySelector('.luxe-scroll-progress-fill');
        } else {
          state.progress = doc.querySelector('.luxe-scroll-progress-fill');
        }


        // Back-to-top control.
        if (!doc.querySelector('.luxe-back-top')) {
          const button = doc.createElement('button');
          button.className = 'luxe-back-top';
          button.type = 'button';
          button.setAttribute('aria-label', 'Kembali ke bagian paling atas');
          button.innerHTML = '<span aria-hidden="true" style="font-size:18px">↑</span><span>KEMBALI KE ATAS</span>';
          button.addEventListener('click', () => {
            // Animate a numeric proxy with GSAP. This avoids scroll-position restoration
            // side effects from layout observers during Streamlit rerenders.
            const startY = scrollY();
            if (reduceMotion || startY < 2) {
              win.scrollTo(0, 0);
              if (doc.scrollingElement) doc.scrollingElement.scrollTop = 0;
              return;
            }
            const scrollState = { y: startY };
            gsap.killTweensOf(scrollState);
            gsap.to(scrollState, {
              y: 0, duration: 0.78, ease: 'power3.inOut', overwrite: true,
              onUpdate: () => win.scrollTo(0, Math.max(0, scrollState.y)),
              onComplete: () => {
                win.scrollTo(0, 0);
                if (doc.scrollingElement) doc.scrollingElement.scrollTop = 0;
                if (doc.documentElement) doc.documentElement.scrollTop = 0;
                updateScroll();
              }
            });
          });
          doc.body.appendChild(button);
          state.backTop = button;
        } else {
          state.backTop = doc.querySelector('.luxe-back-top');
        }

        const scrollY = () => win.scrollY || doc.documentElement.scrollTop || doc.body.scrollTop || 0;
        const updateScroll = () => {
          const y = scrollY();
          if (state.backTop) state.backTop.classList.toggle('is-visible', y > 420);
          if (state.progress) {
            const maxScroll = Math.max(1, doc.documentElement.scrollHeight - win.innerHeight);
            gsap.set(state.progress, { scaleX: Math.min(1, Math.max(0, y / maxScroll)) });
          }
        };
        win.addEventListener('scroll', updateScroll, { passive: true });
        updateScroll();

        // In-page links and browser scrolling stay native and accessible.
        doc.addEventListener('click', event => {
          const link = event.target && event.target.closest ? event.target.closest('a[href^="#"]') : null;
          if (!link) return;
          const id = link.getAttribute('href').slice(1);
          const target = id ? doc.getElementById(id) : null;
          if (target) {
            event.preventDefault();
            target.scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block: 'start' });
          }
        });

        let revealCounter = 0;
        const revealSelector = [
          '.hotel-hero', '[data-testid="stMetric"]', '.insight-card', '.filter-summary',
          'div[data-testid="stPlotlyChart"]', '[data-testid="stDataFrame"]',
          'div[data-testid="stVerticalBlockBorderWrapper"]'
        ].join(',');
        const cardSelector = '[data-testid="stMetric"], .insight-card';
        const magnetSelector = 'div[data-testid="stButton"] button, div[data-testid="stDownloadButton"] button, div[data-testid="stFormSubmitButton"] button';

        function bindReveal() {
          doc.querySelectorAll(revealSelector).forEach(el => {
            if (el.dataset.luxeRevealBound === '1') return;
            el.dataset.luxeRevealBound = '1';
            if (reduceMotion || !('IntersectionObserver' in win)) return;
            const observer = new win.IntersectionObserver(entries => {
              entries.forEach(entry => {
                if (!entry.isIntersecting) return;
                const node = entry.target;
                observer.unobserve(node);
                const delay = Math.min(revealCounter++ % 6, 5) * 0.045;
                gsap.fromTo(node,
                  { autoAlpha: 0, y: 18, scale: 0.992 },
                  { autoAlpha: 1, y: 0, scale: 1, duration: 0.62, delay, ease: 'power3.out', clearProps: 'willChange' }
                );
              });
            }, { threshold: 0.08, rootMargin: '0px 0px -36px 0px' });
            observer.observe(el);
          });
        }

        function bindCards() {
          if (!finePointer || reduceMotion) return;
          doc.querySelectorAll(cardSelector).forEach(el => {
            if (el.dataset.luxeCardBound === '1') return;
            el.dataset.luxeCardBound = '1';
            el.classList.add('luxe-tilt');
            gsap.set(el, { transformPerspective: 1000, transformOrigin: 'center center' });
            const tiltX = gsap.quickTo(el, 'rotationX', { duration: 0.42, ease: 'power3.out' });
            const tiltY = gsap.quickTo(el, 'rotationY', { duration: 0.42, ease: 'power3.out' });
            const lift = gsap.quickTo(el, 'y', { duration: 0.36, ease: 'power3.out' });
            el.addEventListener('pointermove', event => {
              if (event.pointerType === 'touch') return;
              const rect = el.getBoundingClientRect();
              const px = Math.max(0, Math.min(1, (event.clientX - rect.left) / Math.max(rect.width, 1)));
              const py = Math.max(0, Math.min(1, (event.clientY - rect.top) / Math.max(rect.height, 1)));
              tiltX((0.5 - py) * 8);
              tiltY((px - 0.5) * 8);
              lift(-4);
            }, { passive: true });
            el.addEventListener('pointerleave', () => {
              gsap.to(el, { rotationX: 0, rotationY: 0, y: 0, duration: 0.72, ease: 'elastic.out(1,0.52)', overwrite: 'auto' });
            });
          });
        }

        function bindMagnetic() {
          if (!finePointer || reduceMotion) return;
          doc.querySelectorAll(magnetSelector).forEach(el => {
            if (el.dataset.luxeMagneticBound === '1') return;
            el.dataset.luxeMagneticBound = '1';
            el.classList.add('luxe-magnetic');
            const xTo = gsap.quickTo(el, 'x', { duration: 0.34, ease: 'power3.out' });
            const yTo = gsap.quickTo(el, 'y', { duration: 0.34, ease: 'power3.out' });
            el.addEventListener('pointerenter', () => gsap.to(el, { scale: 1.025, duration: 0.22, ease: 'power2.out', overwrite: 'auto' }));
            el.addEventListener('pointermove', event => {
              if (event.pointerType === 'touch') return;
              const rect = el.getBoundingClientRect();
              const dx = event.clientX - (rect.left + rect.width / 2);
              const dy = event.clientY - (rect.top + rect.height / 2);
              xTo(Math.max(-9, Math.min(9, dx * 0.22)));
              yTo(Math.max(-7, Math.min(7, dy * 0.24)));
            }, { passive: true });
            el.addEventListener('pointerleave', () => {
              xTo(0); yTo(0);
              gsap.to(el, { scale: 1, duration: 0.42, ease: 'elastic.out(1,0.5)', overwrite: 'auto' });
            });
          });
        }

        function bindHoverFeedback() {
          if (!finePointer || reduceMotion) return;
          doc.querySelectorAll('div[data-testid="stButton"] button, div[data-testid="stDownloadButton"] button, div[data-testid="stRadio"] label, div[data-baseweb="select"] > div').forEach(el => {
            if (el.dataset.luxeHoverBound === '1' || el.classList.contains('luxe-magnetic')) return;
            el.dataset.luxeHoverBound = '1';
            el.addEventListener('pointerenter', () => {
              el.style.borderColor = 'rgba(255,235,190,.92)';
              el.style.boxShadow = '0 10px 28px rgba(216,183,120,.20)';
            });
            el.addEventListener('pointerleave', () => {
              el.style.borderColor = '';
              el.style.boxShadow = '';
            });
          });
        }

        // Spotlight + custom cursor are restricted to precision-pointer desktops.
        if (finePointer && !reduceMotion && !doc.querySelector('.luxe-cursor-spotlight')) {
          const spotlight = doc.createElement('div');
          spotlight.className = 'luxe-cursor-spotlight';
          spotlight.setAttribute('aria-hidden', 'true');
          const ring = doc.createElement('div');
          ring.className = 'luxe-cursor-ring';
          ring.setAttribute('aria-hidden', 'true');
          const dot = doc.createElement('div');
          dot.className = 'luxe-cursor-dot';
          dot.setAttribute('aria-hidden', 'true');
          doc.body.append(spotlight, ring, dot);
          doc.documentElement.classList.add('luxe-custom-cursor-on');

          const spotX = gsap.quickTo(spotlight, 'x', { duration: 0.55, ease: 'power3.out' });
          const spotY = gsap.quickTo(spotlight, 'y', { duration: 0.55, ease: 'power3.out' });
          const ringX = gsap.quickTo(ring, 'x', { duration: 0.18, ease: 'power3.out' });
          const ringY = gsap.quickTo(ring, 'y', { duration: 0.18, ease: 'power3.out' });
          const dotX = gsap.quickTo(dot, 'x', { duration: 0.08, ease: 'power2.out' });
          const dotY = gsap.quickTo(dot, 'y', { duration: 0.08, ease: 'power2.out' });
          doc.addEventListener('pointermove', event => {
            if (event.pointerType === 'touch') return;
            spotX(event.clientX - 250); spotY(event.clientY - 250);
            ringX(event.clientX); ringY(event.clientY);
            dotX(event.clientX); dotY(event.clientY);
            gsap.to([ring, dot], { opacity: 1, duration: 0.12, overwrite: 'auto' });
            const target = event.target;
            const textField = target && target.closest && target.closest('input,textarea,[contenteditable="true"]');
            const interactive = target && target.closest && target.closest('button,a,[role="button"],[data-baseweb="select"]');
            doc.body.classList.toggle('luxe-cursor-over-text', Boolean(textField));
            ring.classList.toggle('is-hover', Boolean(interactive));
            gsap.to(ring, { scale: interactive ? 1.35 : 1, duration: 0.18, ease: 'power2.out', overwrite: 'auto' });
          }, { passive: true });
          doc.addEventListener('pointerleave', () => gsap.to([ring, dot, spotlight], { opacity: 0, duration: 0.18 }));
          doc.addEventListener('pointerenter', () => gsap.to(spotlight, { opacity: 0.95, duration: 0.2 }));
        }

        state.refresh = () => {
          bindReveal();
          bindCards();
          bindMagnetic();
          bindHoverFeedback();
          updateScroll();
        };
        state.refresh();

        // Streamlit rerenders portions of the page during every widget interaction.
        // Re-bind only new nodes; data attributes prevent duplicate event handlers.
        state.mutationObserver = new win.MutationObserver(() => {
          if (state.refreshFrame) return;
          state.refreshFrame = win.requestAnimationFrame(() => {
            state.refreshFrame = 0;
            state.refresh();
          });
        });
        state.mutationObserver.observe(doc.body, { childList: true, subtree: true });

        // Intro animation for the hero and subtle progress-aware nav state.
        const hero = doc.querySelector('.hotel-hero');
        if (hero && !reduceMotion && !hero.dataset.luxeIntroPlayed) {
          hero.dataset.luxeIntroPlayed = '1';
          gsap.fromTo(hero, { autoAlpha: 0, y: 22 }, { autoAlpha: 1, y: 0, duration: 0.8, ease: 'power3.out', delay: 0.08 });
        }

        setStatus(reduceMotion ? `GSAP ${gsap.version} · REDUCED MOTION` : `GSAP ${gsap.version} · MOTION ACTIVE`);
        if (reduceMotion) setStatus(`GSAP ${gsap.version} · ACCESSIBLE MODE`, 'fallback');
      } catch (error) {
        console.error('[LUXE motion engine]', error);
        setStatus('MOTION · ERROR (CHECK CONSOLE)', 'fallback');
      }
    })();"""

    loader = f"""<script>
    (() => {{
      const doc = document;
      const addVendor = (id, code) => {{
        if (doc.getElementById(id)) return;
        const script = doc.createElement('script');
        script.id = id;
        script.textContent = code;
        doc.head.appendChild(script);
      }};
      addVendor('luxe-gsap-core-3151', {gsap_json});
    }})();
    </script>
    <script>{boot}</script>"""
    st.html(loader, unsafe_allow_javascript=True)


# -----------------------------------------------------------------------------
# Data and model loading
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Memuat data reservasi hotel...")
def load_data(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"File data tidak ditemukan: {path.name}")
    data = pd.read_csv(path)
    if "booking_status" not in data.columns:
        raise ValueError("Kolom booking_status tidak ditemukan pada dataset.")
    data = data.copy()
    data["Status"] = data["booking_status"].astype(str)
    data["arrival_period"] = pd.to_datetime(
        dict(year=data["arrival_year"], month=data["arrival_month"], day=data["arrival_date"]),
        errors="coerce",
    )
    data["arrival_month_name"] = data["arrival_month"].map(
        {i + 1: name for i, name in enumerate(MONTH_NAMES)}
    )
    return data


@st.cache_resource(show_spinner="Memuat model prediksi...")
def load_artifact(path_string: str) -> dict[str, Any]:
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {path.name}")
    # Model artifact was trained/saved with scikit-learn 1.9.1; requirements pin this version.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "model" not in artifact or "features" not in artifact:
        raise ValueError("Struktur model.joblib tidak sesuai dengan aplikasi.")
    return artifact


@st.cache_data(show_spinner=False)
def load_results(path_string: str) -> dict[str, Any]:
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"File evaluasi tidak ditemukan: {path.name}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def require_files() -> None:
    missing = [p.name for p in [DATA_PATH, MODEL_PATH, RESULTS_PATH] if not p.exists()]
    if missing:
        st.error("File pendukung belum lengkap: " + ", ".join(missing))
        st.info("Pastikan app.py, hotel_clean.csv, model.joblib, dan results.json berada dalam satu folder.")
        st.stop()


require_files()
apply_theme()

try:
    df = load_data(str(DATA_PATH))
    artifact = load_artifact(str(MODEL_PATH))
    results = load_results(str(RESULTS_PATH))
except Exception as exc:
    st.error(f"Aplikasi tidak dapat memuat file pendukung: {exc}")
    st.info("Periksa kembali file proyek dan versi library pada requirements.txt.")
    st.stop()

required_data_cols = set(artifact["features"])
missing_model_cols = sorted(required_data_cols - set(df.columns))
if missing_model_cols:
    st.error("Dataset tidak memiliki seluruh fitur model: " + ", ".join(missing_model_cols))
    st.stop()


# -----------------------------------------------------------------------------
# Top navigation and interactive global control deck
# -----------------------------------------------------------------------------
PAGES = [
    "Overview",
    "Booking Insights",
    "Model Performance",
    "Prediction Center",
    "Data Explorer",
    "About Project",
]

st.markdown(
    f"""
    <div class="brandbar">
        <div>
            <div class="brand-name">LUXE HOTEL</div>
            <div class="brand-sub">Reservation Intelligence · Hospitality Analytics</div>
        </div>
        <div class="brand-status">● &nbsp; ANALYTICS WORKSPACE &nbsp;·&nbsp; DATA MINING 2026 &nbsp; <span id="luxe-motion-status" class="luxe-motion-status is-fallback"><span class="luxe-motion-dot"></span><span class="luxe-motion-text">MOTION ENGINE · LOADING</span></span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

selected_page = st.radio(
    "Main navigation",
    PAGES,
    horizontal=True,
    key="top_navigation",
    label_visibility="collapsed",
)

years_available = sorted(int(v) for v in df["arrival_year"].dropna().unique())
segments_available = sorted(df["market_segment_type"].dropna().astype(str).unique())
statuses_available = [s for s in ["Not_Canceled", "Canceled"] if s in set(df["Status"].unique())]
lead_max = int(df["lead_time"].max())
quick_views = [
    "Custom",
    "Canceled bookings",
    "Confirmed bookings",
    "Online bookings",
    "Long lead time · 90+ days",
]

# Seed widget state once so the reset action can restore the complete dataset cleanly.
_initial_filter_state = {
    "quick_view": "Custom",
    "filter_years": years_available,
    "filter_segments": segments_available,
    "filter_status": statuses_available,
    "filter_lead_time": (0, lead_max),
}
for _state_key, _state_value in _initial_filter_state.items():
    if _state_key not in st.session_state:
        st.session_state[_state_key] = _state_value


def reset_global_filters() -> None:
    """Reset every top-level filter to the full dataset."""
    st.session_state["quick_view"] = "Custom"
    st.session_state["filter_years"] = years_available
    st.session_state["filter_segments"] = segments_available
    st.session_state["filter_status"] = statuses_available
    st.session_state["filter_lead_time"] = (0, lead_max)


with st.container(border=True):
    st.markdown('<div class="control-deck-title">Interactive control deck</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="control-deck-copy">Atur tampilan dashboard dari sini. Semua grafik dan ringkasan eksplorasi akan mengikuti filter aktif.</div>',
        unsafe_allow_html=True,
    )
    f1, f2, f3, f4 = st.columns([1.05, 1.05, 1.35, 1.05])
    with f1:
        quick_view = st.selectbox("Quick view", quick_views, key="quick_view")
    with f2:
        selected_years = st.multiselect("Arrival year", years_available, key="filter_years")
    with f3:
        selected_segments = st.multiselect("Market segment", segments_available, key="filter_segments")
    with f4:
        selected_status = st.multiselect("Booking status", statuses_available, key="filter_status")

    f5, f6 = st.columns([3.2, 1])
    with f5:
        selected_lead = st.slider(
            "Lead time range · days",
            min_value=0,
            max_value=lead_max,
            key="filter_lead_time",
        )
    with f6:
        st.markdown('<div style="height:26px"></div>', unsafe_allow_html=True)
        st.button("↺  Reset filters", key="reset_global_filters", on_click=reset_global_filters, width="stretch")

filtered = df[
    df["arrival_year"].isin(selected_years)
    & df["market_segment_type"].isin(selected_segments)
    & df["Status"].isin(selected_status)
    & df["lead_time"].between(selected_lead[0], selected_lead[1])
].copy()

# Quick views add a useful shortcut while respecting the year, segment, status and lead-time filters above.
if quick_view == "Canceled bookings":
    filtered = filtered[filtered["Status"] == "Canceled"].copy()
elif quick_view == "Confirmed bookings":
    filtered = filtered[filtered["Status"] == "Not_Canceled"].copy()
elif quick_view == "Online bookings":
    filtered = filtered[filtered["market_segment_type"].astype(str).str.casefold() == "online"].copy()
elif quick_view == "Long lead time · 90+ days":
    filtered = filtered[filtered["lead_time"] >= 90].copy()

summary_cols = st.columns([1.15, 1.15, 2.7, 1.2])
summary_cols[0].markdown(f'<div class="filter-summary"><span>Matching rows</span><strong>{len(filtered):,}</strong></div>', unsafe_allow_html=True)
summary_cols[1].markdown(f'<div class="filter-summary"><span>Dataset coverage</span><strong>{len(filtered) / max(len(df), 1):.1%}</strong></div>', unsafe_allow_html=True)
summary_cols[2].markdown(
    f'<div class="filter-summary"><span>Active view</span><strong>{quick_view}</strong><span> · {len(selected_years)} year(s) · {len(selected_segments)} segment(s)</span></div>',
    unsafe_allow_html=True,
)
summary_cols[3].download_button(
    "↓ Export view",
    filtered.to_csv(index=False).encode("utf-8"),
    file_name="hotel_reservations_current_view.csv",
    mime="text/csv",
    width="stretch",
)

if filtered.empty and selected_page not in ["Model Performance", "Prediction Center", "About Project"]:
    st.warning("Tidak ada reservasi yang sesuai. Ubah Quick view atau filter pada Control Deck di bagian atas.")
    st.stop()


# -----------------------------------------------------------------------------
# Page: Overview
# -----------------------------------------------------------------------------
if selected_page == "Overview":
    hero(
        "HOSPITALITY ANALYTICS · EXECUTIVE VIEW",
        "Understand every stay. Anticipate every cancellation.",
        "Pusat kendali analitik reservasi hotel untuk memantau tren booking, memahami perilaku tamu, dan membaca potensi pembatalan berdasarkan data reservasi.",
        ["LIVE DATA FILTERS", "CANCELLATION INTELLIGENCE", "RANDOM FOREST MODEL"],
    )

    total_bookings = len(filtered)
    canceled_count = int((filtered["Status"] == "Canceled").sum())
    retained_count = int((filtered["Status"] == "Not_Canceled").sum())
    cancel_rate = canceled_count / total_bookings if total_bookings else 0
    avg_lead = filtered["lead_time"].mean() if total_bookings else 0
    avg_price = filtered["avg_price_per_room"].mean() if total_bookings else 0
    avg_nights = filtered["total_nights"].mean() if total_bookings else 0

    k = st.columns(4)
    k[0].metric("Total reservations", f"{total_bookings:,}", help="Jumlah reservasi setelah filter pada Control Deck di bagian atas.")
    k[1].metric("Cancellation rate", f"{cancel_rate:.1%}", f"{canceled_count:,} canceled")
    k[2].metric("Average lead time", f"{avg_lead:.0f} days")
    k[3].metric("Average room price", f"{avg_price:,.2f}")
    if style_metric_cards is not None:
        try:
            style_metric_cards(background_color="#142538", border_left_color=GOLD, border_color="#46576A", box_shadow=True)
        except Exception:
            pass

    st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)
    section_heading("THE BIG PICTURE", "Reservation pulse", "Snapshot performa reservasi berdasarkan filter interaktif yang sedang aktif.")
    left, right = st.columns([1.65, 1])
    with left:
        monthly = (
            filtered.dropna(subset=["arrival_period"])
            .groupby(filtered.dropna(subset=["arrival_period"])["arrival_period"].dt.to_period("M"))
            .agg(bookings=("Status", "size"), canceled=("Status", lambda s: (s == "Canceled").sum()))
            .reset_index()
        )
        if not monthly.empty:
            monthly["period"] = monthly["arrival_period"].astype(str)
            monthly["cancel_rate"] = monthly["canceled"] / monthly["bookings"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=monthly["period"], y=monthly["bookings"], name="Total bookings", mode="lines+markers", line={"color": BLUE, "width": 2.5}, yaxis="y1"))
            fig.add_trace(go.Scatter(x=monthly["period"], y=monthly["cancel_rate"], name="Cancellation rate", mode="lines+markers", line={"color": GOLD, "width": 2.5}, yaxis="y2"))
            fig.update_layout(title="Booking volume & cancellation trend", yaxis={"title": "Bookings", "gridcolor": "rgba(255,255,255,.08)"}, yaxis2={"title": "Cancellation rate", "overlaying": "y", "side": "right", "tickformat": ".0%", "showgrid": False}, legend={"orientation": "h", "y": 1.12})
            chart(fig, 390)
        else:
            st.info("Tanggal kedatangan tidak tersedia untuk filter ini.")
    with right:
        status_data = pd.DataFrame({"Status": ["Not canceled", "Canceled"], "Reservations": [retained_count, canceled_count]})
        fig = px.pie(status_data, names="Status", values="Reservations", hole=.70, color="Status", color_discrete_map={"Canceled": RED, "Not canceled": TEAL}, title="Reservation status mix")
        fig.update_traces(textposition="outside", textinfo="percent+label", marker={"line": {"color": "#102030", "width": 3}})
        fig.update_layout(showlegend=False)
        chart(fig, 390)

    c1, c2 = st.columns(2)
    with c1:
        seg = filtered.groupby("market_segment_type").agg(bookings=("Status", "size"), canceled=("Status", lambda s: (s == "Canceled").sum())).reset_index()
        seg["cancel_rate"] = seg["canceled"] / seg["bookings"]
        fig = px.bar(seg.sort_values("cancel_rate"), x="cancel_rate", y="market_segment_type", orientation="h", text=seg.sort_values("cancel_rate")["cancel_rate"].map(lambda x: f"{x:.1%}"), title="Cancellation rate by market segment", color="cancel_rate", color_continuous_scale=["#3D8E8A", "#D8B778", "#D87972"], labels={"cancel_rate": "Cancellation rate", "market_segment_type": "Market segment"})
        fig.update_xaxes(tickformat=".0%")
        fig.update_coloraxes(showscale=False)
        chart(fig, 330)
    with c2:
        lead_data = filtered.groupby("Status")["lead_time"].median().rename(index={"Canceled": "Canceled", "Not_Canceled": "Not canceled"}).reset_index()
        fig = px.bar(lead_data, x="Status", y="lead_time", color="Status", color_discrete_map={"Canceled": RED, "Not canceled": TEAL}, text_auto=".0f", title="Median lead time by booking status", labels={"lead_time": "Median lead time (days)", "Status": "Booking status"})
        fig.update_layout(showlegend=False)
        chart(fig, 330)

    st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)
    section_heading("QUICK READ", "What stands out", "Insight ringkas dihitung langsung dari reservasi yang lolos filter.")
    if not seg.empty:
        highest_seg = seg.sort_values("cancel_rate", ascending=False).iloc[0]
        high_lead = filtered.loc[filtered["Status"] == "Canceled", "lead_time"].median()
        low_lead = filtered.loc[filtered["Status"] == "Not_Canceled", "lead_time"].median()
        ic = st.columns(3)
        with ic[0]: insight_card("Highest cancellation segment", str(highest_seg["market_segment_type"]), f"{highest_seg['cancel_rate']:.1%} cancellation rate across {int(highest_seg['bookings']):,} bookings.")
        with ic[1]: insight_card("Median lead · canceled", f"{high_lead:.0f} days" if pd.notna(high_lead) else "N/A", "Median time between reservation creation and arrival for canceled bookings.")
        with ic[2]: insight_card("Average stay length", f"{avg_nights:.1f} nights", "Average combined weekend and weekday nights in the filtered data.")


# -----------------------------------------------------------------------------
# Page: Booking insights
# -----------------------------------------------------------------------------
elif selected_page == "Booking Insights":
    hero(
        "GUEST & BOOKING BEHAVIOR",
        "Explore what shapes a hotel reservation.",
        "Bedah pola tamu, tipe kamar, paket makan, harga, dan karakter reservasi untuk memahami kelompok booking dengan tingkat pembatalan berbeda.",
        ["SEGMENT ANALYSIS", "ROOM MIX", "GUEST BEHAVIOR"],
    )
    section_heading("SEGMENT DEEP DIVE", "Cancellation patterns", "Pilih dimensi reservasi untuk membandingkan tingkat pembatalan.")
    dim = st.selectbox("Break down cancellation by", ["room_type_reserved", "type_of_meal_plan", "market_segment_type", "no_of_special_requests", "repeated_guest", "required_car_parking_space"], format_func=lambda x: {
        "room_type_reserved": "Room type", "type_of_meal_plan": "Meal plan", "market_segment_type": "Market segment", "no_of_special_requests": "Special requests", "repeated_guest": "Repeat guest", "required_car_parking_space": "Parking required"}[x])
    breakdown = filtered.groupby(dim, dropna=False).agg(bookings=("Status", "size"), canceled=("Status", lambda s: (s == "Canceled").sum()), avg_price=("avg_price_per_room", "mean")).reset_index()
    breakdown["cancel_rate"] = breakdown["canceled"] / breakdown["bookings"]
    breakdown["dimension"] = breakdown[dim].astype(str)
    col1, col2 = st.columns([1.25, 1])
    with col1:
        fig = px.bar(breakdown.sort_values("cancel_rate"), x="cancel_rate", y="dimension", orientation="h", color="cancel_rate", color_continuous_scale=["#397D78", "#D8B778", "#D87972"], text=breakdown.sort_values("cancel_rate")["cancel_rate"].map(lambda x: f"{x:.1%}"), title="Cancellation rate by selected dimension", labels={"cancel_rate": "Cancellation rate", "dimension": "Category"})
        fig.update_xaxes(tickformat=".0%")
        fig.update_coloraxes(showscale=False)
        chart(fig, 390)
    with col2:
        fig = px.bar(breakdown.sort_values("bookings", ascending=False), x="dimension", y="bookings", color="avg_price", color_continuous_scale="Agsunset", title="Booking volume & average room price", labels={"dimension": "Category", "bookings": "Bookings", "avg_price": "Average room price"})
        fig.update_layout(xaxis_tickangle=-25)
        chart(fig, 390)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(filtered, x="Status", y="avg_price_per_room", color="Status", color_discrete_map=STATUS_COLORS, points="outliers", title="Room price distribution by status", labels={"avg_price_per_room": "Average price per room", "Status": "Booking status"})
        chart(fig, 350)
    with c2:
        fig = px.histogram(filtered, x="lead_time", color="Status", barmode="overlay", opacity=.63, nbins=45, color_discrete_map=STATUS_COLORS, marginal="box", title="Lead-time distribution", labels={"lead_time": "Lead time (days)"})
        chart(fig, 350)

    st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)
    section_heading("SEASONALITY", "Arrival calendar", "Tingkat pembatalan berdasarkan bulan kedatangan dan segmen pasar.")
    heat = filtered.pivot_table(index="arrival_month", columns="market_segment_type", values="Status", aggfunc=lambda x: (x == "Canceled").mean())
    if not heat.empty:
        heat.index = [MONTH_NAMES[int(i) - 1] for i in heat.index]
        fig = px.imshow(heat, text_auto=".0%", aspect="auto", color_continuous_scale=["#286F70", "#D8B778", "#C96863"], labels={"color": "Cancellation rate", "x": "Market segment", "y": "Arrival month"}, title="Cancellation rate heatmap · month × segment")
        chart(fig, 420)

    st.dataframe(
        breakdown[["dimension", "bookings", "canceled", "cancel_rate", "avg_price"]].rename(columns={"dimension": "Category", "bookings": "Bookings", "canceled": "Canceled", "cancel_rate": "Cancellation rate", "avg_price": "Average room price"}).style.format({"Cancellation rate": "{:.1%}", "Average room price": "{:,.2f}"}),
        width="stretch",
        hide_index=True,
    )


# -----------------------------------------------------------------------------
# Page: Model performance
# -----------------------------------------------------------------------------
elif selected_page == "Model Performance":
    hero(
        "PREDICTIVE MODEL LAB",
        "Measure the signal behind the prediction.",
        "Bandingkan performa Logistic Regression, Random Forest, dan XGBoost berdasarkan hasil evaluasi yang telah disimpan pada proyek.",
        ["HOLD-OUT TEST 20%", "STRATIFIED SPLIT", "3-FOLD TUNING"],
    )
    models = results.get("models", {})
    if not models:
        st.warning("Informasi evaluasi model tidak tersedia di results.json.")
    else:
        metric_rows = []
        for model_name, m in models.items():
            metric_rows.append({
                "Model": model_name,
                "Accuracy": m.get("accuracy", np.nan),
                "Precision": m.get("precision", np.nan),
                "Recall": m.get("recall", np.nan),
                "F1-score": m.get("f1", np.nan),
                "ROC-AUC": m.get("auc", np.nan),
                "MCC": m.get("mcc", np.nan),
                "CV F1 (tuned)": m.get("cv_f1_tuned", np.nan),
            })
        metrics = pd.DataFrame(metric_rows).sort_values("F1-score", ascending=False)
        best_name = results.get("best_model", metrics.iloc[0]["Model"])
        best = models.get(best_name, {})
        best_cols = st.columns(4)
        best_cols[0].metric("Selected model", best_name)
        best_cols[1].metric("Test F1-score", f"{best.get('f1', 0):.3f}")
        best_cols[2].metric("ROC-AUC", f"{best.get('auc', 0):.3f}")
        best_cols[3].metric("Accuracy", f"{best.get('accuracy', 0):.1%}")
        if style_metric_cards is not None:
            try:
                style_metric_cards(background_color="#142538", border_left_color=GOLD, border_color="#46576A", box_shadow=True)
            except Exception:
                pass

        left, right = st.columns([1.1, 1])
        with left:
            fig = px.bar(metrics.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"], var_name="Metric", value_name="Score"), x="Metric", y="Score", color="Model", barmode="group", color_discrete_sequence=[GOLD, TEAL, BLUE], title="Model comparison across evaluation metrics")
            fig.update_yaxes(range=[0, 1], tickformat=".0%")
            chart(fig, 390)
        with right:
            cm = np.asarray(best.get("cm", [[0, 0], [0, 0]]), dtype=int)
            fig = px.imshow(cm, text_auto=True, aspect="auto", color_continuous_scale=[[0, "#172C40"], [.5, "#557D83"], [1, "#D8B778"]], labels={"x": "Predicted class", "y": "Actual class", "color": "Bookings"}, x=["Not canceled", "Canceled"], y=["Not canceled", "Canceled"], title=f"Confusion matrix · {best_name}")
            chart(fig, 390)
        st.dataframe(metrics.set_index("Model").style.format("{:.4f}"), width="stretch")

        col1, col2 = st.columns(2)
        with col1:
            importance = pd.Series(results.get("best_importance", {}), dtype=float).sort_values().tail(12)
            if not importance.empty:
                fig = px.bar(importance, x=importance.values, y=importance.index, orientation="h", color=importance.values, color_continuous_scale="Agsunset", title="Top feature importance · selected model", labels={"x": "Importance", "y": "Feature"})
                fig.update_coloraxes(showscale=False)
                chart(fig, 430)
        with col2:
            threshold_data = pd.DataFrame(results.get("threshold", []))
            if not threshold_data.empty:
                threshold_long = threshold_data.melt(id_vars="t", var_name="Metric", value_name="Score")
                fig = px.line(threshold_long, x="t", y="Score", color="Metric", markers=True, color_discrete_sequence=[GOLD, TEAL, BLUE], title="Precision–recall–F1 trade-off by threshold", labels={"t": "Classification threshold", "Score": "Metric score"})
                fig.update_yaxes(range=[0, 1], tickformat=".0%")
                chart(fig, 430)

        st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)
        section_heading("THRESHOLD EXPLORER", "Choose the operating point", "Ambang mengubah keseimbangan precision dan recall. Nilai di bawah diambil dari tabel evaluasi tersimpan.")
        threshold_data = pd.DataFrame(results.get("threshold", []))
        if not threshold_data.empty:
            available_thresholds = threshold_data["t"].astype(float).tolist()
            chosen_t = st.select_slider("Classification threshold", options=available_thresholds, value=min(available_thresholds, key=lambda x: abs(x - 0.5)), format_func=lambda x: f"{x:.2f}")
            chosen_row = threshold_data.loc[(threshold_data["t"].astype(float) - chosen_t).abs().idxmin()]
            c = st.columns(3)
            c[0].metric("Precision", f"{chosen_row['precision']:.1%}")
            c[1].metric("Recall", f"{chosen_row['recall']:.1%}")
            c[2].metric("F1-score", f"{chosen_row['f1']:.1%}")
            st.caption("Nilai threshold explorer merupakan hasil evaluasi yang tersimpan, bukan pengujian ulang pada data baru.")
        st.info("Catatan evaluasi: metrik di halaman ini menampilkan hasil yang tersimpan di results.json. Hasil tidak dihitung ulang dari filter dashboard.")


# -----------------------------------------------------------------------------
# Prediction helpers and page
# -----------------------------------------------------------------------------
def make_prediction_row(values: dict[str, Any], features: list[str]) -> pd.DataFrame:
    row = pd.DataFrame([values])
    missing = [col for col in features if col not in row.columns]
    if missing:
        raise ValueError("Fitur prediksi belum lengkap: " + ", ".join(missing))
    return row.loc[:, features]


def cancellation_probability(model: Any, x: pd.DataFrame) -> float:
    probabilities = model.predict_proba(x)
    # The original application interprets probability column 1 as Canceled.
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("Model tidak menghasilkan probabilitas untuk dua kelas.")
    return float(probabilities[0, 1])


def complete_bulk_features(uploaded: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, list[str]]:
    data = uploaded.copy()
    if "total_nights" not in data and {"no_of_weekend_nights", "no_of_week_nights"}.issubset(data.columns):
        data["total_nights"] = data["no_of_weekend_nights"] + data["no_of_week_nights"]
    if "total_guests" not in data and {"no_of_adults", "no_of_children"}.issubset(data.columns):
        data["total_guests"] = data["no_of_adults"] + data["no_of_children"]
    if "price_per_person" not in data and {"avg_price_per_room", "total_guests"}.issubset(data.columns):
        data["price_per_person"] = data["avg_price_per_room"] / data["total_guests"].clip(lower=1)
    if "arrival_dow" not in data and {"arrival_year", "arrival_month", "arrival_date"}.issubset(data.columns):
        dt = pd.to_datetime(
            dict(year=data["arrival_year"], month=data["arrival_month"], day=data["arrival_date"]),
            errors="coerce",
        )
        data["arrival_dow"] = dt.dt.weekday
    missing_cols = [col for col in features if col not in data.columns]
    if missing_cols:
        return data, missing_cols
    x = data.loc[:, features].copy()
    return x, []


if selected_page == "Prediction Center":
    hero(
        "DECISION SUPPORT STUDIO",
        "Spot booking risk before arrival.",
        "Jalankan simulasi satu reservasi atau unggah beberapa reservasi sekaligus. Sistem menggunakan model Random Forest yang sudah dilatih pada pipeline proyek ini.",
        ["SINGLE BOOKING", "BATCH SCORING", "RISK THRESHOLD"],
    )
    single_tab, batch_tab = st.tabs(["Single reservation", "Bulk prediction (CSV)"])

    with single_tab:
        section_heading("SINGLE BOOKING SIMULATOR", "Reservation details", "Isi informasi reservasi untuk menghitung probabilitas pembatalan.")
        years = sorted(int(v) for v in df["arrival_year"].dropna().unique())
        min_arrival = df["arrival_period"].dropna().min().date()
        max_arrival = df["arrival_period"].dropna().max().date()
        default_arrival = date(2018, 7, 15) if min_arrival <= date(2018, 7, 15) <= max_arrival else min_arrival
        with st.form("single_prediction_form"):
            st.markdown("**01 · Guest & stay**")
            p1, p2, p3 = st.columns(3)
            adults = p1.number_input("Adults", min_value=0, max_value=4, value=2, step=1)
            children = p1.number_input("Children", min_value=0, max_value=10, value=0, step=1)
            weekend_nights = p2.number_input("Weekend nights", min_value=0, max_value=7, value=1, step=1)
            week_nights = p2.number_input("Weekday nights", min_value=0, max_value=17, value=2, step=1)
            lead = p3.number_input("Lead time (days)", min_value=0, max_value=max(450, lead_max), value=60, step=1)
            arrival = p3.date_input("Arrival date", value=default_arrival, min_value=min_arrival, max_value=max_arrival)

            st.markdown("<div class='gold-divider'></div>", unsafe_allow_html=True)
            st.markdown("**02 · Booking preference**")
            b1, b2, b3 = st.columns(3)
            meal_options = sorted(df["type_of_meal_plan"].dropna().astype(str).unique())
            room_options = sorted(df["room_type_reserved"].dropna().astype(str).unique())
            segment_options = sorted(df["market_segment_type"].dropna().astype(str).unique())
            meal = b1.selectbox("Meal plan", meal_options, index=meal_options.index("Meal Plan 1") if "Meal Plan 1" in meal_options else 0)
            room = b2.selectbox("Room type", room_options, index=room_options.index("Room_Type 1") if "Room_Type 1" in room_options else 0)
            market_segment = b3.selectbox("Market segment", segment_options, index=segment_options.index("Online") if "Online" in segment_options else 0)
            price = b1.number_input("Average price per room", min_value=0.0, max_value=600.0, value=100.0, step=5.0)

            st.markdown("<div class='gold-divider'></div>", unsafe_allow_html=True)
            st.markdown("**03 · Guest history & requests**")
            h1, h2, h3 = st.columns(3)
            parking = h1.checkbox("Parking required")
            repeat_guest = h1.checkbox("Repeated guest")
            previous_cancellations = h2.number_input("Previous cancellations", min_value=0, max_value=15, value=0, step=1)
            previous_not_canceled = h2.number_input("Previous bookings not canceled", min_value=0, max_value=60, value=0, step=1)
            special_requests = h3.number_input("Special requests", min_value=0, max_value=5, value=0, step=1)
            threshold = st.slider("Decision threshold", min_value=0.20, max_value=0.80, value=0.50, step=0.05, help="Jika probabilitas pembatalan sama atau lebih tinggi dari threshold, prediksi dikategorikan sebagai berisiko batal.")
            submitted = st.form_submit_button("Calculate cancellation risk", type="primary", width="stretch")

        if submitted:
            total_guests = int(adults + children)
            row = {
                "no_of_adults": int(adults),
                "no_of_children": int(children),
                "no_of_weekend_nights": int(weekend_nights),
                "no_of_week_nights": int(week_nights),
                "lead_time": int(lead),
                "arrival_year": arrival.year,
                "arrival_month": arrival.month,
                "arrival_date": arrival.day,
                "arrival_dow": arrival.weekday(),
                "no_of_previous_cancellations": int(previous_cancellations),
                "no_of_previous_bookings_not_canceled": int(previous_not_canceled),
                "avg_price_per_room": float(price),
                "no_of_special_requests": int(special_requests),
                "total_nights": int(weekend_nights + week_nights),
                "total_guests": total_guests,
                "price_per_person": float(price) / max(total_guests, 1),
                "required_car_parking_space": int(parking),
                "repeated_guest": int(repeat_guest),
                "type_of_meal_plan": meal,
                "room_type_reserved": room,
                "market_segment_type": market_segment,
            }
            try:
                x = make_prediction_row(row, artifact["features"])
                probability = cancellation_probability(artifact["model"], x)
                not_cancel_probability = 1 - probability
                is_high = probability >= threshold
                result_color = RED if is_high else TEAL
                result_label = "HIGHER CANCELLATION RISK" if is_high else "LOWER CANCELLATION RISK"
                st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)
                section_heading("PREDICTION RESULT", "Risk assessment", "Output probabilitas dari model, bukan kepastian bahwa reservasi akan dibatalkan.")
                r1, r2 = st.columns([1.15, 1])
                with r1:
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=probability * 100,
                        number={"suffix": "%", "font": {"color": CREAM, "size": 42}},
                        title={"text": "Cancellation probability", "font": {"color": MUTED, "size": 14}},
                        gauge={
                            "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": MUTED},
                            "bar": {"color": result_color, "thickness": .28},
                            "bgcolor": "rgba(255,255,255,.05)",
                            "bordercolor": "rgba(216,183,120,.25)",
                            "steps": [{"range": [0, threshold * 100], "color": "rgba(112,196,178,.16)"}, {"range": [threshold * 100, 100], "color": "rgba(228,125,120,.18)"}],
                            "threshold": {"line": {"color": GOLD, "width": 4}, "thickness": .78, "value": threshold * 100},
                        },
                    ))
                    chart(fig, 300)
                with r2:
                    st.markdown(f'<div class="insight-card" style="border-color:{result_color};margin-bottom:12px;"><div class="insight-label">Model decision</div><div class="insight-value" style="color:{result_color};font-size:1.12rem;">{result_label}</div><div class="insight-note">Cancellation probability is {probability:.1%}, compared with the selected decision threshold of {threshold:.0%}.</div></div>', unsafe_allow_html=True)
                    st.metric("Probability · not canceled", f"{not_cancel_probability:.1%}")
                    st.metric("Probability · canceled", f"{probability:.1%}")
                    if is_high:
                        st.warning("Suggested follow-up: lakukan konfirmasi ulang kepada tamu dan pertimbangkan kebijakan deposit sesuai aturan hotel.")
                    else:
                        st.success("Suggested follow-up: lanjutkan proses reservasi standar dan kirim pengingat sebelum kedatangan.")
                with st.expander("Review input features"):
                    st.dataframe(pd.DataFrame([row]).T.rename(columns={0: "Input value"}), width="stretch")
            except Exception as exc:
                st.error(f"Prediksi gagal dijalankan: {exc}")
                st.info("Pastikan versi scikit-learn sesuai dengan requirements.txt (1.9.1), lalu jalankan ulang aplikasi.")

    with batch_tab:
        section_heading("BATCH SCORING", "Score multiple reservations", "Unggah CSV berisi kolom fitur model. Kolom total_nights, total_guests, price_per_person, dan arrival_dow dapat dihitung otomatis jika kolom pembentuknya tersedia.")
        features = artifact["features"]
        template = df.loc[:, features].head(5)
        st.download_button("Download CSV template", template.to_csv(index=False).encode("utf-8"), file_name="hotel_prediction_template.csv", mime="text/csv")
        uploaded = st.file_uploader("Upload reservation CSV", type=["csv"], key="bulk_upload")
        batch_threshold = st.slider("Batch decision threshold", 0.20, 0.80, 0.50, 0.05, key="batch_threshold")
        if uploaded is not None:
            try:
                raw_upload = pd.read_csv(uploaded)
                x_bulk, missing_features = complete_bulk_features(raw_upload, features)
                if missing_features:
                    st.error("Kolom wajib belum tersedia: " + ", ".join(missing_features))
                    st.caption("Gunakan template CSV agar semua nama kolom sesuai dengan model.")
                elif x_bulk.isna().any().any():
                    null_cols = x_bulk.columns[x_bulk.isna().any()].tolist()
                    st.error("Terdapat nilai kosong pada fitur: " + ", ".join(null_cols) + ". Lengkapi data sebelum scoring.")
                else:
                    probs = artifact["model"].predict_proba(x_bulk)[:, 1]
                    scored = raw_upload.copy()
                    scored["cancellation_probability"] = probs
                    scored["predicted_status"] = np.where(probs >= batch_threshold, "Canceled", "Not_Canceled")
                    scored["risk_level"] = np.where(probs >= batch_threshold, "Higher risk", "Lower risk")
                    st.success(f"Berhasil menghitung risiko untuk {len(scored):,} reservasi.")
                    s1, s2, s3 = st.columns(3)
                    s1.metric("Rows scored", f"{len(scored):,}")
                    s2.metric("Predicted canceled", f"{(scored['predicted_status'] == 'Canceled').sum():,}")
                    s3.metric("Average cancellation risk", f"{scored['cancellation_probability'].mean():.1%}")
                    st.dataframe(scored.head(100), width="stretch", hide_index=True)
                    st.download_button("Download scored reservations", scored.to_csv(index=False).encode("utf-8"), file_name="hotel_reservation_risk_scored.csv", mime="text/csv")
                    st.caption("Probabilitas kelas kedua pada pipeline digunakan sebagai probabilitas pembatalan, konsisten dengan implementasi prediksi awal.")
            except Exception as exc:
                st.error(f"File CSV tidak dapat diproses: {exc}")


# -----------------------------------------------------------------------------
# Page: Data explorer
# -----------------------------------------------------------------------------
elif selected_page == "Data Explorer":
    hero(
        "DATA MANAGEMENT & TRANSPARENCY",
        "Inspect the reservations behind the insights.",
        "Lihat data yang digunakan dashboard, cari reservasi berdasarkan karakteristik, lalu ekspor subset data sesuai filter.",
        ["FILTERED DATASET", "SEARCH & REVIEW", "CSV EXPORT"],
    )
    section_heading("DATASET VIEWER", "Reservation records", "Data pada tabel mengikuti filter global pada Control Deck di bagian atas.")
    search_id = st.text_input("Search Booking ID", placeholder="Contoh: INN00001")
    view_df = filtered.copy()
    if search_id.strip() and "Booking_ID" in view_df.columns:
        view_df = view_df[view_df["Booking_ID"].astype(str).str.contains(search_id.strip(), case=False, na=False)]
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows in view", f"{len(view_df):,}")
    c2.metric("Columns", f"{view_df.shape[1]:,}")
    c3.metric("Missing cells", f"{int(view_df.isna().sum().sum()):,}")
    st.dataframe(view_df, width="stretch", height=520, hide_index=True)
    st.download_button("Export filtered data to CSV", view_df.to_csv(index=False).encode("utf-8"), file_name="hotel_reservations_filtered.csv", mime="text/csv")
    with st.expander("Dataset profile"):
        profile = pd.DataFrame({
            "Column": df.columns,
            "Data type": [str(df[c].dtype) for c in df.columns],
            "Missing values": [int(df[c].isna().sum()) for c in df.columns],
            "Unique values": [int(df[c].nunique(dropna=True)) for c in df.columns],
        })
        st.dataframe(profile, width="stretch", hide_index=True)


# -----------------------------------------------------------------------------
# Page: About
# -----------------------------------------------------------------------------
elif selected_page == "About Project":
    hero(
        "PROJECT NOTES",
        "A clearer view of hotel cancellation behavior.",
        "Dashboard ini merupakan antarmuka eksplorasi dan decision support untuk proyek Data Mining dan Visualisasi dengan dataset reservasi hotel.",
        ["DATA MINING", "CLASSIFICATION", "HOSPITALITY"],
    )
    section_heading("PROJECT OVERVIEW", "What this dashboard covers", "Ringkasan dataset, pendekatan pemodelan, dan batasan penggunaan hasil prediksi.")
    a, b = st.columns(2)
    with a:
        st.markdown("""
        <div class="insight-card">
            <div class="insight-label">Business objective</div>
            <div class="insight-value">Reduce uncertainty around cancellations</div>
            <div class="insight-note">Membantu memahami pola pembatalan reservasi dan menyediakan estimasi risiko untuk mendukung tindak lanjut operasional hotel.</div>
        </div>
        """, unsafe_allow_html=True)
    with b:
        st.markdown("""
        <div class="insight-card">
            <div class="insight-label">Modeling approach</div>
            <div class="insight-value">Three classification models</div>
            <div class="insight-note">Logistic Regression, Random Forest, dan XGBoost dibandingkan menggunakan stratified hold-out 80:20 serta tuning 3-fold cross-validation.</div>
        </div>
        """, unsafe_allow_html=True)
    st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)
    c = st.columns(4)
    c[0].metric("Rows", f"{len(df):,}")
    c[1].metric("Columns", f"{df.shape[1]}")
    c[2].metric("Training rows", f"{results.get('n_train', 0):,}")
    c[3].metric("Test rows", f"{results.get('n_test', 0):,}")
    st.markdown("""
    **Important interpretation notes**
    - Model menghasilkan probabilitas berdasarkan pola pada data pelatihan; hasilnya bukan kepastian pembatalan.
    - Metrik evaluasi pada halaman Model Performance berasal dari `results.json` dan tidak berubah ketika filter eksplorasi diubah.
    - Threshold merupakan batas keputusan yang dapat mengubah keseimbangan precision dan recall.
    - Rekomendasi tindak lanjut adalah saran operasional umum, bukan kebijakan deposit atau pembatalan yang wajib diterapkan.
    """)
    st.warning("Gunakan prediksi sebagai alat bantu keputusan. Tetap pertimbangkan konteks tamu, kebijakan hotel, dan penilaian staf sebelum mengambil tindakan.")
    st.caption("Source files: hotel_clean.csv · model.joblib · results.json")


# Footer
st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)
st.markdown(
    f'<div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;color:#8F9EAC;font-size:.72rem;"><span>LUXE HOTEL · RESERVATION INTELLIGENCE · V4</span><span>GSAP 3.15.1 · Data Mining & Visualization · 2026</span></div>',
    unsafe_allow_html=True,
)

# Install client-side micro-interactions after Streamlit has rendered the page.
install_interaction_layer()
