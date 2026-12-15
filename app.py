"""
SignatureForensics Cheque Verifier — single-file Streamlit application.
Banking-grade demo: signature similarity + alteration forensics + OCR cross-check
+ maker-checker examiner review, hash-chained audit, live seeded simulation.
All data is procedurally generated (CEDAR/GPDS-style protocol). No API keys.
"""

import io
import json
import math
import html
import time
import random
import hashlib
import threading
from collections import deque
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import cv2
import streamlit as st
import plotly.graph_objects as go
from PIL import Image, ImageDraw, ImageFont

cv2.setNumThreads(2)

# ----------------------------------------------------------------------------
# Palette / constants
# ----------------------------------------------------------------------------
INK      = "#E9EDF5"
PAPER    = "#F7F2E9"
NAVY     = "#000000"
GOLD     = "#C9A227"
GOLD_HI  = "#F5D67B"
TEAL     = "#0E8F6E"
RED      = "#D9455F"
AMBER    = "#B97E10"
BLUE     = "#2E6FDB"
VIOLET   = "#6C5CE7"
MUTED    = "#93A0B8"
GRID     = "rgba(255,255,255,.12)"

BAND_COLORS = {
    "LIKELY GENUINE": TEAL, "REVIEW": AMBER, "FLAGGED": RED,
    "PENDING APPROVAL": VIOLET, "CLEARED (HUMAN)": "#0B6B4F",
    "FRAUD CONFIRMED": "#A31235", "ESCALATED": BLUE, "ERROR": MUTED,
}
CHEQUE_W, CHEQUE_H = 920, 430
SIG_W, SIG_H = 360, 140
MAX_CASES = 160

PERSONAS = [
    {"id": "u-analyst",    "name": "A. Rivera", "role": "Analyst"},
    {"id": "u-compliance", "name": "C. Osei",   "role": "Compliance Officer"},
    {"id": "u-auditor",    "name": "D. Chen",   "role": "Auditor"},
    {"id": "u-admin",      "name": "S. Patel",  "role": "Administrator"},
]
ROLE_CAPS = {
    "Analyst": "Proposes dispositions · runs analyses · cannot approve own proposals",
    "Compliance Officer": "Approves / returns proposals (checker) · reopens cases",
    "Auditor": "Read-only · verifies the hash-chained audit trail · exports evidence",
    "Administrator": "Simulation controls · proposes dispositions · reopens cases",
}
NAV = ["Command Deck", "Case Queue", "Examiner Workbench", "Upload Lab",
       "Audit Trail", "Method & Trust"]
NAV_ICONS = ["🏛️", "🗂️", "🔬", "🧪", "📜", "🧭"]

DRAWERS = [
    ("MERIDIAN LOGISTICS LLC",  ["ATLAS FREIGHT CO", "BLUEWAVE UTILITIES", "CRESTLINE OFFICE SUPPLY"]),
    ("HARBORVIEW CLINIC GROUP", ["MEDISUPPLY PARTNERS", "LAKESIDE LABS", "PIONEER INSURANCE"]),
    ("OAKFIELD CONSTRUCTION",   ["IRONWOOD MATERIALS", "SUMMIT EQUIPMENT RENTAL", "GRIDPOINT ENERGY"]),
    ("NORTHSTAR RETAIL GROUP",  ["PACKRIGHT INDUSTRIES", "VERDANT FARMS COOP", "CITYPRINT MEDIA"]),
    ("BAYLINE SHIPPING CO",     ["PORTSIDE FUELS", "ANCHOR MARINE SERVICES", "TRANSCARGO LTD"]),
    ("CEDAR GROVE SCHOOLS",     ["BRIGHTPATH BOOKS", "SCHOOLTECH SOLUTIONS", "GREENFIELD CATERING"]),
    ("LUMEN DESIGN STUDIO",     ["PIXELWORKS PRINT", "FRAMEHOUSE GALLERY", "NORTHLIGHT SOFTWARE"]),
    ("RIVERBEND HOSPITALITY",   ["FRESHMARK PRODUCE", "LINENCRAFT SERVICES", "SOUNDSTAGE EVENTS"]),
]

LEGAL_VOCAB = (
    "ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE "
    "THIRTEEN FOURTEEN FIFTEEN SIXTEEN SEVENTEEN EIGHTEEN NINETEEN TWENTY "
    "THIRTY FORTY FIFTY SIXTY SEVENTY EIGHTY NINETY HUNDRED THOUSAND AND "
    "DOLLARS ONLY"
).split()
WORD_VAL = {w: i for i, w in enumerate(LEGAL_VOCAB[:20])}
WORD_VAL.update({"TWENTY": 20, "THIRTY": 30, "FORTY": 40, "FIFTY": 50,
                 "SIXTY": 60, "SEVENTY": 70, "EIGHTY": 80, "NINETY": 90})
CHARS_ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

MODEL_VERSIONS = {
    "signature": "stroke-proxy-baseline (calibrated logistic)",
    "forensics": "ELA+noise-residual classical",
    "ocr": "glyph-template classical",
    "siamese_onnx": "not installed — baseline fallback active",
}

# ----------------------------------------------------------------------------
# Streamlit compatibility helpers
# ----------------------------------------------------------------------------
def _st_ver():
    try:
        return tuple(int(x) for x in st.__version__.split(".")[:2])
    except Exception:
        return (1, 49)

W = {"width": "stretch"} if _st_ver() >= (1, 47) else {"use_container_width": True}

def live_fragment(fn):
    frag = getattr(st, "fragment", None)
    if frag is None:
        return fn
    return frag(run_every=2.0)(fn)

def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

def clamp(x, a, b):
    return max(a, min(b, x))

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

def corr(a, b):
    if np.std(a) < 1e-6 or np.std(b) < 1e-6:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])

def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix = max(ax, bx); iy = max(ay, by)
    ix2 = min(ax + aw, bx + bw); iy2 = min(ay + ah, by + bh)
    inter = max(0, ix2 - ix) * max(0, iy2 - iy)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0

# ----------------------------------------------------------------------------
# Theme CSS — security-paper art direction
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@600;700;900&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root { --ink:#E9EDF5; --paper:#000000; --gold:#C9A227; }
html, body, [class*="css"] { font-family:'Segoe UI', Inter, system-ui, sans-serif; }
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(rgba(255,255,255,0.045) 1px, transparent 1.4px),
    linear-gradient(180deg,#000000 0%, #050505 100%);
  background-size: 22px 22px, 100% 100%;
  color:#E9EDF5;
}
[data-testid="stHeader"] { background:transparent; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility:hidden; }
h1,h2,h3 { font-family:'Fraunces', Georgia, serif !important; color:#F5D67B; letter-spacing:.2px; }
::-webkit-scrollbar { width:10px; height:10px; }
::-webkit-scrollbar-track { background:#0D0D0D; }
::-webkit-scrollbar-thumb { background:#C9A227; border-radius:6px; border:2px solid #0D0D0D; }
::-webkit-scrollbar-thumb:hover { background:#D9455F; }
[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#000000 0%, #080808 60%, #0D0D0D 100%);
  border-right:3px solid #C9A227;
}
[data-testid="stSidebar"] * { color:#E9EDF5; }
[data-testid="stSidebar"] .stSlider [role="slider"] { background:#C9A227; border-color:#C9A227; }
[data-testid="stSidebar"] input { background:#141414 !important; color:#E9EDF5 !important; border-color:#2E2E2E !important; }
[data-testid="stSidebar"] [data-baseweb="select"] > div { background:#141414; border-color:#2E2E2E; color:#E9EDF5; }
[data-testid="stSidebar"] hr { border-color:#2E2E2E; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * { color:#93A0B8; }
[data-testid="stSidebarCollapsedControl"] button { color:#C9A227 !important; background:#000000 !important; border:1px solid #C9A227 !important; }
.sf-hero {
  background:linear-gradient(120deg,#000000 0%, #0F0F0F 55%, #1A1A1A 100%);
  border:1px solid #C9A227; border-radius:14px; padding:20px 26px; margin-bottom:14px;
  box-shadow:0 8px 24px rgba(201,162,39,.12); position:relative; overflow:hidden;
}
.sf-hero:before { content:""; position:absolute; inset:0;
  background:repeating-linear-gradient(115deg, rgba(201,162,39,.06) 0 2px, transparent 2px 14px); }
.sf-hero h1 { color:#F5D67B !important; margin:0; font-size:1.9rem; font-weight:900; }
.sf-hero .sub { color:#B9C4DA; font-family:'IBM Plex Mono',monospace; font-size:.78rem; letter-spacing:.14em; margin-top:4px; }
.sf-live { display:inline-flex; align-items:center; gap:8px; background:rgba(14,143,110,.16);
  border:1px solid #0E8F6E; color:#7FE3C3; padding:4px 12px; border-radius:999px;
  font-family:'IBM Plex Mono',monospace; font-size:.72rem; letter-spacing:.12em; }
.sf-dot { width:9px; height:9px; border-radius:50%; background:#2DD4A7; animation:sfpulse 1.4s infinite; }
.sf-dot.off { background:#D9455F; animation:none; }
@keyframes sfpulse { 0%{box-shadow:0 0 0 0 rgba(45,212,167,.55)} 70%{box-shadow:0 0 0 9px rgba(45,212,167,0)} 100%{box-shadow:0 0 0 0 rgba(45,212,167,0)} }
.sf-cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(158px,1fr)); gap:10px; margin:6px 0 14px; }
.sf-card { background:#0F0F0F; border-radius:12px; padding:13px 15px; border-left:4px solid #C9A227;
  border-top:1px solid #1F1F1F; border-right:1px solid #1F1F1F; border-bottom:1px solid #1F1F1F;
  box-shadow:0 4px 14px rgba(0,0,0,.6); }
.sf-card .k { color:#93A0B8; font-family:'IBM Plex Mono',monospace; font-size:.64rem; letter-spacing:.14em; text-transform:uppercase; }
.sf-card .v { color:#F7F2E9; font-size:1.5rem; font-weight:800; font-family:'Fraunces',serif; margin-top:2px; }
.sf-card .d { color:#7FA0C8; font-size:.7rem; margin-top:2px; }
.sf-badge { display:inline-block; padding:2px 10px; border-radius:999px; font-family:'IBM Plex Mono',monospace;
  font-size:.68rem; font-weight:600; letter-spacing:.06em; }
.sf-section { font-family:'IBM Plex Mono',monospace; font-size:.72rem; letter-spacing:.22em; color:#E0BC4A;
  text-transform:uppercase; border-bottom:1px solid rgba(201,162,39,.5); padding-bottom:4px; margin:16px 0 10px; }
.sf-note { background:rgba(201,162,39,.10); border:1px dashed #C9A227; border-radius:10px;
  padding:10px 14px; font-size:.82rem; color:#E6DDBF; }
.sf-gate { background:linear-gradient(90deg, rgba(108,92,231,.16), rgba(201,162,39,.10));
  border:1px solid #6C5CE7; border-radius:10px; padding:10px 14px; font-size:.84rem; color:#D6D2FA; }
.sf-feedrow { display:flex; gap:10px; align-items:baseline; padding:6px 10px; border-bottom:1px solid rgba(255,255,255,.08);
  font-size:.8rem; }
.sf-feedrow .t { font-family:'IBM Plex Mono',monospace; color:#93A0B8; font-size:.7rem; min-width:64px; }
button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background:#000000 !important; color:#F5D67B !important; border:1px solid #C9A227 !important;
  font-weight:700 !important; border-radius:9px !important;
}
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
  background:#1A1A1A !important; box-shadow:0 0 0 3px rgba(201,162,39,.30) !important;
}
button[kind="secondary"], [data-testid="stBaseButton-secondary"] {
  border:1px solid rgba(255,255,255,.25) !important; border-radius:9px !important; color:#E9EDF5 !important;
  background:rgba(255,255,255,.06) !important;
}
[data-testid="stExpander"] { border:1px solid rgba(201,162,39,.45); border-radius:10px; background:rgba(255,255,255,.03); }
[data-testid="stDataFrame"] { border:1px solid rgba(255,255,255,.15); border-radius:10px; }
.sf-table { width:100%; border-collapse:collapse; font-size:.82rem; }
.sf-table th { text-align:left; font-family:'IBM Plex Mono',monospace; font-size:.66rem; letter-spacing:.12em;
  color:#E0BC4A; border-bottom:2px solid #C9A227; padding:6px 8px; text-transform:uppercase; }
.sf-table td { padding:7px 8px; border-bottom:1px solid rgba(255,255,255,.10); vertical-align:top; }
.sf-checks-pass { color:#2DD4A7; font-weight:700; } .sf-checks-fail { color:#FF6B84; font-weight:700; }
.sf-checks-abstain { color:#F0A92E; font-weight:700; }
[data-testid="stSidebar"] .sf-brand { font-family:'Fraunces',serif; font-weight:900; font-size:1.35rem; color:#F5D67B; line-height:1.1; }
[data-testid="stSidebar"] .sf-brand small { display:block; font-family:'IBM Plex Mono',monospace; font-weight:400;
  font-size:.62rem; letter-spacing:.24em; color:#93A0B8; margin-top:4px; }
</style>
"""

def badge(text, color):
    return (f'<span class="sf-badge" style="background:{color}1A;color:{color};'
            f'border:1px solid {color}55">{html.escape(str(text))}</span>')

def section(title):
    st.markdown(f'<div class="sf-section">{html.escape(title)}</div>', unsafe_allow_html=True)

def hero(page_label):
    eng = get_engine()
    live = eng.running
    dot = "sf-dot" if live else "sf-dot off"
    state = "LIVE STREAM" if live else "STREAM PAUSED"
    st.markdown(f"""
    <div class="sf-hero">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:14px;flex-wrap:wrap;position:relative">
        <div>
          <h1>SignatureForensics</h1>
          <div class="sub">CHEQUE VERIFIER · CASE FILE Nº SF-76 · {html.escape(page_label.upper())}</div>
        </div>
        <div class="sf-live"><span class="{dot}"></span>{state}</div>
      </div>
    </div>""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Fonts & glyph templates (classical OCR)
# ----------------------------------------------------------------------------
FONT_CANDIDATES = {
    "main": [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"],
    "alt":  [r"C:\Windows\Fonts\times.ttf", r"C:\Windows\Fonts\georgia.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"],
    "micr": [r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\cour.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"],
}

def make_font(key, size):
    for path in FONT_CANDIDATES[key]:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()

def glyph_w(font, ch):
    try:
        return float(font.getlength(ch))
    except Exception:
        try:
            bb = font.getbbox(ch)
            return float(bb[2] - bb[0])
        except Exception:
            return float(size_guess := 12)

def pitch_of(font):
    return int(max(glyph_w(font, c) for c in "MW08")) + 3

def _norm_glyph(arr, size):
    ys, xs = np.where(arr < 128)
    if len(xs) < 2:
        return np.zeros(size, dtype=np.float32)
    crop = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    r = cv2.resize(crop, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return r.flatten()

def build_templates():
    combos = [("main", 30), ("alt", 32), ("main", 24), ("alt", 24),
              ("micr", 26), ("main", 26), ("main", 18), ("main", 22), ("alt", 22)]
    chars, words, fonts, pitches = {}, {}, {}, {}
    charset = CHARS_ALPHA + ",$.-"
    for key, size in combos:
        font = make_font(key, size)
        fonts[(key, size)] = font
        pitches[(key, size)] = pitch_of(font)
        d = {}
        for ch in charset:
            canvas = Image.new("L", (70, 70), 255)
            ImageDraw.Draw(canvas).text((8, 8), ch, font=font, fill=0)
            d[ch] = _norm_glyph(np.array(canvas), (20, 20))
        chars[(key, size)] = d
        wd = {}
        pitch = pitches[(key, size)]
        for word in LEGAL_VOCAB:
            canvas = Image.new("L", (pitch * len(word) + 30, 70), 255)
            dr = ImageDraw.Draw(canvas)
            x = 8
            for ch in word:
                dr.text((x, 8), ch, font=font, fill=0)
                x += pitch
            wd[word] = _norm_glyph(np.array(canvas), (96, 20))
        words[(key, size)] = wd
    return {"chars": chars, "words": words, "fonts": fonts, "pitches": pitches}

def draw_pitch(draw, xy, text, font, fill, pitch, word_gap=2):
    x, y = xy
    boxes, word_boxes = [], []
    wx = x
    for ch in text:
        if ch == " ":
            word_boxes.append((wx, y, x - wx, pitch + 6))
            x += pitch * word_gap
            wx = x
            continue
        draw.text((x, y), ch, font=font, fill=fill)
        boxes.append((x, y, pitch, pitch + 6))
        x += pitch
    word_boxes.append((wx, y, x - wx, pitch + 6))
    return boxes, word_boxes

# ----------------------------------------------------------------------------
# Amount words / ABA routing checksum
# ----------------------------------------------------------------------------
def num2words(n):
    def under_hundred(x):
        if x < 20:
            return [LEGAL_VOCAB[x]]
        t = ["TWENTY", "THIRTY", "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY"][x // 10 - 2]
        return [t] + ([LEGAL_VOCAB[x % 10]] if x % 10 else [])
    def under_thousand(x):
        out = []
        if x >= 100:
            out += [LEGAL_VOCAB[x // 100], "HUNDRED"]
            x %= 100
        if x:
            out += under_hundred(x)
        return out or ["ZERO"]
    parts = []
    if n >= 1000:
        parts += under_thousand(n // 1000) + ["THOUSAND"]
        n %= 1000
    if n:
        parts += under_thousand(n)
    if not parts:
        parts = ["ZERO"]
    return " ".join(parts + ["DOLLARS", "ONLY"])

def words2num(tokens):
    total, current = 0, 0
    for t in tokens:
        if t in ("AND", "DOLLARS", "ONLY"):
            continue
        if t == "HUNDRED":
            current = max(1, current) * 100
        elif t == "THOUSAND":
            total += max(1, current) * 1000
            current = 0
        elif t in WORD_VAL:
            current += WORD_VAL[t]
        else:
            return None
    return total + current

def aba_check_digit(first8):
    d = [int(c) for c in first8]
    s = 3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5])
    return (10 - s % 10) % 10

def aba_valid(routing):
    if len(routing) != 9 or not routing.isdigit():
        return False
    return aba_check_digit(routing[:8]) == int(routing[8])

# ----------------------------------------------------------------------------
# Signature synthesis (CEDAR/GPDS-style protocol, procedural)
# ----------------------------------------------------------------------------
def identity_params(seed):
    r = random.Random(seed)
    strokes = []
    for s in range(3):
        x0 = r.uniform(18, 60) + s * r.uniform(40, 70)
        x1 = min(SIG_W - 15, x0 + r.uniform(90, 170))
        strokes.append(dict(
            x0=x0, x1=x1, y0=r.uniform(45, 95),
            f1=r.uniform(1.2, 2.6), f2=r.uniform(2.6, 5.4),
            a1=r.uniform(13, 28), a2=r.uniform(4, 11),
            p1=r.uniform(0, 6.28), p2=r.uniform(0, 6.28),
            slant=r.uniform(-0.22, 0.22),
            wb=r.uniform(2.2, 3.4), wf=r.uniform(1.0, 2.4), wp=r.uniform(0, 6.28),
        ))
    return strokes

def sample_signature(identity_seed, kind, jitter_seed):
    r = random.Random(jitter_seed)
    if kind == "random_forge":
        identity_seed = r.randint(1, 10 ** 9)
        kind = "genuine"
    base = identity_params(identity_seed)
    sigma = 0.05 if kind == "genuine" else 0.22
    img = Image.new("RGB", (SIG_W, SIG_H), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    t = np.linspace(0, 1, 240)
    trem_phase = r.uniform(0, 6.28)
    for s in base:
        j = lambda scale=1.0: r.gauss(0, sigma * scale)
        f1 = s["f1"] * (1 + j()); f2 = s["f2"] * (1 + j())
        a1 = s["a1"] * (1 + j()); a2 = s["a2"] * (1 + j())
        p1 = s["p1"] + j() * 1.4; p2 = s["p2"] + j() * 1.4
        y0 = s["y0"] + r.gauss(0, 3.2); slant = s["slant"] + j() * 0.35
        wb = s["wb"] * (1 + j() * 0.6)
        x = s["x0"] + (s["x1"] - s["x0"]) * t
        y = y0 + a1 * np.sin(2 * np.pi * f1 * t + p1) + a2 * np.sin(2 * np.pi * f2 * t + p2)
        y = y + slant * (x - SIG_W / 2) * 0.35
        if kind == "skilled":
            y = y + 1.5 * np.sin(2 * np.pi * 16 * t + trem_phase)
        noise_amp = 0.28 if kind == "genuine" else 0.62
        x = x + np.array([r.gauss(0, noise_amp) for _ in t])
        y = y + np.array([r.gauss(0, noise_amp) for _ in t])
        for i in range(len(t) - 1):
            w = max(1, int(round(wb * (0.7 + 0.5 * math.sin(2 * math.pi * s["wf"] * t[i] + s["wp"])))))
            dr.line([(float(x[i]), float(y[i])), (float(x[i + 1]), float(y[i + 1]))],
                    fill=(25, 35, 80), width=w)
    rot = r.uniform(-2, 2) if kind == "genuine" else r.uniform(-5, 5)
    return img.rotate(rot, resample=Image.BICUBIC, fillcolor=(255, 255, 255))

# ----------------------------------------------------------------------------
# Signature features / distance / diff heatmap
# ----------------------------------------------------------------------------
FEATURE_WEIGHTS = {
    "Stroke layout (occupancy grid)": 0.28,
    "Projection profiles": 0.12,
    "Shape moments (Hu)": 0.08,
    "Pen-pressure / stroke width": 0.16,
    "Slant orientation": 0.10,
    "Tremor index (forgery proxy)": 0.16,
    "Aspect ratio": 0.10,
}

def sig_features(pil):
    g = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2GRAY)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.where(b > 0)
    if len(xs) < 40:
        return None
    crop = b[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    aspect = crop.shape[1] / max(1, crop.shape[0])
    norm = cv2.resize(crop, (128, 64), interpolation=cv2.INTER_AREA)
    nb = (norm > 100).astype(np.float32)
    occ = cv2.resize(nb, (16, 8), interpolation=cv2.INTER_AREA).flatten()
    dist = cv2.distanceTransform((nb * 255).astype(np.uint8), cv2.DIST_L2, 3)
    vals = dist[dist > 0]
    wmean = float(vals.mean()) if vals.size else 0.0
    wstd = float(vals.std()) if vals.size else 0.0
    opened = cv2.morphologyEx(nb.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    tremor = float((nb.sum() - opened.sum()) / max(1.0, nb.sum()))
    m = cv2.moments(nb)
    denom = m["mu20"] - m["mu02"]
    slant = 0.5 * math.atan2(2 * m["mu11"], denom) if abs(denom) > 1e-9 else 0.0
    hu = cv2.HuMoments(m).flatten()
    hu = np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    return dict(occ=occ, rowp=nb.sum(1), colp=nb.sum(0), aspect=float(aspect),
                wmean=wmean, wstd=wstd, tremor=tremor, slant=float(slant), hu=hu, nb=nb)

def sig_distance(fa, fb):
    d = {}
    d["Stroke layout (occupancy grid)"] = clamp(1 - cosine(fa["occ"], fb["occ"]), 0, 1)
    d["Projection profiles"] = clamp(((1 - corr(fa["rowp"], fb["rowp"])) / 2 +
                                      (1 - corr(fa["colp"], fb["colp"])) / 2) / 2, 0, 1)
    d["Shape moments (Hu)"] = clamp(float(np.mean(np.abs(fa["hu"] - fb["hu"]))) / 4, 0, 1)
    d["Pen-pressure / stroke width"] = clamp((abs(fa["wmean"] - fb["wmean"]) +
                                              abs(fa["wstd"] - fb["wstd"])) / 3.5, 0, 1)
    d["Slant orientation"] = clamp(abs(fa["slant"] - fb["slant"]) / 0.5, 0, 1)
    d["Tremor index (forgery proxy)"] = clamp(abs(fa["tremor"] - fb["tremor"]) / 0.20, 0, 1)
    d["Aspect ratio"] = clamp(abs(math.log((fa["aspect"] + 1e-6) / (fb["aspect"] + 1e-6))) / 0.6, 0, 1)
    contrib = {k: float(FEATURE_WEIGHTS[k] * v) for k, v in d.items()}
    sim = clamp(1.0 - sum(contrib.values()), 0, 1)
    return float(sim), contrib

def sig_diff_heat(fa, fb):
    a = (fa["nb"] * 255).astype(np.float32)
    b = (fb["nb"] * 255).astype(np.float32)
    padded = cv2.copyMakeBorder(a, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=0)
    res = cv2.matchTemplate(padded, b, cv2.TM_CCORR_NORMED)
    _, _, _, loc = cv2.minMaxLoc(res)
    dx, dy = loc[0] - 16, loc[1] - 16
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    b_shift = cv2.warpAffine(b, M, (128, 64))
    diff = np.abs(a - b_shift) / 255.0
    diff = cv2.GaussianBlur(diff, (0, 0), 2.4)
    mx = diff.max()
    return diff / mx if mx > 1e-6 else diff

# ----------------------------------------------------------------------------
# Forensics: ELA + noise residual
# ----------------------------------------------------------------------------
def ela_map(pil_rgb, q=90, amp=14.0):
    buf = io.BytesIO()
    pil_rgb.save(buf, "JPEG", quality=q)
    buf.seek(0)
    re = Image.open(buf).convert("RGB")
    diff = np.abs(np.asarray(pil_rgb, np.int16) - np.asarray(re, np.int16))
    m = diff.max(axis=2).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 1.2)
    return np.clip(m * amp / 255.0, 0, 1)

def noise_map(pil_rgb):
    g = cv2.cvtColor(np.array(pil_rgb), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hp = g - cv2.GaussianBlur(g, (0, 0), 1.0)
    var = cv2.blur(hp * hp, (9, 9))
    std = np.sqrt(np.maximum(var, 0))
    pos = std[std > 1e-4]
    med = float(np.median(pos)) if pos.size else 0.01
    dev = np.abs(std - med) / (med + 1e-3)
    return np.clip(dev * 0.9, 0, 1).astype(np.float32)

def suspicion_map(pil_rgb):
    ela = ela_map(pil_rgb)
    noi = noise_map(pil_rgb)
    susp = np.clip(0.75 * ela + 0.55 * noi, 0, 1)
    susp = cv2.GaussianBlur(susp, (0, 0), 2.0)
    return susp, ela, noi

def find_tamper_boxes(susp, layout=None):
    thr = float(clamp(susp.mean() + 3.0 * susp.std(), 0.30, 0.62))
    mask = (susp > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < 110:
            continue
        region = susp[labels == i]
        mean = float(region.mean())
        if mean < thr:
            continue
        score = float(clamp((mean - thr) / (1 - thr) + 0.45, 0, 1))
        label = "field"
        if layout:
            best, best_iou = "field", 0.12
            for name, rect in layout["regions"].items():
                v = iou((x, y, w, h), rect)
                if v > best_iou:
                    best, best_iou = name, v
            label = best
        boxes.append({"x": x, "y": y, "w": w, "h": h,
                      "score": round(score, 3), "region": label})
    boxes.sort(key=lambda b: b["score"] * b["w"] * b["h"], reverse=True)
    boxes = boxes[:4]
    if boxes:
        tamper_score = max(b["score"] for b in boxes)
    else:
        tamper_score = float(clamp((np.percentile(susp, 99) - thr) * 2, 0, 0.4))
    return boxes, round(float(tamper_score), 3), round(float(susp.max()), 3)

# ----------------------------------------------------------------------------
# Classical OCR via glyph/word templates
# ----------------------------------------------------------------------------
def _runs_from_cols(cols, merge_gap=2):
    runs, start = [], None
    gap = 0
    for i, v in enumerate(cols):
        if v > 0:
            if start is None:
                start = i
            gap = 0
        else:
            if start is not None:
                gap += 1
                if gap > merge_gap:
                    runs.append((start, i - gap + 1))
                    start = None
    if start is not None:
        runs.append((start, len(cols)))
    return runs

def _match_vec(vec, tpl_dict):
    best_ch, best_score, best_font = "?", -1.0, None
    for fk, d in tpl_dict.items():
        for ch, tv in d.items():
            s = corr(vec, tv)
            if s > best_score:
                best_ch, best_score, best_font = ch, s, fk
    return best_ch, float(clamp(best_score, 0, 1)), best_font

def ocr_glyphs(pil_rgb, rect, tpl, sizes_fonts, big_gap):
    x, y, w, h = rect
    arr = np.array(pil_rgb.convert("RGB"))[y:y + h, x:x + w]
    g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cols = (b > 0).sum(0)
    runs = _runs_from_cols(cols)
    items = []
    prev_end = None
    for (a, bb) in runs:
        sub = b[:, a:bb]
        rows = np.where(sub.sum(1) > 0)[0]
        if len(rows) < 2:
            continue
        crop = sub[rows.min():rows.max() + 1]
        vec = cv2.resize(crop, (20, 20), interpolation=cv2.INTER_AREA).astype(np.float32).flatten() / 255.0
        tpl_dict = {fk: tpl["chars"][(fk, sz)] for fk, sz in sizes_fonts}
        ch, conf, fk = _match_vec(vec, tpl_dict)
        gap = (a - prev_end) if prev_end is not None else 0
        items.append({"ch": ch, "conf": conf, "font": fk, "big_gap": gap >= big_gap})
        prev_end = bb
    conf = float(np.mean([i["conf"] for i in items])) if items else 0.0
    return items, conf

def ocr_words(pil_rgb, rect, tpl, sizes_fonts, big_gap):
    x, y, w, h = rect
    arr = np.array(pil_rgb.convert("RGB"))[y:y + h, x:x + w]
    g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cols = (b > 0).sum(0)
    runs = _runs_from_cols(cols)
    groups, cur = [], []
    prev_end = None
    for (a, bb) in runs:
        if prev_end is not None and (a - prev_end) >= big_gap and cur:
            groups.append(cur); cur = []
        cur.append((a, bb)); prev_end = bb
    if cur:
        groups.append(cur)
    items = []
    for grp in groups:
        a, bb = grp[0][0], grp[-1][1]
        sub = b[:, a:bb]
        rows = np.where(sub.sum(1) > 0)[0]
        if len(rows) < 2:
            continue
        crop = sub[rows.min():rows.max() + 1]
        vec = cv2.resize(crop, (96, 20), interpolation=cv2.INTER_AREA).astype(np.float32).flatten() / 255.0
        tpl_dict = {fk: tpl["words"][(fk, sz)] for fk, sz in sizes_fonts}
        word, conf, fk = _match_vec(vec, tpl_dict)
        items.append({"word": word, "conf": conf, "font": fk})
    conf = float(np.mean([i["conf"] for i in items])) if items else 0.0
    return items, conf

def group_items(items):
    groups, cur = [], []
    for it in items:
        if it["big_gap"] and cur:
            groups.append(cur); cur = []
        cur.append(it)
    if cur:
        groups.append(cur)
    return groups

# ----------------------------------------------------------------------------
# Cheque rendering + tamper injection
# ----------------------------------------------------------------------------
PAPER_RGB = (246, 240, 226)
INK_RGB = (22, 32, 78)
ALT_INK = (64, 28, 110)

def render_clean_cheque(meta, tpl, q_sig):
    img = Image.new("RGB", (CHEQUE_W, CHEQUE_H), PAPER_RGB)
    dr = ImageDraw.Draw(img)
    px = np.array(img, np.float32)
    yy, xx = np.mgrid[0:CHEQUE_H, 0:CHEQUE_W]
    wave = 5 * np.sin(xx / 14.0 + yy / 26.0) + 4 * np.sin(xx / 47.0 - yy / 9.0)
    px = np.clip(px + wave[..., None], 0, 255).astype(np.uint8)
    img = Image.fromarray(px)
    dr = ImageDraw.Draw(img)
    dr.rectangle([6, 6, CHEQUE_W - 7, CHEQUE_H - 7], outline=(150, 128, 70), width=2)
    dr.rectangle([12, 12, CHEQUE_W - 13, CHEQUE_H - 13], outline=(190, 170, 110), width=1)

    f_bank = make_font("alt", 30)
    dr.text((34, 26), "FIRST MERIDIAN BANK", font=f_bank, fill=(90, 74, 30))
    f_small = make_font("main", 15)
    dr.text((36, 64), "EST. 1912 · MEMBER FDIC · DEMO SPECIMEN — SYNTHETIC", font=f_small, fill=(120, 104, 60))
    f_main18 = tpl["fonts"][("main", 18)]
    p18 = tpl["pitches"][("main", 18)]
    dr.text((640, 30), f"No. {meta['cheque_no']}", font=f_main18, fill=INK_RGB)
    draw_pitch(dr, (640, 56), meta["date"], f_main18, INK_RGB, p18)

    f_main24 = tpl["fonts"][("main", 24)]
    p24 = tpl["pitches"][("main", 24)]
    dr.text((34, 96), meta["drawer"], font=make_font("main", 22), fill=INK_RGB)
    dr.text((34, 148), "PAY TO THE ORDER OF", font=f_small, fill=(110, 95, 55))
    draw_pitch(dr, (230, 142), meta["payee"], f_main24, INK_RGB, p24)
    dr.line([(226, 178), (620, 178)], fill=(140, 120, 70), width=1)

    f_c = tpl["fonts"][("main", 30)]
    pc = tpl["pitches"][("main", 30)]
    dr.rectangle([648, 136, 892, 184], outline=(150, 128, 70), width=2)
    courtesy = "$" + f"{meta['amount']:,}"
    draw_pitch(dr, (658, 144), courtesy, f_c, INK_RGB, pc)

    f_l = tpl["fonts"][("main", 22)]
    pl = tpl["pitches"][("main", 22)]
    legal = num2words(meta["amount"])
    _, word_boxes = draw_pitch(dr, (34, 208), legal, f_l, INK_RGB, pl)
    dr.line([(30, 244), (890, 244)], fill=(140, 120, 70), width=1)

    dr.text((34, 286), "MEMO", font=f_small, fill=(110, 95, 55))
    dr.text((90, 284), meta["memo"], font=f_main18, fill=(70, 70, 95))
    dr.line([(560, 342), (890, 342)], fill=(140, 120, 70), width=1)
    dr.text((640, 348), "AUTHORIZED SIGNATURE", font=f_small, fill=(110, 95, 55))

    sig_small = q_sig.resize((300, 112))
    sig_arr = np.array(sig_small, np.float32)
    region = np.array(img.crop((575, 232, 875, 344)), np.float32)
    blended = np.clip(region * (sig_arr / 255.0), 0, 255).astype(np.uint8)
    img.paste(Image.fromarray(blended), (575, 232))

    f_m = tpl["fonts"][("micr", 26)]
    pm = tpl["pitches"][("micr", 26)]
    micr = f"{meta['routing']}  {meta['account']}  {meta['cheque_no']}"
    draw_pitch(dr, (60, 376), micr, f_m, (40, 40, 60), pm)

    layout = {
        "regions": {
            "courtesy amount box": (648, 136, 244, 48),
            "payee line": (226, 138, 400, 42),
            "legal amount line": (30, 202, 862, 40),
            "MICR band": (56, 372, 700, 36),
            "signature zone": (575, 232, 300, 112),
            "date field": (636, 52, 180, 26),
        },
        "ocr": {
            "courtesy": (652, 140, 236, 42),
            "payee": (228, 140, 392, 36),
            "legal": (32, 204, 856, 36),
            "micr": (58, 374, 690, 32),
            "date": (638, 54, 176, 24),
        },
        "legal_word_boxes": word_boxes,
        "legal_words": legal.split(),
        "courtesy_text": courtesy,
        "micr_text": micr,
        "pitches": {"courtesy": pc, "payee": p24, "legal": pl, "micr": pm, "date": p18},
    }
    return img, layout

def apply_tamper(img, layout, meta, tpl, tamper_type, rng):
    dr = ImageDraw.Draw(img)
    truth_box = None
    new_meta = dict(meta)
    if tamper_type == "amount":
        digits = list(str(meta["amount"]))
        idx = 0 if digits[0] != "9" else min(1, len(digits) - 1)
        old = int(digits[idx])
        digits[idx] = str((old + rng.randint(3, 7)) % 10 if old < 5 else max(1, old - rng.randint(3, 6)))
        new_amount = int("".join(digits))
        new_meta["amount"] = new_amount
        rect = layout["regions"]["courtesy amount box"]
        dr.rectangle([rect[0] + 2, rect[1] + 2, rect[0] + rect[2] - 3, rect[1] + rect[3] - 3], fill=PAPER_RGB)
        f_alt = tpl["fonts"][("alt", 32)]
        p_alt = tpl["pitches"][("alt", 32)]
        draw_pitch(dr, (658, 142), "$" + f"{new_amount:,}", f_alt, ALT_INK, p_alt)
        truth_box = rect
    elif tamper_type == "payee":
        rect = layout["regions"]["payee line"]
        dr.rectangle([rect[0] + 2, rect[1], rect[0] + rect[2] - 2, rect[1] + rect[3] - 4], fill=PAPER_RGB)
        f_alt = tpl["fonts"][("alt", 24)]
        p_alt = tpl["pitches"][("alt", 24)]
        draw_pitch(dr, (230, 142), "QUICKCASH HOLDINGS", f_alt, ALT_INK, p_alt)
        new_meta["payee"] = "QUICKCASH HOLDINGS"
        truth_box = rect
    elif tamper_type == "erasure":
        words = layout["legal_words"]
        boxes = layout["legal_word_boxes"]
        idx = words.index("THOUSAND") if "THOUSAND" in words else max(0, len(words) - 3)
        bx, by, bw, bh = boxes[idx]
        dr.rectangle([bx - 3, by - 2, bx + bw + 3, by + bh + 2], fill=PAPER_RGB)
        patch = img.crop((bx - 6, by - 4, bx + bw + 6, by + bh + 4)).filter(
            __import__("PIL.ImageFilter", fromlist=["GaussianBlur"]).GaussianBlur(2.2))
        img.paste(patch, (bx - 6, by - 4))
        truth_box = (bx - 3, by - 2, bw + 6, bh + 4)
    elif tamper_type == "micr":
        pm = layout["pitches"]["micr"]
        idx = 3
        x = 60 + idx * pm
        dr.rectangle([x - 1, 374, x + pm + 1, 406], fill=PAPER_RGB)
        f_main = tpl["fonts"][("main", 26)]
        bad_digit = str((int(meta["routing"][idx]) + rng.randint(1, 8)) % 10)
        dr.text((x, 376), bad_digit, font=f_main, fill=ALT_INK)
        routing = list(meta["routing"]); routing[idx] = bad_digit
        new_meta["routing"] = "".join(routing)
        truth_box = (x - 2, 372, pm + 4, 36)
    return img, truth_box, new_meta

# ----------------------------------------------------------------------------
# Colormaps / overlays
# ----------------------------------------------------------------------------
CMAPS = {
    "Magma": [(0.0, (12, 8, 38)), (0.35, (120, 28, 109)), (0.65, (229, 80, 57)), (1.0, (252, 220, 120))],
    "Ocean": [(0.0, (10, 20, 50)), (0.4, (46, 111, 219)), (0.75, (64, 210, 220)), (1.0, (245, 250, 255))],
    "Thermal": [(0.0, (10, 5, 5)), (0.35, (180, 30, 40)), (0.7, (250, 140, 30)), (1.0, (255, 245, 180))],
}

def make_lut(name):
    stops = CMAPS[name]
    xs = np.array([s[0] for s in stops])
    lut = np.zeros((256, 3), np.uint8)
    for c in range(3):
        ys = np.array([s[1][c] for s in stops])
        lut[:, c] = np.interp(np.linspace(0, 1, 256), xs, ys).astype(np.uint8)
    return lut

def overlay_heat(base_rgb, heat, lut, opacity):
    h = cv2.resize(heat, (base_rgb.shape[1], base_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    idx = (np.clip(h, 0, 1) * 255).astype(np.uint8)
    colored = lut[idx].astype(np.float32)
    alpha = (h * opacity)[..., None]
    alpha[h < 0.05] = 0
    out = base_rgb.astype(np.float32) * (1 - alpha) + colored * alpha
    return np.clip(out, 0, 255).astype(np.uint8)

# ----------------------------------------------------------------------------
# Calibration (real fit on synthetic dev pairs)
# ----------------------------------------------------------------------------
def fit_logistic(scores, labels):
    a, b = 4.0, -2.0
    s = np.array(scores, np.float64); y = np.array(labels, np.float64)
    for _ in range(600):
        p = 1 / (1 + np.exp(-np.clip(a * s + b, -30, 30)))
        ga = float(np.mean((p - y) * s)); gb = float(np.mean(p - y))
        a -= 0.8 * ga; b -= 0.8 * gb
    return float(a), float(b)

def sigmoid(x):
    return 1 / (1 + math.exp(-clamp(x, -30, 30)))

def auroc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))

def ece(probs, labels, bins=10):
    probs = np.array(probs); labels = np.array(labels)
    err = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        m = (probs >= lo) & (probs < hi if i < bins - 1 else probs <= hi)
        if m.sum() == 0:
            continue
        err += (m.sum() / len(probs)) * abs(probs[m].mean() - labels[m].mean())
    return float(err)

# ----------------------------------------------------------------------------
# Analysis pipeline
# ----------------------------------------------------------------------------
def run_checks(pil, layout, meta, tpl, known_layout=True):
    checks, read = [], {}
    ocr_risk, abstain = 0.05, []
    if not known_layout or layout is None:
        abstain.append("Field OCR unavailable: image does not match the demo cheque layout — human read required")
        checks.append({"name": "Field OCR", "status": "ABSTAIN", "detail": "Non-demo layout; OCR abstained", "conf": 0.0})
        return checks, read, 0.35, abstain

    p = layout["pitches"]
    c_items, c_conf = ocr_glyphs(pil, layout["ocr"]["courtesy"], tpl,
                                 [("main", 30), ("alt", 32)], p["courtesy"] * 1.5)
    c_text = "".join(i["ch"] for i in c_items)
    courtesy_val = None
    try:
        courtesy_val = int(c_text.replace("$", "").replace(",", "").replace(".", ""))
    except Exception:
        pass
    read["courtesy"] = c_text
    read["courtesy_conf"] = round(c_conf, 3)

    l_items, l_conf = ocr_words(pil, layout["ocr"]["legal"], tpl,
                                [("main", 22), ("alt", 22)], p["legal"] * 1.4)
    legal_tokens = [i["word"] for i in l_items]
    legal_val = words2num(legal_tokens)
    read["legal"] = " ".join(legal_tokens)
    read["legal_conf"] = round(l_conf, 3)

    pay_items, pay_conf = ocr_glyphs(pil, layout["ocr"]["payee"], tpl,
                                     [("main", 24), ("alt", 24)], p["payee"] * 1.5)
    payee_read = " ".join("".join(i["ch"] for i in g) for g in group_items(pay_items))
    read["payee"] = payee_read
    read["payee_conf"] = round(pay_conf, 3)

    m_items, m_conf = ocr_glyphs(pil, layout["ocr"]["micr"], tpl,
                                 [("micr", 26), ("main", 26)], p["micr"] * 1.5)
    micr_groups = ["".join(i["ch"] for i in g) for g in group_items(m_items)]
    routing = micr_groups[0] if micr_groups else ""
    read["micr"] = " | ".join(micr_groups)
    read["micr_conf"] = round(m_conf, 3)

    d_items, d_conf = ocr_glyphs(pil, layout["ocr"]["date"], tpl, [("main", 18)], p["date"] * 1.5)
    date_read = "".join(i["ch"] for i in d_items)
    read["date"] = date_read

    def add(name, ok, detail, conf, abstained=False):
        nonlocal ocr_risk
        status = "ABSTAIN" if abstained else ("PASS" if ok else "FAIL")
        checks.append({"name": name, "status": status, "detail": detail, "conf": round(float(conf), 3)})
        if status == "FAIL":
            ocr_risk = max(ocr_risk, 0.85 * clamp(conf + 0.2, 0.5, 1))
        elif status == "ABSTAIN":
            ocr_risk = max(ocr_risk, 0.35)
            abstain.append(f"{name}: OCR abstained (low confidence)")

    low_c = c_conf < 0.62; low_l = l_conf < 0.62
    if courtesy_val is None or legal_val is None or low_c or low_l:
        add("Courtesy vs legal amount", False,
            f"read: {c_text or '—'} / words unreadable", min(c_conf, l_conf), abstained=True)
    else:
        add("Courtesy vs legal amount", courtesy_val == legal_val,
            f"box ${courtesy_val:,} vs words ${legal_val:,}", min(c_conf, l_conf))

    if pay_conf < 0.62:
        add("Payee authorised", False, f"read: {payee_read or '—'}", pay_conf, abstained=True)
    else:
        ok = payee_read.strip() in meta["approved_payees"]
        add("Payee authorised", ok,
            f"'{payee_read.strip()}' {'∈' if ok else '∉'} standing-instruction list", pay_conf)

    if m_conf < 0.62 or len(routing) != 9:
        add("MICR routing checksum (ABA)", False, f"read: {routing or '—'}", m_conf, abstained=True)
    else:
        add("MICR routing checksum (ABA)", aba_valid(routing),
            f"routing {routing} → {'valid' if aba_valid(routing) else 'INVALID'} checksum", m_conf)

    try:
        d = datetime.strptime(date_read, "%Y-%m-%d")
        ok = (datetime.now() - d).days <= 180 and (d - datetime.now()).days <= 7
        add("Date sanity (stale/post-dated)", ok, f"read {date_read}", d_conf)
    except Exception:
        add("Date sanity (stale/post-dated)", False, f"read: {date_read or '—'}", d_conf, abstained=True)

    if c_items:
        fonts_used = [i["font"] for i in c_items]
        dominant = max(set(fonts_used), key=fonts_used.count)
        purity = fonts_used.count(dominant) / len(fonts_used)
        ok = dominant == "main" and purity >= 0.99
        add("Glyph font consistency", ok,
            f"dominant template '{dominant}' (expected 'main'), purity {purity:.0%}", c_conf)
    if m_items:
        fonts_used = [i["font"] for i in m_items]
        dominant = max(set(fonts_used), key=fonts_used.count)
        purity = fonts_used.count(dominant) / len(fonts_used)
        if purity < 0.99:
            add("MICR glyph purity", False, f"mixed glyph templates detected ({purity:.0%} pure)", m_conf)
    return checks, read, float(ocr_risk), abstain

def analyze_images(ref_pil, q_pil, cheque_pil, meta, layout, tpl, calib, known_layout):
    t0 = time.perf_counter()
    evidence, abstain = [], []
    fa = sig_features(ref_pil) if ref_pil is not None else None
    fb = sig_features(q_pil) if q_pil is not None else None
    if fa is None or fb is None:
        sim, p_genuine, contrib = 0.5, 0.5, {}
        abstain.append("Signature quality gate: insufficient ink pixels in reference or questioned sample")
        evidence.append("Signature comparison abstained — routed to human examiner")
        p_fake = 0.45
    else:
        sim, contrib = sig_distance(fa, fb)
        p_genuine = sigmoid(calib["a"] * sim + calib["b"])
        p_fake = 1 - p_genuine
        top = sorted(contrib.items(), key=lambda kv: kv[1], reverse=True)[:3]
        for k, v in top:
            evidence.append(f"{k}: distance contribution {v:.3f}")
        if abs(p_genuine - 0.5) < 0.12:
            abstain.append("Signature score near decision boundary — examiner confirmation required")

    boxes, tamper_score, ela_peak = [], 0.05, 0.0
    if cheque_pil is not None:
        susp, _, _ = suspicion_map(cheque_pil)
        boxes, tamper_score, ela_peak = find_tamper_boxes(susp, layout if known_layout else None)
        for b in boxes:
            evidence.append(f"Forensic hotspot ({b['region']}): suspicion {b['score']:.2f}, "
                            f"box {b['w']}×{b['h']}px — ELA/noise residual anomaly")
    checks, read, ocr_risk, ocr_abstain = run_checks(
        cheque_pil, layout, meta, tpl, known_layout=known_layout and cheque_pil is not None)
    abstain.extend(ocr_abstain)
    for c in checks:
        if c["status"] == "FAIL":
            evidence.append(f"Cross-check FAILED — {c['name']}: {c['detail']}")

    risk = 1 - (1 - p_fake) * (1 - tamper_score) * (1 - ocr_risk)
    latency = (time.perf_counter() - t0) * 1000
    findings = {
        "similarity": round(float(sim), 4),
        "p_genuine": round(float(p_genuine), 4),
        "p_fake": round(float(p_fake), 4),
        "tamper_score": round(float(tamper_score), 3),
        "ocr_risk": round(float(ocr_risk), 3),
        "risk": round(float(clamp(risk, 0, 1)), 4),
        "contributions": {k: round(float(v), 4) for k, v in contrib.items()},
        "boxes": boxes, "ela_peak": ela_peak,
        "checks": checks, "read": read,
        "evidence": evidence, "abstain": abstain,
        "latency_ms": round(latency, 1),
        "model_versions": dict(MODEL_VERSIONS),
        "calibration": {"a": calib["a"], "b": calib["b"]},
    }
    return findings

def png_bytes(pil):
    buf = io.BytesIO()
    pil.save(buf, "PNG")
    return buf.getvalue()

def build_synthetic_case(seed, controls, assets, force=None):
    rng = random.Random(seed)
    tpl = assets["tpl"]
    drawer_idx = rng.randrange(len(DRAWERS))
    drawer, payees = DRAWERS[drawer_idx]
    identity_seed = 1000 + drawer_idx * 77
    forged = rng.random() < controls["prevalence"]
    tampered = rng.random() < controls["tamper_rate"]
    if force == "G": forged, tampered = False, False
    elif force == "F": forged, tampered = True, False
    elif force == "T": forged, tampered = False, True
    elif force == "FT": forged, tampered = True, True
    tamper_type = rng.choice(["amount", "payee", "erasure", "micr"]) if tampered else None
    if tamper_type == "erasure":
        amount = rng.choice([1850, 2740, 4160, 6320, 8210, 3490])
    else:
        amount = rng.randint(120, 9800)
    r8 = "".join(str(rng.randint(0, 9)) for _ in range(8))
    routing = r8 + str(aba_check_digit(r8))
    today = datetime.now()
    meta = {
        "drawer": drawer, "approved_payees": payees,
        "payee": rng.choice(payees), "amount": amount,
        "date": (today - timedelta(days=rng.randint(0, 20))).strftime("%Y-%m-%d"),
        "memo": rng.choice(["INVOICE SETTLEMENT", "MONTHLY SERVICES", "SUPPLY ORDER", "CONTRACT PAYMENT"]),
        "routing": routing, "account": "".join(str(rng.randint(0, 9)) for _ in range(10)),
        "cheque_no": f"{rng.randint(1000, 9999)}",
        "identity_seed": identity_seed,
    }
    if forged:
        kind = "skilled" if rng.random() < 0.7 else "random_forge"
    else:
        kind = "genuine"
    ref_sig = sample_signature(identity_seed, "genuine", seed * 10 + 1)
    q_sig = sample_signature(identity_seed, kind, seed * 10 + 2)
    clean, layout = render_clean_cheque(meta, tpl, q_sig)
    buf = io.BytesIO(); clean.save(buf, "JPEG", quality=88); buf.seek(0)
    img = Image.open(buf).convert("RGB")
    truth_box = None
    if tampered:
        img, truth_box, meta = apply_tamper(img, layout, meta, tpl, tamper_type, rng)
    arr = np.array(img, np.float32)
    n_rng = np.random.default_rng(seed ^ 0x9E3779B9)
    sigma = float(controls["noise"])
    if sigma > 0:
        arr = np.clip(arr + n_rng.normal(0, sigma, arr.shape), 0, 255)
    if controls["blur"]:
        arr = cv2.GaussianBlur(arr.astype(np.uint8), (0, 0), 0.6).astype(np.float32)
    final = Image.fromarray(arr.astype(np.uint8))
    findings = analyze_images(ref_sig, q_sig, final, meta, layout, tpl,
                              assets["calib"], known_layout=True)
    return {
        "ts": now_iso(), "origin": "STREAM",
        "drawer": meta["drawer"], "payee": meta["payee"], "amount_true": meta["amount"],
        "meta": meta, "layout": layout,
        "images": {"cheque": png_bytes(final), "ref": png_bytes(ref_sig), "q": png_bytes(q_sig)},
        "findings": findings,
        "truth": {"forged": bool(forged), "tampered": bool(tampered),
                  "type": tamper_type, "box": truth_box, "kind": kind},
        "proposal": None, "final": None, "seed": int(seed),
    }

# ----------------------------------------------------------------------------
# Assets & engine (singletons)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_assets():
    with st.spinner("Booting forensic engine · rendering synthetic dataset · calibrating baseline on 80 dev pairs…"):
        tpl = build_templates()
        scores, labels = [], []
        for i in range(40):
            ident = 5000 + (i % 8) * 77
            fa = sig_features(sample_signature(ident, "genuine", 90000 + i * 3))
            fb = sig_features(sample_signature(ident, "genuine", 90001 + i * 3))
            s, _ = sig_distance(fa, fb); scores.append(s); labels.append(1)
        for i in range(40):
            ident = 5000 + (i % 8) * 77
            kind = "skilled" if i < 26 else "random_forge"
            fa = sig_features(sample_signature(ident, "genuine", 91000 + i * 3))
            fb = sig_features(sample_signature(ident, kind, 91001 + i * 3))
            s, _ = sig_distance(fa, fb); scores.append(s); labels.append(0)
        a, b = fit_logistic(scores, labels)
        probs = [sigmoid(a * s + b) for s in scores]
        calib = {
            "a": a, "b": b,
            "dev": {"n": len(scores), "auroc": round(auroc(scores, labels), 4),
                    "ece": round(ece(probs, labels), 4),
                    "acc": round(float(np.mean([(p >= 0.5) == (y == 1) for p, y in zip(probs, labels)])), 4),
                    "seed": 76},
        }
        default_controls = {"rate": 9, "prevalence": 0.35, "tamper_rate": 0.22,
                            "noise": 3, "blur": False, "thr": 0.55}
        samples = {}
        for name, force, seed in [("genuine", "G", 901), ("forged", "F", 902), ("altered", "T", 903)]:
            samples[name] = build_synthetic_case(seed, default_controls, {"tpl": tpl, "calib": calib}, force=force)
        return {"tpl": tpl, "calib": calib, "samples": samples}

class Engine:
    def __init__(self, assets):
        self.assets = assets
        self.lock = threading.RLock()
        self.cases = deque(maxlen=MAX_CASES)
        self.audit = []
        self.tip = "GENESIS"
        self.seq = 0
        self.total = 0
        self.seed = 76
        self.rng = random.Random(self.seed)
        self.running = True
        self.controls = {"rate": 9, "prevalence": 0.35, "tamper_rate": 0.22,
                         "noise": 3, "blur": False, "thr": 0.55}
        self.started = now_iso()
        self._next_due = time.time() + 6.0
        self._stop = False

    # -- audit chain --
    def _audit(self, actor, role, action, case_id, payload):
        body = json.dumps({"actor": actor, "role": role, "action": action,
                           "case": case_id, "payload": payload}, sort_keys=True, default=str)
        h = hashlib.sha256((self.tip + body).encode()).hexdigest()
        row = {"seq": len(self.audit) + 1, "ts": now_iso(), "actor": actor, "role": role,
               "action": action, "case": case_id or "—",
               "note": str(payload.get("note", payload.get("detail", "")))[:180],
               "prev": self.tip[:12], "hash": h}
        self.audit.append(row)
        self.tip = h
        return row

    def verify_chain(self):
        tip = "GENESIS"
        for row in self.audit:
            if row["prev"] != tip[:12]:
                return False, row["seq"], tip
            tip = row["hash"]
        return True, len(self.audit), tip

    # -- case lifecycle --
    def _append_case(self, case, actor="system", role="engine"):
        with self.lock:
            self.seq += 1
            self.total += 1
            case["id"] = f"SF-76-{self.seq:04d}"
            thr = self.controls["thr"]
            band = derive_status(case, thr)
            case["findings"]["system_proposal"] = band
            self.cases.append(case)
            self._audit(actor, role, "INTAKE", case["id"],
                        {"detail": f"risk {case['findings']['risk']:.2f} · advisory {band}",
                         "risk": case["findings"]["risk"]})
            if band == "FLAGGED":
                self._audit("system", "engine", "FLAG", case["id"],
                            {"detail": "advisory only — no adverse action without human approval"})
            return case["id"]

    def bootstrap(self, n=12):
        pattern = ["G", "F", "T", "G", "FT", "F", "G", "T", "G", "F", "G", "T"]
        with self.lock:
            seeds = [self.rng.randint(1, 10**9) for _ in range(n)]
            controls = dict(self.controls)
        for i, seed in enumerate(seeds):
            try:
                case = build_synthetic_case(seed, controls, self.assets, force=pattern[i % len(pattern)])
                self._append_case(case)
            except Exception as e:
                self._audit("system", "engine", "ERROR", None, {"detail": f"intake failed: {e}"})

    def add_manual(self, case, user):
        case = dict(case)
        case["ts"] = now_iso()
        with self.lock:
            cid = self._append_case(case, actor=user["name"], role=user["role"])
            self._audit(user["name"], user["role"], "UPLOAD", cid,
                        {"detail": f"manual submission from {case.get('origin', 'LAB')}"})
        return cid

    def get_case(self, cid):
        with self.lock:
            for c in self.cases:
                if c["id"] == cid:
                    return dict(c)
        return None

    def snapshot(self):
        with self.lock:
            return {"cases": [dict(c) for c in self.cases],
                    "audit": list(self.audit), "running": self.running,
                    "controls": dict(self.controls), "total": self.total,
                    "seed": self.seed, "started": self.started}

    def propose(self, cid, user, disp, note):
        if user["role"] not in ("Analyst", "Administrator"):
            return False, "Only an Analyst or Administrator may propose a disposition."
        with self.lock:
            c = next((x for x in self.cases if x["id"] == cid), None)
            if c is None:
                return False, "Case not found."
            if c["final"]:
                return False, "Case already has an approved final disposition."
            c["proposal"] = {"disp": disp, "by_id": user["id"], "by": user["name"],
                             "role": user["role"], "ts": now_iso(), "note": note}
            self._audit(user["name"], user["role"], "PROPOSE", cid,
                        {"detail": disp, "note": note})
        return True, "Proposal recorded — awaiting Compliance approval (maker-checker)."

    def approve(self, cid, user, accept, note):
        if user["role"] != "Compliance Officer":
            return False, "Only a Compliance Officer can approve (checker role)."
        with self.lock:
            c = next((x for x in self.cases if x["id"] == cid), None)
            if c is None or not c["proposal"]:
                return False, "No pending proposal on this case."
            if c["proposal"]["by_id"] == user["id"]:
                self._audit(user["name"], user["role"], "DENIED", cid,
                            {"detail": "four-eyes violation: self-approval attempted"})
                return False, "Four-eyes rule: the maker cannot approve their own proposal."
            if accept:
                c["final"] = {"disp": c["proposal"]["disp"], "by": user["name"],
                              "role": user["role"], "ts": now_iso(), "note": note}
                self._audit(user["name"], user["role"], "APPROVE", cid,
                            {"detail": c["final"]["disp"], "note": note})
                return True, "Disposition approved and sealed in the audit chain."
            self._audit(user["name"], user["role"], "RETURN", cid,
                        {"detail": "proposal returned for rework", "note": note})
            c["proposal"] = None
            return True, "Proposal returned to the analyst."

    def reopen(self, cid, user, note):
        if user["role"] not in ("Compliance Officer", "Administrator"):
            return False, "Only Compliance or an Administrator can reopen a sealed case."
        with self.lock:
            c = next((x for x in self.cases if x["id"] == cid), None)
            if c is None or not c["final"]:
                return False, "Case is not sealed."
            c["final"] = None; c["proposal"] = None
            self._audit(user["name"], user["role"], "REOPEN", cid, {"note": note})
        return True, "Case reopened for review."

    def set_running(self, val):
        with self.lock:
            self.running = bool(val)
            if val:
                self._next_due = time.time() + 1.0

    def reset(self, seed, user):
        with self.lock:
            self.cases.clear()
            self.seed = int(seed)
            self.rng = random.Random(self.seed)
            self.total = 0
            self.running = True
            self._audit(user["name"], user["role"], "RESET", None,
                        {"detail": f"stream reseeded with seed {seed}"})
        self.bootstrap(8)

    def loop(self):
        while not self._stop:
            time.sleep(0.25)
            with self.lock:
                running = self.running
                rate = max(2, self.controls["rate"])
                controls = dict(self.controls)
                due = time.time() >= self._next_due
                seed = self.rng.randint(1, 10**9) if (running and due) else None
                if seed is not None:
                    self._next_due = time.time() + 60.0 / rate
            if seed is not None:
                try:
                    case = build_synthetic_case(seed, controls, self.assets)
                    self._append_case(case)
                except Exception as e:
                    with self.lock:
                        self._audit("system", "engine", "ERROR", None,
                                    {"detail": f"pipeline failure: {e}"})

@st.cache_resource(show_spinner=False)
def get_engine():
    assets = get_assets()
    eng = Engine(assets)
    eng.bootstrap(12)
    th = threading.Thread(target=eng.loop, daemon=True, name="sf-simulation")
    th.start()
    return eng

# ----------------------------------------------------------------------------
# Status derivation (live — reacts to threshold slider)
# ----------------------------------------------------------------------------
def derive_status(c, thr):
    if c.get("final"):
        return {"CLEAR": "CLEARED (HUMAN)", "FRAUD": "FRAUD CONFIRMED",
                "ESCALATE": "ESCALATED"}[c["final"]["disp"]]
    if c.get("proposal"):
        return "PENDING APPROVAL"
    risk = c["findings"]["risk"]
    low = max(0.15, thr - 0.25)
    if risk >= thr:
        return "FLAGGED"
    if risk >= low or c["findings"]["abstain"]:
        return "REVIEW"
    return "LIKELY GENUINE"

# ----------------------------------------------------------------------------
# Map cache for examiner overlays
# ----------------------------------------------------------------------------
def get_maps(key, images):
    cache = st.session_state.setdefault("map_cache", {})
    if key in cache:
        return cache[key]
    out = {}
    if images.get("cheque"):
        pil = Image.open(io.BytesIO(images["cheque"])).convert("RGB")
        susp, ela, noi = suspicion_map(pil)
        out["cheque_np"] = np.array(pil)
        out["susp"], out["ela"], out["noise"] = susp, ela, noi
    if images.get("ref") and images.get("q"):
        ref = Image.open(io.BytesIO(images["ref"])).convert("RGB")
        q = Image.open(io.BytesIO(images["q"])).convert("RGB")
        fa, fb = sig_features(ref), sig_features(q)
        out["ref_np"], out["q_np"] = np.array(ref), np.array(q)
        out["sigdiff"] = sig_diff_heat(fa, fb) if (fa and fb) else None
    cache[key] = out
    while len(cache) > 2:
        cache.pop(next(iter(cache)))
    return out

# ----------------------------------------------------------------------------
# Shared findings panels
# ----------------------------------------------------------------------------
def render_findings_panels(case, kp):
    f = case["findings"]
    images = case["images"]
    maps = get_maps(f"{kp}:{case.get('id', 'lab')}", images)

    if f["abstain"]:
        st.markdown('<div class="sf-note">⚠️ <b>Abstention / quality gate:</b> ' +
                    html.escape(" · ".join(f["abstain"])) + "</div>", unsafe_allow_html=True)

    if "cheque_np" in maps:
        section("Exhibit A · Cheque & forensic overlays")
        c1, c2, c3, c4 = st.columns([1, 1, 1, 1.4])
        show_boxes = c1.toggle("Tamper boxes", True, key=f"{kp}_boxes")
        show_ela = c2.toggle("Suspicion heat", True, key=f"{kp}_ela")
        show_noise = c3.toggle("Noise residual", False, key=f"{kp}_noise")
        cmap_name = c4.selectbox("Heat palette", list(CMAPS.keys()), key=f"{kp}_cmap")
        opacity = st.slider("Overlay intensity", 0.1, 0.9, 0.55, 0.05, key=f"{kp}_op")
        base = maps["cheque_np"].copy()
        lut = make_lut(cmap_name)
        if show_ela:
            base = overlay_heat(base, maps["susp"], lut, opacity)
        if show_noise:
            base = overlay_heat(base, maps["noise"], make_lut("Ocean"), opacity * 0.8)
        if show_boxes:
            for b in f["boxes"]:
                cv2.rectangle(base, (b["x"], b["y"]), (b["x"] + b["w"], b["y"] + b["h"]), (217, 69, 95), 2)
                cv2.putText(base, f"{b['region']} {b['score']:.2f}", (b["x"], max(14, b["y"] - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (163, 18, 53), 2)
        st.image(base, caption="Questioned cheque · overlays are evidence, not verdicts", **W)
    else:
        st.info("No full cheque image in this submission — signature-only analysis.")

    if "ref_np" in maps:
        section("Exhibit B · Signature comparison & difference heatmap")
        show_diff = st.toggle("Difference heatmap on questioned signature", True, key=f"{kp}_sigdiff")
        s1, s2, s3 = st.columns(3)
        s1.image(maps["ref_np"], caption="Reference (genuine specimen)", **W)
        s2.image(maps["q_np"], caption="Questioned signature", **W)
        if show_diff and maps.get("sigdiff") is not None:
            qheat = overlay_heat(maps["q_np"], maps["sigdiff"], make_lut(cmap_name if "cheque_np" in maps else "Magma"), opacity if "cheque_np" in maps else 0.6)
            s3.image(qheat, caption="Aligned stroke-difference heat", **W)
        else:
            s3.image(maps["q_np"], caption="Heatmap unavailable (quality gate)", **W)

    section("Model assessment · calibrated confidence & drivers")
    g1, g2 = st.columns([1, 1.6])
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=f["p_genuine"] * 100,
        number={"suffix": "%", "font": {"color": INK, "size": 34}},
        title={"text": "P(genuine signature)", "font": {"color": MUTED, "size": 13}},
        gauge={"axis": {"range": [0, 100], "tickcolor": MUTED},
               "bar": {"color": GOLD_HI, "thickness": 0.28},
               "bgcolor": "rgba(0,0,0,0)",
               "steps": [{"range": [0, 35], "color": "rgba(217,69,95,.35)"},
                         {"range": [35, 65], "color": "rgba(185,126,16,.32)"},
                         {"range": [65, 100], "color": "rgba(14,143,110,.32)"}],
               "threshold": {"line": {"color": "#FFFFFF", "width": 3}, "value": 50}}))
    gauge.update_layout(height=225, margin=dict(l=18, r=18, t=44, b=8),
                        paper_bgcolor="rgba(0,0,0,0)", font={"family": "IBM Plex Mono, monospace"})
    g1.plotly_chart(gauge, config={"displayModeBar": False}, **W)

    if f["contributions"]:
        items = sorted(f["contributions"].items(), key=lambda kv: kv[1], reverse=True)
        labels = [k for k, _ in items][::-1]
        vals = [v for _, v in items][::-1]
        bar = go.Figure(go.Bar(x=vals, y=labels, orientation="h",
                               marker=dict(color=vals[::-1], colorscale=[[0, GOLD], [1, RED]],
                                           line=dict(color=NAVY, width=0.5))))
        bar.update_layout(height=225, margin=dict(l=8, r=8, t=30, b=8),
                          title={"text": "What drove the distance score", "font": {"size": 13, "color": MUTED}},
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font={"family": "IBM Plex Mono, monospace", "color": INK, "size": 10},
                          xaxis=dict(gridcolor=GRID, title="weighted distance"))
        g2.plotly_chart(bar, config={"displayModeBar": False}, **W)
    else:
        g2.info("Feature contributions unavailable — signature quality gate abstained.")

    m1, m2, m3, m4 = st.columns(4)
    for col, k, v, d in [
        (m1, "Composite risk", f"{f['risk']:.0%}", "noisy-OR fusion"),
        (m2, "Forgery probability", f"{f['p_fake']:.0%}", "calibrated"),
        (m3, "Tamper suspicion", f"{f['tamper_score']:.2f}", "ELA + noise"),
        (m4, "Pipeline latency", f"{f['latency_ms']:.0f} ms", "measured, CPU"),
    ]:
        col.markdown(f'<div class="sf-card"><div class="k">{k}</div><div class="v">{v}</div>'
                     f'<div class="d">{d}</div></div>', unsafe_allow_html=True)

    section("Field OCR & cross-checks")
    rows = ""
    for c in f["checks"]:
        cls = {"PASS": "sf-checks-pass", "FAIL": "sf-checks-fail", "ABSTAIN": "sf-checks-abstain"}[c["status"]]
        rows += (f"<tr><td>{html.escape(c['name'])}</td>"
                 f"<td class='{cls}'>{c['status']}</td>"
                 f"<td>{html.escape(c['detail'])}</td>"
                 f"<td style='font-family:IBM Plex Mono,monospace'>{c['conf']:.2f}</td></tr>")
    st.markdown(f"<table class='sf-table'><tr><th>Check</th><th>Result</th><th>Detail</th><th>Conf</th></tr>{rows}</table>",
                unsafe_allow_html=True)
    if f.get("read"):
        with st.expander("Raw OCR reads"):
            st.json(f["read"])

    section("Evidence log (explainability)")
    for e in f["evidence"]:
        st.markdown(f"- {html.escape(e)}")
    if not f["evidence"]:
        st.caption("No anomalous evidence — all signals within genuine tolerance.")
    st.caption(f"Models: {f['model_versions']['signature']} · {f['model_versions']['forensics']} · "
               f"{f['model_versions']['ocr']} · seed {case.get('seed', 'n/a')}")

# ----------------------------------------------------------------------------
# Live dashboard fragments
# ----------------------------------------------------------------------------
@live_fragment
def frag_kpis():
    eng = get_engine()
    snap = eng.snapshot()
    thr = snap["controls"]["thr"]
    cases = snap["cases"]
    bands = [derive_status(c, thr) for c in cases]
    lat = [c["findings"]["latency_ms"] for c in cases]
    flagged = sum(b in ("FLAGGED", "FRAUD CONFIRMED") for b in bands)
    review = sum(b in ("REVIEW", "PENDING APPROVAL", "ESCALATED") for b in bands)
    cleared = sum(b in ("LIKELY GENUINE", "CLEARED (HUMAN)") for b in bands)
    avg = f"{np.mean(lat):.0f} ms" if lat else "—"
    p95 = f"{np.percentile(lat, 95):.0f} ms" if lat else "—"
    cards = [
        ("Cases processed", snap["total"], "cumulative this stream", GOLD),
        ("Fraud flagged", flagged, "advisory + confirmed", RED),
        ("Human review lane", review, "incl. pending approvals", AMBER),
        ("Genuine lane", cleared, "auto + human cleared", TEAL),
        ("Avg latency", avg, "per case, CPU", BLUE),
        ("p95 latency", p95, "measured live", VIOLET),
    ]
    html_cards = "".join(
        f'<div class="sf-card" style="border-left-color:{c}"><div class="k">{k}</div>'
        f'<div class="v">{v}</div><div class="d">{d}</div></div>' for k, v, d, c in cards)
    st.markdown(f'<div class="sf-cards">{html_cards}</div>', unsafe_allow_html=True)

@live_fragment
def frag_charts():
    eng = get_engine()
    snap = eng.snapshot()
    thr = snap["controls"]["thr"]
    cases = snap["cases"]
    if not cases:
        st.info("Stream is empty — resume the simulation or reseed from the sidebar.")
        return
    df = pd.DataFrame([{
        "ts": pd.to_datetime(c["ts"], utc=True),
        "band": derive_status(c, thr),
        "lat": c["findings"]["latency_ms"],
    } for c in cases])
    c1, c2, c3 = st.columns([1.6, 1, 1])
    bucket = df.copy()
    bucket["b"] = bucket["ts"].dt.floor("10s")
    end = pd.Timestamp.now(tz="UTC").floor("10s")
    idx = pd.date_range(end=end, periods=24, freq="10s")
    fig = go.Figure()
    for band, color in [("LIKELY GENUINE", TEAL), ("REVIEW", AMBER), ("FLAGGED", RED)]:
        sub = bucket[bucket["band"].isin([band, "CLEARED (HUMAN)"] if band == "LIKELY GENUINE"
                                        else [band, "FRAUD CONFIRMED"] if band == "FLAGGED"
                                        else [band, "PENDING APPROVAL", "ESCALATED"])]
        counts = sub.groupby("b").size().reindex(idx, fill_value=0)
        fig.add_trace(go.Scatter(x=idx, y=counts.values, name=band, mode="lines",
                                 stackgroup="one", line=dict(color=color, width=2)))
    fig.update_layout(height=260, title={"text": "Intake · last 4 minutes", "font": {"size": 13, "color": MUTED}},
                      margin=dict(l=8, r=8, t=34, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font={"family": "IBM Plex Mono, monospace", "size": 10, "color": INK},
                      legend=dict(orientation="h", y=-0.18), yaxis=dict(gridcolor=GRID),
                      xaxis=dict(gridcolor="rgba(255,255,255,.08)"))
    c1.plotly_chart(fig, config={"displayModeBar": False}, **W)

    band_counts = df["band"].value_counts()
    donut = go.Figure(go.Pie(labels=band_counts.index, values=band_counts.values, hole=0.62,
                             marker=dict(colors=[BAND_COLORS.get(b, MUTED) for b in band_counts.index],
                                         line=dict(color="#000000", width=2)),
                             textfont=dict(size=10)))
    donut.update_layout(height=260, title={"text": "Current case mix", "font": {"size": 13, "color": MUTED}},
                        margin=dict(l=8, r=8, t=34, b=8), paper_bgcolor="rgba(0,0,0,0)",
                        showlegend=False, font={"family": "IBM Plex Mono, monospace", "color": INK})
    c2.plotly_chart(donut, config={"displayModeBar": False}, **W)

    hist = go.Figure(go.Histogram(x=df["lat"], nbinsx=16, marker=dict(color=BLUE, line=dict(color=NAVY, width=0.6))))
    hist.update_layout(height=260, title={"text": "Latency distribution (ms)", "font": {"size": 13, "color": MUTED}},
                       margin=dict(l=8, r=8, t=34, b=8), paper_bgcolor="rgba(0,0,0,0)",
                       plot_bgcolor="rgba(0,0,0,0)", font={"family": "IBM Plex Mono, monospace", "size": 10, "color": INK},
                       yaxis=dict(gridcolor=GRID), xaxis=dict(gridcolor="rgba(255,255,255,.08)"))
    c3.plotly_chart(hist, config={"displayModeBar": False}, **W)

@live_fragment
def frag_benchmark():
    eng = get_engine()
    snap = eng.snapshot()
    thr = snap["controls"]["thr"]
    labeled = [c for c in snap["cases"] if c.get("truth")]
    if not labeled:
        st.caption("Live benchmark appears once labeled synthetic cases arrive.")
        return
    tp = fp = fn = tn = 0
    forged_n = forged_hit = 0
    tam_n = tam_hit = 0
    for c in labeled:
        t = c["truth"]
        actual = t["forged"] or t["tampered"]
        pred = c["findings"]["risk"] >= thr
        if actual and pred: tp += 1
        elif actual and not pred: fn += 1
        elif not actual and pred: fp += 1
        else: tn += 1
        if t["forged"]:
            forged_n += 1
            forged_hit += int(c["findings"]["p_fake"] >= 0.5)
        if t["tampered"] and t.get("box"):
            tam_n += 1
            tam_hit += int(any(iou((b["x"], b["y"], b["w"], b["h"]), t["box"]) > 0.12
                               for b in c["findings"]["boxes"]))
    n = len(labeled)
    acc = (tp + tn) / n
    rec = forged_hit / forged_n if forged_n else None
    hit = tam_hit / tam_n if tam_n else None
    far = fp / (fp + tn) if (fp + tn) else None
    def fmt(x): return f"{x:.0%}" if x is not None else "—"
    cards = [
        ("Flag accuracy", fmt(acc), f"n={n} labeled synthetic", TEAL),
        ("Forgery recall", fmt(rec), f"n={forged_n} forgeries", RED),
        ("Tamper box hit-rate", fmt(hit), f"IoU>0.12 · n={tam_n}", AMBER),
        ("False alarm rate", fmt(far), "clean genuine flagged", BLUE),
    ]
    st.markdown('<div class="sf-cards">' + "".join(
        f'<div class="sf-card" style="border-left-color:{c}"><div class="k">{k}</div>'
        f'<div class="v">{v}</div><div class="d">{d}</div></div>' for k, v, d, c in cards) + "</div>",
        unsafe_allow_html=True)
    st.caption("Measured live against synthetic ground truth at the current threshold — "
               "not a claim of real-world performance.")

@live_fragment
def frag_feed():
    eng = get_engine()
    snap = eng.snapshot()
    rows = snap["audit"][-9:][::-1]
    if not rows:
        st.caption("No activity yet.")
        return
    colors = {"INTAKE": BLUE, "FLAG": RED, "PROPOSE": VIOLET, "APPROVE": TEAL,
              "RETURN": AMBER, "REOPEN": AMBER, "RESET": MUTED, "UPLOAD": GOLD,
              "DENIED": RED, "ERROR": MUTED}
    html_rows = ""
    for r in rows:
        color = colors.get(r["action"], MUTED)
        html_rows += (f'<div class="sf-feedrow"><span class="t">{r["ts"][11:]}</span>'
                      f'{badge(r["action"], color)}'
                      f'<span><b>{html.escape(r["case"])}</b> · {html.escape(r["actor"])} — '
                      f'{html.escape(r["note"] or "")}</span></div>')
    st.markdown(html_rows, unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
def page_dashboard(user):
    hero("Command Deck")
    frag_kpis()
    section("Live throughput & risk mix")
    frag_charts()
    section("Live benchmark vs synthetic ground truth")
    frag_benchmark()
    c1, c2 = st.columns([1.5, 1])
    with c1:
        section("Activity feed")
        frag_feed()
    with c2:
        section("Model registry")
        assets = get_assets()
        dev = assets["calib"]["dev"]
        reg = pd.DataFrame([
            {"Component": "Signature verifier", "Engine": "stroke-dynamics proxy + logistic calibration", "Status": "ACTIVE"},
            {"Component": "Siamese CNN (ONNX)", "Engine": "planned upgrade path", "Status": "FALLBACK → baseline"},
            {"Component": "Alteration forensics", "Engine": "ELA + noise residuals", "Status": "ACTIVE"},
            {"Component": "Field OCR", "Engine": "glyph/word template matcher", "Status": "ACTIVE"},
        ])
        st.dataframe(reg, hide_index=True, **W)
        st.markdown(
            f'<div class="sf-note">🎯 <b>Calibration (measured at boot):</b> '
            f'{dev["n"]} synthetic dev pairs · AUROC <b>{dev["auroc"]:.3f}</b> · '
            f'ECE <b>{dev["ece"]:.3f}</b> · acc@0.5 <b>{dev["acc"]:.1%}</b> · seed {dev["seed"]}. '
            f'Synthetic-only validation — see Method & Trust.</div>', unsafe_allow_html=True)
    st.caption("Demo build · procedural CEDAR/GPDS-style synthetic data · classical CV baseline · "
               "AI proposes, qualified humans decide.")

def page_queue(user):
    hero("Case Queue")
    eng = get_engine()
    snap = eng.snapshot()
    thr = snap["controls"]["thr"]
    cases = snap["cases"][::-1]
    if not cases:
        st.info("The queue is empty. Resume the live stream or reseed from the sidebar.")
        if st.button("▶ Resume stream", type="primary"):
            eng.set_running(True)
            st.session_state["live_toggle"] = True
            st.rerun()
        return
    rows = []
    for c in cases:
        f = c["findings"]
        rows.append({"Case": c["id"], "Time (UTC)": c["ts"][11:], "Drawer": c["drawer"],
                     "Payee": c["payee"], "Risk": f["risk"], "P(forgery)": f["p_fake"],
                     "Tamper": f["tamper_score"], "Status": derive_status(c, thr),
                     "Origin": c["origin"], "Latency (ms)": f["latency_ms"]})
    df = pd.DataFrame(rows)
    c1, c2, c3 = st.columns([1.6, 1, 1])
    status_filter = c1.multiselect("Filter status", sorted(df["Status"].unique()),
                                   default=list(df["Status"].unique()), key="q_status")
    search = c2.text_input("Search drawer / payee / case", "", key="q_search")
    sort_by = c3.selectbox("Sort", ["Newest first", "Highest risk", "Slowest first"], key="q_sort")
    view = df[df["Status"].isin(status_filter)]
    if search:
        s = search.lower()
        view = view[view.apply(lambda r: s in r["Case"].lower() or s in r["Drawer"].lower()
                               or s in r["Payee"].lower(), axis=1)]
    if sort_by == "Highest risk":
        view = view.sort_values("Risk", ascending=False)
    elif sort_by == "Slowest first":
        view = view.sort_values("Latency (ms)", ascending=False)
    st.dataframe(view, hide_index=True, height=380,
                 column_config={"Risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=1, format="%.2f"),
                                "P(forgery)": st.column_config.NumberColumn(format="%.2f"),
                                "Tamper": st.column_config.NumberColumn(format="%.2f")}, **W)
    st.caption(f"{len(view)} of {len(df)} cases shown · statuses recompute live with the decision threshold.")
    c1, c2 = st.columns([2, 1])
    options = list(view["Case"])
    if options:
        pick = c1.selectbox("Open case in Examiner Workbench", options,
                            format_func=lambda cid: f"{cid} · {view.loc[view['Case']==cid,'Status'].iloc[0]} · risk {view.loc[view['Case']==cid,'Risk'].iloc[0]:.2f}",
                            key="q_pick")
        if c2.button("🔬 Open case", type="primary", **W):
            st.session_state["selected_case"] = pick
            st.session_state["nav"] = "Examiner Workbench"
            st.rerun()
    st.download_button("⬇ Export queue CSV", view.to_csv(index=False).encode(),
                       file_name="sf_queue.csv", mime="text/csv", **W)

def decision_panel(case, user):
    eng = get_engine()
    cid = case["id"]
    section("Human decision · maker-checker gate")
    st.markdown('<div class="sf-gate">⚖️ <b>AI proposes — humans decide.</b> '
                'No adverse customer action is executed by this system. A proposal (maker) '
                'must be approved by a different user in the Compliance Officer role (checker). '
                'Every step is sealed in the hash-chained audit trail.</div>', unsafe_allow_html=True)
    if case.get("final"):
        fin = case["final"]
        color = {"CLEAR": TEAL, "FRAUD": RED, "ESCALATE": BLUE}[fin["disp"]]
        st.markdown(f"**Sealed disposition:** {badge(fin['disp'], color)} · approved by "
                    f"**{html.escape(fin['by'])}** ({html.escape(fin['role'])}) at {fin['ts']} UTC",
                    unsafe_allow_html=True)
        if fin.get("note"):
            st.caption(f"Checker note: {fin['note']}")
        note = st.text_input("Reopen justification", key=f"reopen_note_{cid}", max_chars=200)
        if user["role"] in ("Compliance Officer", "Administrator"):
            if st.button("↩ Reopen case", key=f"reopen_{cid}"):
                ok, msg = eng.reopen(cid, user, note)
                (st.toast if ok else st.error)(msg, icon="↩") if ok else st.error(msg)
                if ok: st.rerun()
        else:
            st.caption("Reopening requires Compliance Officer or Administrator.")
        return
    if case.get("proposal"):
        p = case["proposal"]
        st.markdown(f"**Pending proposal:** {badge(p['disp'], VIOLET)} by **{html.escape(p['by'])}** "
                    f"({html.escape(p['role'])}) at {p['ts']} UTC", unsafe_allow_html=True)
        if p.get("note"):
            st.caption(f"Maker note: {p['note']}")
        if user["role"] == "Compliance Officer" and p["by_id"] != user["id"]:
            note = st.text_input("Checker note (optional)", key=f"chk_note_{cid}", max_chars=200)
            b1, b2 = st.columns(2)
            if b1.button("✅ Approve disposition", type="primary", key=f"appr_{cid}", **W):
                ok, msg = eng.approve(cid, user, True, note)
                if ok:
                    st.toast(msg, icon="✅"); st.rerun()
                else:
                    st.error(msg)
            if b2.button("↩ Return for rework", key=f"ret_{cid}", **W):
                ok, msg = eng.approve(cid, user, False, note)
                if ok:
                    st.toast(msg, icon="↩"); st.rerun()
                else:
                    st.error(msg)
        elif p["by_id"] == user["id"]:
            st.warning("Four-eyes rule: you created this proposal — a different Compliance Officer must approve it. Switch persona in the sidebar.")
        else:
            st.info("Awaiting a Compliance Officer (checker). Switch persona in the sidebar to complete the approval.")
        return
    if user["role"] in ("Analyst", "Administrator"):
        d1, d2 = st.columns([1.2, 1.6])
        disp = d1.radio("Proposed disposition", ["CLEAR", "FRAUD", "ESCALATE"],
                        format_func=lambda d: {"CLEAR": "Clear as genuine", "FRAUD": "Confirm fraud",
                                               "ESCALATE": "Escalate to senior examiner"}[d],
                        key=f"disp_{cid}")
        note = d2.text_input("Examiner rationale (recorded in audit)", key=f"note_{cid}", max_chars=200,
                             placeholder="e.g. tremor proxy + ELA hotspot on courtesy box consistent with rewrite")
        if st.button("🖋 Submit proposal (maker)", type="primary", key=f"prop_{cid}"):
            ok, msg = eng.propose(cid, user, disp, note)
            if ok:
                st.toast(msg, icon="🖋"); st.rerun()
            else:
                st.error(msg)
    else:
        st.caption(f"The {user['role']} role is read-only here. An Analyst must propose a disposition first.")

def page_examiner(user):
    hero("Examiner Workbench")
    eng = get_engine()
    snap = eng.snapshot()
    cases = snap["cases"][::-1]
    if not cases:
        st.info("No cases yet — resume the stream from the sidebar.")
        return
    ids = [c["id"] for c in cases]
    sel = st.session_state.get("selected_case")
    if sel not in ids:
        sel = ids[0]
        st.session_state["selected_case"] = sel
    idx = ids.index(sel)
    n1, n2, n3 = st.columns([1, 3, 1])
    if n1.button("← Newer", disabled=idx == 0, **W):
        st.session_state["selected_case"] = ids[idx - 1]; st.rerun()
    pick = n2.selectbox("Case", ids, index=idx,
                        format_func=lambda cid: cid, key="ex_pick", label_visibility="collapsed")
    if pick != sel:
        st.session_state["selected_case"] = pick; st.rerun()
    if n3.button("Older →", disabled=idx == len(ids) - 1, **W):
        st.session_state["selected_case"] = ids[idx + 1]; st.rerun()

    case = eng.get_case(sel)
    if case is None:
        st.info("Case rotated out of the live window — pick another.")
        return
    thr = snap["controls"]["thr"]
    band = derive_status(case, thr)
    f = case["findings"]
    st.markdown(f"### {case['id']} · {html.escape(case['drawer'])}")
    st.markdown(f"{badge(band, BAND_COLORS.get(band, MUTED))} &nbsp; {badge(case['origin'], GOLD)} "
                f"&nbsp; payee <b>{html.escape(case['payee'])}</b> · intake {case['ts']} UTC · "
                f"model advisory: <b>{html.escape(f.get('system_proposal', '—'))}</b>",
                unsafe_allow_html=True)
    render_findings_panels(case, "ex")
    decision_panel(case, user)

    section("Case audit slice")
    slice_rows = [r for r in snap["audit"] if r["case"] == sel]
    if slice_rows:
        st.dataframe(pd.DataFrame(slice_rows)[["seq", "ts", "actor", "role", "action", "note", "hash"]],
                     hide_index=True, height=180, **W)
    report = {"case_id": sel, "intake_ts": case["ts"], "origin": case["origin"],
              "drawer": case["drawer"], "payee": case["payee"],
              "findings": f, "proposal": case.get("proposal"), "final": case.get("final"),
              "audit": slice_rows,
              "disclaimer": "Synthetic demo evidence. Advisory only — not a legal or evidentiary determination."}
    st.download_button("⬇ Download case report (JSON)",
                       json.dumps(report, indent=2, default=str).encode(),
                       file_name=f"{sel}_report.json", mime="application/json", **W)

def page_lab(user):
    hero("Upload Lab · Hero Demo")
    st.markdown('<div class="sf-note">🧪 <b>Hero demo:</b> load a genuine pair, a skilled forgery, '
                'or an altered cheque — or upload your own images. Full forensic pipeline runs live '
                'on CPU; heatmaps explain every score.</div>', unsafe_allow_html=True)
    assets = get_assets()
    eng = get_engine()

    section("One-click demo pairs")
    b1, b2, b3 = st.columns(3)
    for col, key, label, icon in [
        (b1, "genuine", "Genuine pair", "✅"),
        (b2, "forged", "Skilled forgery", "🖋️"),
        (b3, "altered", "Altered cheque", "⚠️"),
    ]:
        if col.button(f"{icon} {label}", type="primary", **W):
            with st.spinner("Running full forensic pipeline…"):
                sample = dict(assets["samples"][key])
                sample["origin"] = "LAB"
                st.session_state["lab"] = sample
                st.session_state.pop("lab_added", None)
            st.toast(f"{label} analysed — evidence below.", icon=icon)

    section("Download specimen files (for the upload path)")
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇ Genuine cheque PNG", assets["samples"]["genuine"]["images"]["cheque"],
                       file_name="specimen_genuine.png", mime="image/png", **W)
    d2.download_button("⬇ Altered cheque PNG", assets["samples"]["altered"]["images"]["cheque"],
                       file_name="specimen_altered.png", mime="image/png", **W)
    d3.download_button("⬇ Reference signature PNG", assets["samples"]["genuine"]["images"]["ref"],
                       file_name="reference_signature.png", mime="image/png", **W)

    section("Upload your own images")
    u1, u2, u3 = st.columns(3)
    ref_file = u1.file_uploader("Reference signature", type=["png", "jpg", "jpeg"], key="up_ref")
    q_file = u2.file_uploader("Questioned signature", type=["png", "jpg", "jpeg"], key="up_q")
    ch_file = u3.file_uploader("Full cheque (optional)", type=["png", "jpg", "jpeg"], key="up_ch")

    def load_upload(f):
        if f is None:
            return None
        if f.size > 8 * 1024 * 1024:
            st.error(f"{f.name}: exceeds the 8 MB limit.")
            return None
        try:
            return Image.open(io.BytesIO(f.getvalue())).convert("RGB")
        except Exception:
            st.error(f"{f.name}: unreadable image file.")
            return None

    if st.button("🔍 Analyse uploads", type="primary", **W):
        ref_pil, q_pil, ch_pil = load_upload(ref_file), load_upload(q_file), load_upload(ch_file)
        if ref_pil is None and q_pil is None and ch_pil is None:
            st.warning("Provide at least a questioned signature or a cheque image.")
        else:
            with st.spinner("Preprocessing · signature proxy · ELA/noise · OCR cross-check…"):
                known = False
                layout, meta = None, None
                if ch_pil is not None:
                    w, h = ch_pil.size
                    if w >= 600 and abs(w / h - CHEQUE_W / CHEQUE_H) < 0.08:
                        ch_pil = ch_pil.resize((CHEQUE_W, CHEQUE_H))
                        base = assets["samples"]["genuine"]
                        layout, meta = base["layout"], dict(base["meta"])
                        known = True
                findings = analyze_images(ref_pil, q_pil, ch_pil, meta, layout,
                                          assets["tpl"], assets["calib"], known_layout=known)
                images = {"ref": png_bytes(ref_pil) if ref_pil else None,
                          "q": png_bytes(q_pil) if q_pil else None,
                          "cheque": png_bytes(ch_pil) if ch_pil else None}
                st.session_state["lab"] = {
                    "ts": now_iso(), "origin": "UPLOAD",
                    "drawer": meta["drawer"] if meta else "UNKNOWN DRAWER",
                    "payee": meta["payee"] if meta else "UNKNOWN PAYEE",
                    "amount_true": None, "meta": meta, "layout": layout,
                    "images": images, "findings": findings, "truth": None,
                    "proposal": None, "final": None, "seed": None,
                }
                st.session_state.pop("lab_added", None)
                if not known and ch_pil is not None:
                    st.info("Uploaded cheque does not match the demo layout — field OCR abstained and the case is routed to human review (graceful degradation).")

    lab = st.session_state.get("lab")
    if lab:
        section("Lab results")
        render_findings_panels(lab, "lab")
        c1, c2 = st.columns([1.4, 1])
        added = st.session_state.get("lab_added")
        if c1.button("📥 Send to review queue", type="primary", disabled=bool(added), key="lab_send", **W):
            cid = get_engine().add_manual(dict(lab), user)
            st.session_state["lab_added"] = cid
            st.toast(f"Case {cid} created in the review queue.", icon="📥")
            st.rerun()
        if added:
            c1.caption(f"Queued as {added} — open it in the Examiner Workbench.")
        c2.download_button("⬇ Download lab report (JSON)",
                           json.dumps({"findings": lab["findings"], "origin": lab["origin"],
                                       "ts": lab["ts"]}, indent=2, default=str).encode(),
                           file_name="sf_lab_report.json", mime="application/json", **W)

def page_audit(user):
    hero("Audit Trail")
    eng = get_engine()
    snap = eng.snapshot()
    rows = snap["audit"]
    section("Chain integrity")
    ok, n, tip = eng.verify_chain()
    if ok:
        st.markdown(f'<div class="sf-note">🔗 <b>Hash chain intact.</b> {n} events · '
                    f'tip <code>{str(tip)[:24]}…</code> · every consequential action is append-only '
                    f'and tamper-evident (SHA-256 chained).</div>', unsafe_allow_html=True)
    else:
        st.error(f"Chain broken at event #{n} — tampering detected.")
    c1, c2 = st.columns([1, 1])
    if c1.button("🛡 Verify chain now", type="primary", **W):
        ok, n, tip = eng.verify_chain()
        if ok:
            st.toast(f"Verified {n} events — chain intact.", icon="🛡")
        else:
            st.error(f"Verification failed at event #{n}.")
    c2.download_button("⬇ Export audit chain (JSON)",
                       json.dumps(rows, indent=2).encode(),
                       file_name="sf_audit_chain.json", mime="application/json", **W)

    makers = {}
    durations = []
    for r in rows:
        if r["action"] == "PROPOSE":
            makers[r["case"]] = r["ts"]
        elif r["action"] == "APPROVE" and r["case"] in makers:
            t1 = datetime.strptime(makers[r["case"]], "%Y-%m-%d %H:%M:%S")
            t2 = datetime.strptime(r["ts"], "%Y-%m-%d %H:%M:%S")
            durations.append((t2 - t1).total_seconds())
    if durations:
        st.caption(f"Measured maker→checker handling time: mean {np.mean(durations):.0f}s "
                   f"across {len(durations)} approved dispositions.")
    else:
        st.caption("Maker→checker handling time appears after the first approved disposition.")

    section("Event log")
    if not rows:
        st.info("No audit events yet.")
        return
    df = pd.DataFrame(rows)[::-1]
    f1, f2 = st.columns(2)
    actors = f1.multiselect("Actor", sorted(df["actor"].unique()), default=list(df["actor"].unique()), key="a_actor")
    actions = f2.multiselect("Action", sorted(df["action"].unique()), default=list(df["action"].unique()), key="a_action")
    view = df[df["actor"].isin(actors) & df["action"].isin(actions)]
    st.dataframe(view[["seq", "ts", "actor", "role", "action", "case", "note", "prev", "hash"]],
                 hide_index=True, height=420, **W)
    st.caption("Denied four-eyes attempts are logged as DENIED events — denials are audited too.")

def page_method(user):
    hero("Method & Trust")
    section("Pipeline")
    steps = ["Capture / upload", "Preprocess & register", "Signature stroke-dynamics proxy",
             "ELA + noise forensics", "Template OCR & cross-checks", "Calibrated fusion",
             "Abstain → human review", "Maker-checker approval", "Hash-chained audit"]
    st.markdown('<div class="sf-note">' + " &nbsp;→&nbsp; ".join(f"<b>{html.escape(s)}</b>" for s in steps) + "</div>",
                unsafe_allow_html=True)
    section("What is real in this demo")
    st.markdown("""
- **Every score is computed live** on procedurally generated cheques — nothing is hard-coded or pre-baked.
- **Signature verification** uses a stroke-dynamics proxy (occupancy layout, projection profiles, Hu moments,
  pen-pressure/stroke-width statistics, slant, tremor index, aspect) fused into a distance, then
  **calibrated with a logistic fit on 80 synthetic dev pairs at boot** (AUROC/ECE shown on the Command Deck are measured).
- **Alteration forensics** uses genuine Error-Level Analysis plus local noise-residual deviation. Tampered
  regions are pasted *after* the base JPEG compression pass, so double-compression artefacts are physically present.
- **OCR** is a classical glyph/word template matcher over the demo layout, with real cross-checks:
  courtesy vs legal amount (words→number parser), payee vs standing instructions, **ABA routing checksum**,
  date sanity, and glyph-font consistency (rewrites in a different family are flagged).
- **Dataset protocol** mirrors CEDAR/GPDS: fixed genuine reference per identity, genuine jitter samples,
  skilled forgeries (parameter perturbation + tremor) and random forgeries. Ingesting the real CEDAR/GPDS
  archives is a roadmap item — this build ships fully offline, licence-clean synthetic specimens.
""")
    section("Honest limitations")
    st.markdown("""
- Validation is **synthetic-only**; no claim of real-world accuracy is made or implied.
- The signature engine is a **classical baseline**, not a trained Siamese network. The Siamese/ONNX path
  is the planned upgrade; the registry shows it as *fallback → baseline*.
- OCR is layout-bound: arbitrary cheque layouts trigger **abstention and human routing**, not guesses.
- ELA is sensitive to re-compression history; heatmaps are **evidence for examiners, not verdicts**.
- This tool has **no legal evidentiary weight** and executes no adverse action: every consequential
  disposition passes a maker-checker human gate and is sealed in the audit chain.
""")
    section("Compliance mapping (banking)")
    comp = pd.DataFrame([
        {"Control": "Maker-checker (four-eyes)", "Where": "decision panel + Engine.approve()", "Evidence": "DENIED events on self-approval attempts"},
        {"Control": "Immutable audit trail", "Where": "SHA-256 hash-chained append-only log", "Evidence": "Audit Trail page · verify button"},
        {"Control": "Human approval for adverse decisions", "Where": "system outputs advisory flags only", "Evidence": "no FRAUD state without Compliance approval"},
        {"Control": "Data minimisation / privacy", "Where": "synthetic identities only; no PII stored", "Evidence": "all names are fictional entities"},
        {"Control": "Model-risk documentation (SR 11-7 style)", "Where": "this page + measured calibration metrics", "Evidence": "boot dev-set AUROC / ECE / acc"},
        {"Control": "Explainability", "Where": "feature contributions, heatmaps, evidence log", "Evidence": "every case report JSON"},
    ])
    st.dataframe(comp, hide_index=True, **W)
    section("Roadmap")
    road = pd.DataFrame([
        {"Item": "Siamese CNN verifier exported to ONNX Runtime (CPU)", "Status": "planned"},
        {"Item": "CEDAR / GPDS-synthetic ingestion with licence + checksum capture", "Status": "planned"},
        {"Item": "Active learning from examiner corrections", "Status": "planned"},
        {"Item": "Drift monitoring on input image statistics", "Status": "planned"},
        {"Item": "PostgreSQL + object storage migration", "Status": "planned"},
    ])
    st.dataframe(road, hide_index=True, **W)

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
def sidebar():
    eng = get_engine()
    with st.sidebar:
        st.markdown('<div class="sf-brand">🖋️ SignatureForensics<small>CHEQUE VERIFIER · SF-76</small></div>',
                    unsafe_allow_html=True)
        st.divider()
        persona_idx = st.selectbox("Signed in as", range(len(PERSONAS)),
                                 format_func=lambda i: f"{PERSONAS[i]['name']} — {PERSONAS[i]['role']}",
                                 key="persona_idx")
        user = PERSONAS[persona_idx]
        st.caption(ROLE_CAPS[user["role"]])
        st.divider()
        st.markdown("**🎛 Live simulation controls**")
        running = st.toggle("Stream running", value=eng.running, key="live_toggle")
        eng.set_running(running)
        rate = st.slider("Intake rate (cases/min)", 2, 30, int(eng.controls["rate"]), key="ctl_rate")
        prev = st.slider("Forgery prevalence", 0.10, 0.70, float(eng.controls["prevalence"]), 0.05, key="ctl_prev")
        tamp = st.slider("Alteration prevalence", 0.0, 0.50, float(eng.controls["tamper_rate"]), 0.02, key="ctl_tamp")
        noise = st.slider("Capture noise σ", 0, 8, int(eng.controls["noise"]), key="ctl_noise")
        blur = st.toggle("Capture blur", value=bool(eng.controls["blur"]), key="ctl_blur")
        thr = st.slider("Decision threshold (risk)", 0.30, 0.85, float(eng.controls["thr"]), 0.01, key="ctl_thr")
        eng.controls.update({"rate": rate, "prevalence": prev, "tamper_rate": tamp,
                             "noise": noise, "blur": blur, "thr": thr})
        st.caption("Threshold reclassifies the whole queue instantly. Capture settings apply to new arrivals.")
        seed = st.number_input("Dataset seed", 1, 99999, value=int(eng.seed), step=1, key="ctl_seed")
        confirm = st.checkbox("Confirm reset", key="ctl_confirm")
        if st.button("♻ Reseed & reset stream", disabled=not confirm, **W):
            with st.spinner("Reseeding deterministic stream…"):
                eng.reset(int(seed), user)
            st.session_state["live_toggle"] = True
            st.session_state["ctl_confirm"] = False
            st.session_state.pop("selected_case", None)
            st.toast(f"Stream reseeded with seed {int(seed)}.", icon="♻")
            st.rerun()
        st.divider()
        st.radio("Navigate", NAV, format_func=lambda p: f"{NAV_ICONS[NAV.index(p)]}  {p}", key="nav")
        st.divider()
        st.caption("Synthetic demo data · classical CV baseline · no API keys · CPU-only. "
                   "AI proposes; qualified humans decide.")
    return user

# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="SignatureForensics Cheque Verifier", page_icon="🖋️",
                       layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    if "nav" not in st.session_state:
        st.session_state["nav"] = NAV[0]
    user = sidebar()
    page = st.session_state["nav"]
    if st.button("↻ Refresh now", key="global_refresh"):
        st.rerun()
    if page == "Command Deck":
        page_dashboard(user)
    elif page == "Case Queue":
        page_queue(user)
    elif page == "Examiner Workbench":
        page_examiner(user)
    elif page == "Upload Lab":
        page_lab(user)
    elif page == "Audit Trail":
        page_audit(user)
    else:
        page_method(user)

if __name__ == "__main__":
    main()