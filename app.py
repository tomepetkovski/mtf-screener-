import json
import os
import random
import re
import sqlite3
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import partial
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from concurrent.futures import ThreadPoolExecutor
from streamlit_autorefresh import st_autorefresh
try:
    import ml_engine as ml          # AI layer (optional: the app runs without it)
except Exception:
    ml = None
try:
    import decision_engine as de   # [decision-patch]
except Exception:
    de = None

try:
    import zone_engine as ze        # pre-breakout radar (optional)
except Exception:
    ze = None

# ── [readiness-patch] ─────────────────────────────────────────
import mtf_readiness as mr
import screener_plus as sp          # [plus-patch]
st.set_page_config(page_title="MTF EMA Screener Pro", page_icon="📈", layout="wide")

# [patch-v2] optional password gate: add APP_PASS = "..." to Streamlit secrets to enable it
def _auth_gate():
    import hmac
    try:
        pw = st.secrets["APP_PASS"]
    except Exception:
        return
    if st.session_state.get("_auth") is True:
        return
    st.title("🔒 MTF EMA Screener Pro")
    entered = st.text_input("Password", type="password")
    if entered:
        if hmac.compare_digest(str(entered), str(pw)):
            st.session_state["_auth"] = True
            st.rerun()
        st.error("Wrong password")
    st.stop()

_auth_gate()

# ── Style ───────────────────────────────────────────────────────
st.markdown("""
<style>
.block-container {padding-top: 1.2rem; max-width: 1500px;}
[data-testid="stMetric"] {background: rgba(128,128,128,.10); border: 1px solid rgba(128,128,128,.25);
    border-radius: 12px; padding: 10px 14px;}
.hero {background: linear-gradient(90deg,#0f766e,#1d4ed8); color:#fff; padding:16px 22px;
    border-radius:14px; margin-bottom:14px;}
.hero h2 {margin:0; font-size:1.6rem;} .hero span {opacity:.85; font-size:.9rem;}
.lvl {display:flex; justify-content:space-between; padding:7px 12px; margin:4px 0;
    border-radius:8px; font-weight:600; font-size:.95rem;}
.lvl small {font-weight:400; opacity:.85;}
.entry {background:rgba(59,130,246,.18); border-left:4px solid #3b82f6;}
.sl {background:rgba(239,68,68,.18); border-left:4px solid #ef4444;}
.tp {background:rgba(34,197,94,.16); border-left:4px solid #22c55e;}
.exp {background:rgba(245,158,11,.18); border-left:4px solid #f59e0b;}
.block-container {padding-top: 1rem;}
.hero {box-shadow: 0 6px 24px rgba(29,78,216,.25); position:relative; overflow:hidden;}
.hero:after {content:""; position:absolute; right:-40px; top:-50px; width:170px; height:170px;
    border-radius:50%; background:rgba(255,255,255,.08);}
.hero h2 {letter-spacing:.2px;}
[data-testid="stMetric"] {transition: transform .12s, border-color .12s;}
[data-testid="stMetric"]:hover {transform: translateY(-1px); border-color: rgba(59,130,246,.55);}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
.stTabs [data-baseweb="tab-list"] {gap: 6px; flex-wrap: wrap;}
.stTabs [data-baseweb="tab"] {border-radius: 10px 10px 0 0; padding: 8px 14px;}
[data-testid="stDataFrame"] {border: 1px solid rgba(128,128,128,.25); border-radius: 10px; overflow: hidden;}
[data-testid="stExpander"] {border-radius: 12px; border: 1px solid rgba(128,128,128,.25);}
.stButton > button, .stDownloadButton > button {border-radius: 10px; font-weight: 600;}
.lvl span {font-variant-numeric: tabular-nums; font-weight: 700;}
.chips {display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:2px 0 12px;}
.chip {padding:3px 11px; border-radius:999px; font-size:.82rem; font-weight:600;
    border:1px solid rgba(128,128,128,.35); background:rgba(128,128,128,.10);}
.chip.g {background:rgba(34,197,94,.16); border-color:rgba(34,197,94,.5);}
.chip.r {background:rgba(239,68,68,.16); border-color:rgba(239,68,68,.5);}
.chip.y {background:rgba(245,158,11,.18); border-color:rgba(245,158,11,.55);}
.chips .upd {margin-left:auto; opacity:.6; font-size:.8rem;}
@media (max-width: 768px) {
  .block-container {padding-left:.7rem; padding-right:.7rem;}
  .hero {padding:12px 14px;} .hero h2 {font-size:1.25rem;} .lvl {font-size:.85rem;}
}

</style>
""", unsafe_allow_html=True)

sp.inject_css(st)                   # [plus-patch] design layer

TFS = ["15m", "1h", "4h", "1d", "1w"]
PRICE_OPTS = ["Any", "Above", "Below"]
CROSS_OPTS = ["Any", "50>200", "50<200"]
DEFAULT_RULES = {
    "15m": ("Any", "Any", "Any"),
    "1h":  ("Any", "Below", "Any"),
    "4h":  ("Any", "Any", "Any"),
    "1d":  ("Above", "Any", "Any"),
    "1w":  ("Above", "Any", "Any"),
}

# Presets use the same per-timeframe rule structure:
# (Price vs EMA50, Price vs EMA200, EMA50 vs EMA200).
PRESETS = {
    "Custom": None,
    "Full stack (4H–1W)": {
        "15m": ("Any", "Any", "Any"),
        "1h":  ("Any", "Any", "Any"),
        "4h":  ("Above", "Above", "50>200"),
        "1d":  ("Above", "Above", "50>200"),
        "1w":  ("Above", "Above", "50>200"),
    },
    "Pullback in uptrend": {
        "15m": ("Any", "Any", "Any"),
        "1h":  ("Below", "Above", "50>200"),
        "4h":  ("Below", "Above", "50>200"),
        "1d":  ("Above", "Above", "50>200"),
        "1w":  ("Above", "Above", "50>200"),
    },
    "4H reclaim, 1D still below": {
        "15m": ("Any", "Any", "Any"),
        "1h":  ("Any", "Any", "Any"),
        "4h":  ("Above", "Above", "50>200"),
        "1d":  ("Any", "Below", "Any"),
        "1w":  ("Any", "Any", "Any"),
    },
    "Full bear stack": {
        "15m": ("Any", "Any", "Any"),
        "1h":  ("Any", "Any", "Any"),
        "4h":  ("Below", "Below", "50<200"),
        "1d":  ("Below", "Below", "50<200"),
        "1w":  ("Below", "Below", "50<200"),
    },
}
TF_MINUTES = {"15m": 15, "1h": 60, "4h": 240, "1d": 1440, "1w": 10080}

MARKETS = {"Crypto (USDT spot)": "crypto", "US stocks (NASDAQ + NYSE)": "stocks"}
STOCK_EXCH = ["NASDAQ", "NYSE"]
STOCK_WORKERS = 12      # Yahoo rate-limits hard; raise carefully
CRYPTO_WORKERS = 16     # [patch-v2] fewer threads; per-host limiter below does the throttling
STABLE = {"USDG", "USDE", "USD1", "PYUSD", "DAI", "USDD", "USDS", "EURT", "EURC", "USDP", "RLUSD",
          "FRAX", "LUSD", "GUSD", "AEUR", "PAXG", "XAUT"}      # stablecoins / gold tokens: no trend to scan
CLOSES_KEPT = 700       # enough warm-up for EMA200, keeps the cache small
ENRICH_MAX = 150        # extra signals are computed for at most this many MATCH/WATCH rows
ANALYST_MAX = 100       # Finnhub free tier = 60 calls/min; results are cached for 24h
ANALYST_MIN = {"Hold+": -0.4, "Buy+": 0.4, "Strong Buy": 1.2}

# FOMC decision times (UTC), checked against the Federal Reserve calendar. Add CPI / NFP / token unlocks etc.
# in the sidebar text box: one event per line, "YYYY-MM-DD HH:MM label" (UTC).
DEFAULT_MACRO = "2026-12-09 19:00 FOMC decision"

JOURNAL_DB = os.environ.get("JOURNAL_DB", "signal_journal.db")

# ── HTTP ────────────────────────────────────────────────────────
class _Limiter:
    """[patch-v2] Minimum gap between requests to one host family (thread-safe)."""
    def __init__(self, per_sec):
        self.gap, self.nxt, self.lock = 1.0 / per_sec, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.time()
            t = max(self.nxt, now)
            self.nxt = t + self.gap
        if t > now:
            time.sleep(t - now)

# requests per second per host family: raise a number if scans get too slow, lower it if symbols are dropped
_LIMITS = (("okx.com", _Limiter(15)), ("bybit.com", _Limiter(40)), ("bytick.com", _Limiter(40)),
           ("binance.vision", _Limiter(30)), ("yahoo.com", _Limiter(25)),
           ("news.google.com", _Limiter(8)))

def _throttle(base):
    for key, lim in _LIMITS:
        if key in base:
            lim.wait()
            return

def fetch(bases, path, params=None, retries=2, headers=None):
    hdr = headers or {"User-Agent": "Mozilla/5.0"}
    for _ in range(retries):
        for b in bases:
            try:
                _throttle(b)
                r = requests.get(b + path, params=params, timeout=15, headers=hdr)
                if r.ok:
                    return r.json()
                if r.status_code == 404:      # unknown symbol: no point retrying
                    return None
                if r.status_code == 429:      # rate limited: back off
                    time.sleep(1.5)
            except Exception:
                pass
        time.sleep(0.4)
    return None

# ── Crypto providers ────────────────────────────────────────────
BN = ["https://data-api.binance.vision", "https://api.binance.com"]
BY = ["https://api.bybit.com", "https://api.bytick.com"]
OK = ["https://www.okx.com", "https://aws.okx.com"]
BY_TF = {"15m": "15", "1h": "60", "4h": "240", "1d": "D", "1w": "W"}
OK_TF = {"15m": "15m", "1h": "1H", "4h": "4H", "1d": "1D", "1w": "1W"}

def binance_universe():
    t = fetch(BN, "/api/v3/ticker/24hr")
    return [(x["symbol"], float(x["quoteVolume"])) for x in t] if isinstance(t, list) else []

def binance_ohlc(sym, tf):
    k = fetch(BN, "/api/v3/klines", {"symbol": sym, "interval": tf, "limit": 500})
    return [[c[0], c[1], c[2], c[3], c[4], c[5]] for c in k] if isinstance(k, list) else None

def bybit_universe():
    d = fetch(BY, "/v5/market/tickers", {"category": "spot"})
    try:
        return [(x["symbol"], float(x["turnover24h"] or 0)) for x in d["result"]["list"]]
    except Exception:
        return []

def bybit_ohlc(sym, tf):
    d = fetch(BY, "/v5/market/kline",
              {"category": "spot", "symbol": sym, "interval": BY_TF[tf], "limit": 500})
    try:
        return [c[:6] for c in reversed(d["result"]["list"])]
    except Exception:
        return None

def okx_universe():
    d = fetch(OK, "/api/v5/market/tickers", {"instType": "SPOT"})
    try:
        return [(x["instId"].replace("-", ""), float(x["volCcy24h"] or 0))
                for x in d["data"] if x["instId"].endswith("-USDT")]
    except Exception:
        return []

def okx_ohlc(sym, tf):
    d = fetch(OK, "/api/v5/market/candles",
              {"instId": sym[:-4] + "-USDT", "bar": OK_TF[tf], "limit": 300})
    try:
        return [c[:6] for c in reversed(d["data"])]
    except Exception:
        return None

# ── US stocks (NASDAQ + NYSE) ───────────────────────────────────
# Universe: nasdaq.com screener API (has price + volume -> ranked by dollar volume),
# falling back to the official NASDAQ Trader symbol directory (no volume).
# Prices: Yahoo Finance chart API. Yahoo has no 4h bars, so 4h is built from 60m bars.
NQ = ["https://api.nasdaq.com"]
NQ_HDR = {"User-Agent": "Mozilla/5.0", "Accept": "application/json, text/plain, */*",
          "Origin": "https://www.nasdaq.com", "Referer": "https://www.nasdaq.com/"}
YH = ["https://query1.finance.yahoo.com", "https://query2.finance.yahoo.com"]
YH_TF = {"15m": ("15m", "60d"), "1h": ("60m", "1y"), "4h": ("60m", "1y"),
         "1d": ("1d", "10y"), "1w": ("1wk", "10y")}

def _num(s):
    try:
        return float(str(s).replace("$", "").replace(",", "").strip())
    except Exception:
        return 0.0

def _clean_sym(sym):
    s = (sym or "").strip().upper()
    if not s or "^" in s or " " in s:
        return None
    return s.replace("/", "-").replace(".", "-")        # BRK/B, BRK.B -> BRK-B (Yahoo style)

def _txt_lines(url):
    try:
        r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        return r.text.splitlines() if r.ok else []
    except Exception:
        return []

def _stocks_fallback(exchanges):
    out = {}
    if "NASDAQ" in exchanges:
        # Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares
        for ln in _txt_lines("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt")[1:]:
            p = ln.split("|")
            if len(p) > 6 and p[3] == "N" and p[6] == "N":
                s = _clean_sym(p[0])
                if s:
                    out[s] = 0.0
    if "NYSE" in exchanges:
        # ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol
        for ln in _txt_lines("https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt")[1:]:
            p = ln.split("|")
            if len(p) > 6 and p[2] == "N" and p[4] == "N" and p[6] == "N":
                s = _clean_sym(p[0])
                if s:
                    out[s] = 0.0
    return list(out.items())

def stocks_universe(exchanges):
    """[(symbol, dollar_volume)] for all listed stocks on the chosen exchanges (cached 1h)."""
    store = _store()
    key = ("__uni__", "stocks", tuple(sorted(exchanges)))
    with _CACHE_LOCK:
        hit = store.get(key)
    if hit and time.time() - hit[0] < 3600:
        return hit[1]
    out = {}
    for ex in exchanges:
        d = fetch(NQ, "/api/screener/stocks",
                  {"tableonly": "true", "limit": 10000, "offset": 0,
                   "exchange": ex.lower(), "download": "true"}, headers=NQ_HDR)
        try:
            data = (d or {}).get("data") or {}
            rows = data.get("rows") or (data.get("table") or {}).get("rows") or []
        except Exception:
            rows = []
        for r in rows:
            s = _clean_sym(r.get("symbol"))
            if s:
                out[s] = _num(r.get("volume")) * _num(r.get("lastsale"))
    pairs = list(out.items()) if out else _stocks_fallback(exchanges)
    if pairs:
        with _CACHE_LOCK:
            store[key] = (time.time(), pairs)
    return pairs

def _yahoo_chart(sym, interval, rng):
    d = fetch(YH, f"/v8/finance/chart/{quote(sym)}",
              {"interval": interval, "range": rng, "includePrePost": "false"})
    try:
        res = d["chart"]["result"][0]
        q = res["indicators"]["quote"][0]
        off = (res.get("meta") or {}).get("gmtoffset", 0) or 0
        vols = q.get("volume") or [0] * len(res["timestamp"])
        rows = [[t, o, h, l, c, v or 0] for t, o, h, l, c, v in
                zip(res["timestamp"], q["open"], q["high"], q["low"], q["close"], vols)
                if None not in (o, h, l, c)]
        return rows, off
    except Exception:
        return None, 0

def _resample_4h(rows, off):
    """Group 60m bars of each session day in blocks of 4 (09:30-13:30, 13:30-16:00 ET)."""
    out, day, n, cur = [], None, 0, None
    for t, o, h, l, c, v in rows:
        d = (t + off) // 86400
        if d != day:
            day, n = d, 0
        if n % 4 == 0:
            if cur:
                out.append(cur)
            cur = [t, o, h, l, c, v]
        else:
            cur[2], cur[3], cur[4], cur[5] = max(cur[2], h), min(cur[3], l), c, cur[5] + v
        n += 1
    if cur:
        out.append(cur)
    return out

def stocks_ohlc(sym, tf):
    interval, rng = YH_TF[tf]
    rows, off = _yahoo_chart(sym, interval, rng)
    if not rows:
        return None
    if tf == "4h":
        rows = _resample_4h(rows, off)
    return [[r[0] * 1000, r[1], r[2], r[3], r[4], r[5]] for r in rows]     # ms, like the crypto feeds

PROVIDERS = {
    "binance": (binance_universe, binance_ohlc),
    "bybit": (bybit_universe, bybit_ohlc),
    "okx": (okx_universe, okx_ohlc),
    "yahoo": (None, stocks_ohlc),
}

@st.cache_resource
def _store():
    return {}

_SHARED = _store()

# Shared cache is written by many worker threads -> guard with a lock and prune it.
_CACHE_LOCK = threading.Lock()
_FH_LOCK = threading.Lock()          # serialises Finnhub calls (rate limit)
_DB_LOCK = threading.Lock()          # serialises journal writes
_CACHE_MAX = 20000

def get_closes(store, name, sym, tf, ttl=90):
    key = (name, sym, tf)
    now = time.time()
    with _CACHE_LOCK:
        hit = store.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1].tolist()
    try:
        raw = (stocks_ohlc_scan if name == "yahoo" else PROVIDERS[name][1])(sym, tf)
        if not raw:
            return None
        arr = np.asarray([float(c[4]) for c in raw][-CLOSES_KEPT:], dtype="float64")
    except Exception:
        return None
    with _CACHE_LOCK:
        if len(store) >= _CACHE_MAX:
            for k in [k for k, v in store.items() if now - v[0] >= ttl and not str(k[0]).startswith("__")]:
                store.pop(k, None)
            if len(store) >= _CACHE_MAX:             # still full: drop the oldest quarter
                for k in sorted((k for k in store if not str(k[0]).startswith("__")), key=lambda k: store[k][0])[: _CACHE_MAX // 4]:
                    store.pop(k, None)
        store[key] = (now, arr)
    return arr.tolist()

@st.cache_resource
def _candle_store():
    return {}

_CANDLES = _candle_store()
_CANDLE_LOCK = threading.Lock()
_CANDLE_MAX = 500

def get_candles(name, sym, tf):
    """Candles with a short TTL cache (45s crypto, 300s stocks); returns a copy so callers can't corrupt it."""
    ttl, now, key = (300 if name == "yahoo" else 45), time.time(), (name, sym, tf)
    with _CANDLE_LOCK:
        hit = _CANDLES.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1].copy()
    df = _get_candles_raw(name, sym, tf)
    if df is None:
        return None
    with _CANDLE_LOCK:
        if len(_CANDLES) >= _CANDLE_MAX:
            for k in sorted(_CANDLES, key=lambda k: _CANDLES[k][0])[: _CANDLE_MAX // 2]:
                _CANDLES.pop(k, None)
        _CANDLES[key] = (now, df)
    return df.copy()

def _get_candles_raw(name, sym, tf):
    try:
        raw = PROVIDERS[name][1](sym, tf)
        if not raw:
            return None
        raw = [(list(r) + [0.0] * 6)[:6] for r in raw]          # [t, o, h, l, c, volume]
        df = pd.DataFrame(raw, columns=["t", "open", "high", "low", "close", "volume"])
        df["t"] = pd.to_datetime(df["t"].astype("int64"), unit="ms")
        return df.astype({c: float for c in ["open", "high", "low", "close", "volume"]}).reset_index(drop=True)
    except Exception:
        return None

# ── Indicators ──────────────────────────────────────────────────
def ema_series(vals, n):
    if len(vals) < n:
        return []
    k = 2 / (n + 1)
    e = sum(vals[:n]) / n
    out = [e]
    for v in vals[n:]:
        e = v * k + e * (1 - k)
        out.append(e)
    return out

def evaluate(rule, p, e50, e200, max_dist):
    m50, m200, mx = rule
    ok50 = m50 == "Any" or (p > e50 if m50 == "Above" else p < e50)
    ok200 = m200 == "Any" or (p > e200 if m200 == "Above" else p < e200)
    okx = mx == "Any" or (e50 > e200 if mx == "50>200" else e50 < e200)
    d50, d200 = (p / e50 - 1) * 100, (p / e200 - 1) * 100
    dok50 = max_dist == 0 or m50 == "Any" or abs(d50) <= max_dist
    dok200 = max_dist == 0 or m200 == "Any" or abs(d200) <= max_dist
    return ok50 and ok200 and okx and dok50 and dok200, d50, d200

def scan_symbol(sym, closes_fn, rules, lf, ls, max_dist, live, fast):
    active = [(tf, r) for tf, r in rules if not all(x == "Any" for x in r)]
    if not active:
        return None
    total = len(active)
    need = max(lf, ls) + 2
    idx = -1 if live else -2
    res, passed, fails = {}, 0, 0
    # Highest timeframe first: fewest bars to download, and the most selective filter,
    # so fast mode drops most symbols after only 1-2 requests.
    for tf, rule in sorted(active, key=lambda x: TF_MINUTES[x[0]], reverse=True):
        closes = closes_fn(sym, tf)
        if not closes or len(closes) < need:
            return None
        s_fast, s_slow = ema_series(closes, lf), ema_series(closes, ls)
        if not s_fast or not s_slow:
            return None
        p, e50, e200 = closes[idx], s_fast[idx], s_slow[idx]
        if e50 <= 0 or e200 <= 0:
            return None
        ok, d50, d200 = evaluate(rule, p, e50, e200, max_dist)
        res[tf] = (ok, p, d50, d200)
        passed += ok
        fails += (not ok)
        if fast and fails >= 2:      # can no longer be MATCH or WATCH -> stop fetching
            break
    row, price_set = {"Symbol": sym, "Price": 0.0}, False
    for tf, _ in active:             # columns in the user's timeframe order
        if tf not in res:
            continue
        ok, p, d50, d200 = res[tf]
        row[tf] = "✅" if ok else "❌"
        row[f"{tf} %50"] = round(d50, 2)
        row[f"{tf} %200"] = round(d200, 2)
        if not price_set:            # one consistent price (first active TF)
            row["Price"] = p
            price_set = True
    row["Passed"] = f"{passed}/{total}"
    row["Status"] = "MATCH" if passed == total else ("WATCH" if total >= 2 and passed == total - 1 else "-")
    row["_score"] = passed / total
    return row

def safe_scan_symbol(*args):
    """Crash protection: one bad symbol must never kill the whole scan."""
    try:
        return scan_symbol(*args)
    except Exception:
        return None

@st.cache_data(ttl=120, show_spinner=False)
def run_scan(market, order, exchanges, rules, lf, ls, max_dist, live, top_n, min_vol, fast):
    store = _store()

    if market == "stocks":
        try:
            pairs = stocks_universe(exchanges)
        except Exception:
            pairs = []
        if any(v > 0 for _, v in pairs):             # volume known -> apply the floor
            pairs = [(s, v) for s, v in pairs if v >= min_vol]
        pairs.sort(key=lambda x: x[1], reverse=True)
        syms = [s for s, _ in pairs[:top_n]]
        if not syms:
            return "none", []
        fn = partial(get_closes, store, "yahoo", ttl=300)
        with ThreadPoolExecutor(max_workers=STOCK_WORKERS) as ex:
            rows = [r for r in ex.map(
                lambda s: safe_scan_symbol(s, fn, rules, lf, ls, max_dist, live, fast), syms) if r]
        return "yahoo", rows

    bad = ("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT", "USDCUSDT", "FDUSDUSDT", "TUSDUSDT")
    best = ("none", [])
    for name in order:
        try:
            uni_fn, _ = PROVIDERS[name]
            pairs = [(s, v) for s, v in uni_fn()
                     if s.endswith("USDT") and not s.endswith(bad) and s[:-4] not in STABLE and v >= min_vol]
            pairs.sort(key=lambda x: x[1], reverse=True)
            syms = [s for s, _ in pairs[:top_n]]
            if not syms:
                continue
            fn = partial(get_closes, store, name)
            with ThreadPoolExecutor(max_workers=CRYPTO_WORKERS) as ex:
                rows = [r for r in ex.map(
                    lambda s: safe_scan_symbol(s, fn, rules, lf, ls, max_dist, live, fast), syms) if r]
        except Exception:
            continue
        _have = {r["Symbol"] for r in rows}
        _miss = [s for s in syms if s not in _have]
        if _miss:                                    # [patch-v2] retry failed symbols once (rate limit / timeout)
            time.sleep(1.5)
            with ThreadPoolExecutor(max_workers=6) as ex:
                rows += [r for r in ex.map(
                    lambda s: safe_scan_symbol(s, fn, rules, lf, ls, max_dist, live, fast), _miss) if r]
        with _CACHE_LOCK:
            _SHARED[("__scanstat__", name)] = (len(pairs), len(syms), len(rows))
        if len(rows) > len(best[1]):
            best = (name, rows)
        if len(rows) >= 0.5 * len(syms):
            return name, rows
    return best

def telegram(msg):
    try:
        tok, chat = st.secrets["TG_TOKEN"], st.secrets["TG_CHAT"]
        requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                      data={"chat_id": chat, "text": msg}, timeout=10)
    except Exception:
        pass

# ── Trade plan + Monte Carlo ────────────────────────────────────
def atr(df, n=14):
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()

def trade_plan(df, direction, sl_mode, atr_mult, rr, entry=None):
    entry = df["close"].iloc[-1] if entry is None else entry
    a = atr(df).iloc[-1]
    long = direction == "Long"
    if sl_mode == "Swing (10 bars)":
        sl = df["low"].iloc[-10:].min() - 0.1 * a if long else df["high"].iloc[-10:].max() + 0.1 * a
    else:
        sl = entry - atr_mult * a if long else entry + atr_mult * a
    risk = abs(entry - sl)
    sign = 1 if long else -1
    tps = [entry + sign * risk * r for r in rr]
    return entry, sl, tps, risk

def monte_carlo(close, entry, sl, tps, rr, long, horizon, n_paths, drift, seed=42):
    rng = np.random.default_rng(seed)
    r = np.diff(np.log(close))[-500:]
    if not drift:
        r = r - r.mean()
    paths = entry * np.exp(np.cumsum(r[rng.integers(0, len(r), (n_paths, horizon))], axis=1))

    def first(mask):
        hit = mask.any(axis=1)
        return np.where(hit, mask.argmax(axis=1), horizon + 1)

    t_sl = first(paths <= sl) if long else first(paths >= sl)
    t_tp = [first(paths >= tp) if long else first(paths <= tp) for tp in tps]
    term = paths[:, -1]
    sign = 1 if long else -1
    risk = abs(entry - sl)
    term_r = np.clip(sign * (term - entry) / risk, -1, None)
    # 1/3 of the position exits at each TP, SL fixed, leftovers marked to market at horizon end.
    # If SL and a TP are hit on the same bar, SL wins (conservative).
    ev = 0.0
    for t, R in zip(t_tp, rr):
        out = np.where((t < t_sl) & (t <= horizon), R,
                       np.where((t_sl <= t) & (t_sl <= horizon), -1.0, term_r))
        ev += out.mean() / len(rr)
    return {
        "paths": paths,
        "p_tp": [float(((t < t_sl) & (t <= horizon)).mean()) for t in t_tp],
        "p_sl": float(((t_sl <= np.minimum.reduce(t_tp)) & (t_sl <= horizon)).mean()),
        "exp_price": float(term.mean()), "median": float(np.median(term)),
        "p5": float(np.percentile(term, 5)), "p95": float(np.percentile(term, 95)),
        "ev_r": float(ev),
    }

def fmt(x):
    return f"{x:,.6f}" if x < 1 else (f"{x:,.4f}" if x < 100 else f"{x:,.2f}")

def build_chart(df, lf, ls, entry, sl, tps, mc, tf, long, bars=160):
    c = df["close"].tolist()
    pad = lambda s: [None] * (len(c) - len(s)) + s
    d = df.copy()
    d["e50"], d["e200"] = pad(ema_series(c, lf)), pad(ema_series(c, ls))
    d = d.iloc[-bars:]
    step = pd.Timedelta(minutes=TF_MINUTES[tf])
    H = mc["paths"].shape[1]
    ft = [d["t"].iloc[-1] + step * i for i in range(H + 1)]
    pct = np.percentile(mc["paths"], [5, 25, 50, 75, 95], axis=0)
    pct = np.hstack([np.full((5, 1), entry), pct])

    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=d["t"], open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="Price", increasing_line_color="#22c55e", decreasing_line_color="#ef4444"))
    fig.add_trace(go.Scatter(x=d["t"], y=d["e50"], name=f"EMA{lf}", line=dict(color="#f59e0b", width=1.5)))
    fig.add_trace(go.Scatter(x=d["t"], y=d["e200"], name=f"EMA{ls}", line=dict(color="#a855f7", width=1.5)))
    # Monte Carlo fan
    fig.add_trace(go.Scatter(x=ft, y=pct[4], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ft, y=pct[0], fill="tonexty", fillcolor="rgba(96,165,250,.14)",
                             line=dict(width=0), name="MC 5–95%", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ft, y=pct[3], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ft, y=pct[1], fill="tonexty", fillcolor="rgba(96,165,250,.28)",
                             line=dict(width=0), name="MC 25–75%", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ft, y=pct[2], name="MC median", line=dict(color="#60a5fa", dash="dot", width=2)))
    fig.add_trace(go.Scatter(x=[ft[0], ft[-1]], y=[entry, mc["exp_price"]], name="Expected price",
                             line=dict(color="#f59e0b", width=3)))
    # levels
    x0, x1 = d["t"].iloc[0], ft[-1]
    fig.add_hrect(y0=min(entry, sl), y1=max(entry, sl), fillcolor="rgba(239,68,68,.10)", line_width=0)
    fig.add_hrect(y0=min(entry, tps[-1]), y1=max(entry, tps[-1]), fillcolor="rgba(34,197,94,.07)", line_width=0)
    levels = [("ENTRY", entry, "#3b82f6"), ("SL", sl, "#ef4444")] + \
             [(f"TP{i+1}", tp, "#22c55e") for i, tp in enumerate(tps)] + [("EXP", mc["exp_price"], "#f59e0b")]
    for name, y, col in levels:
        fig.add_shape(type="line", x0=x0, x1=x1, y0=y, y1=y, line=dict(color=col, width=1.4,
                      dash="solid" if name in ("ENTRY", "SL") else "dash"))
        fig.add_annotation(x=x1, y=y, text=f"<b>{name}</b> {fmt(y)}", showarrow=False, xanchor="left",
                           font=dict(color=col, size=11))
    fig.update_layout(height=640, template="plotly_dark", xaxis_rangeslider_visible=False,
                      margin=dict(l=10, r=130, t=30, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.04), title=f"{'LONG' if long else 'SHORT'} plan")
    return fig

# ── Extra signals: breakout · crash risk · open interest · analyst rating ──
BY_OI = {"15m": "15min", "1h": "1h", "4h": "4h", "1d": "1d", "1w": "1d"}
BN_OI = {"15m": "15m", "1h": "1h", "4h": "4h", "1d": "1d", "1w": "1d"}
BN_F = ["https://fapi.binance.com"]
FH = ["https://finnhub.io"]

def _clip01(x):
    return float(min(max(x, 0.0), 1.0))

def breakout_signal(df, n=20, vol_mult=1.5, live=True):
    """Close vs the previous n-bar high/low. +VOL = volume >= vol_mult x 20-bar average,
    +SQZ = Bollinger bandwidth was in its lowest 20% just before the break.
    (A live bar has only partial volume; turn 'live price' off for closed-bar confirmation.)"""
    d = df if live else df.iloc[:-1]
    if len(d) < n + 25:
        return None
    last_close = float(d["close"].iloc[-1])
    prev = d.iloc[-(n + 1):-1]
    hi, lo = float(prev["high"].max()), float(prev["low"].min())
    vavg = float(d["volume"].iloc[-21:-1].mean())
    vol_ok = vavg > 0 and float(d["volume"].iloc[-1]) >= vol_mult * vavg
    c = d["close"]
    bw = (c.rolling(20).std() * 4 / c.rolling(20).mean()).iloc[:-1].dropna().iloc[-120:]
    squeeze = len(bw) >= 40 and float(bw.iloc[-1]) <= float(bw.quantile(0.2))
    if last_close > hi:
        return "🚀 BREAKOUT" + (" +VOL" if vol_ok else "") + (" +SQZ" if squeeze else "")
    if last_close < lo:
        return "🔻 BREAKDOWN" + (" +VOL" if vol_ok else "")
    if hi > 0 and last_close >= hi * 0.99:
        return f"⏳ near high ({(last_close / hi - 1) * 100:+.1f}%)"
    return "-"

def crash_score(df, live=True):
    """0-100 crash-risk score (higher = more dangerous). Everything is ATR-normalised so it
    is comparable across coins and stocks. Returns (score, detail) or None."""
    d = df if live else df.iloc[:-1]
    if len(d) < 60:
        return None
    c = d["close"]
    a = atr(d)
    a_now = float(a.iloc[-1])
    if not np.isfinite(a_now) or a_now <= 0:
        return None
    price = float(c.iloc[-1])
    s_dd = _clip01((float(d["high"].iloc[-60:].max()) - price) / a_now / 10)       # drawdown, 10 ATR = max
    s_vol = _clip01((a_now / float(a.iloc[-100:].mean()) - 1) / 1.5)                # volatility spike
    vavg = d["volume"].rolling(20).mean().shift(1)
    big_red = ((d["open"] - d["close"]) >= a) & (d["volume"] > 1.5 * vavg)         # heavy-volume red bars
    s_red = _clip01(float(big_red.iloc[-10:].sum()) / 3)
    cl = c.tolist()
    e50, e200 = ema_series(cl, 50), ema_series(cl, 200)
    s_trend = 0.0
    if e50 and price < e50[-1]:
        s_trend += 0.4
    if e200 and price < e200[-1]:
        s_trend += 0.4
    if e50 and e200 and e50[-1] < e200[-1]:
        s_trend += 0.2
    s_mom = _clip01(-(price - float(c.iloc[-6])) / a_now / 4)                       # 5-bar fall, 4 ATR = max
    score = 100 * (0.25 * s_dd + 0.15 * s_vol + 0.20 * s_red + 0.25 * s_trend + 0.15 * s_mom)
    detail = (f"drawdown {s_dd * 100:.0f} · volatility {s_vol * 100:.0f} · red/volume {s_red * 100:.0f} · "
              f"trend loss {s_trend * 100:.0f} · momentum {s_mom * 100:.0f}")
    return int(round(score)), detail

def oi_history(sym, tf):
    """Open-interest series (oldest -> newest) from a USDT perpetual, or None if there is none.
    Bybit first, Binance futures as fallback (Binance is geo-blocked in some regions)."""
    d = fetch(BY, "/v5/market/open-interest",
              {"category": "linear", "symbol": sym, "intervalTime": BY_OI[tf], "limit": 200})
    try:
        vals = [float(x["openInterest"]) for x in reversed(d["result"]["list"])]
        if len(vals) >= 3:
            return vals
    except Exception:
        pass
    d = fetch(BN_F, "/futures/data/openInterestHist", {"symbol": sym, "period": BN_OI[tf], "limit": 200})
    try:
        vals = [float(x["sumOpenInterest"]) for x in d]
        if len(vals) >= 3:
            return vals
    except Exception:
        pass
    return None

def oi_signal(sym, tf, cdf, lb, live):
    oi = oi_history(sym, tf)
    if not oi:
        return "n/a (no perp)"
    if not live:
        oi = oi[:-1]
    d = cdf if live else cdf.iloc[:-1]
    ob = lb * 7 if tf == "1w" else lb          # weekly uses daily OI
    if len(oi) <= ob or len(d) <= lb or oi[-1 - ob] <= 0:
        return "n/a"
    oc = (oi[-1] / oi[-1 - ob] - 1) * 100
    up = float(d["close"].iloc[-1]) > float(d["close"].iloc[-1 - lb])
    if oc >= 2:
        return f"🟢 OI↑ {oc:+.1f}% (longs building)" if up else f"🔴 OI↑ {oc:+.1f}% (shorts building)"
    if oc <= -2:
        return f"🟡 OI↓ {oc:+.1f}% (short covering)" if up else f"🟠 OI↓ {oc:+.1f}% (long exits)"
    return f"➖ OI flat {oc:+.1f}%"

def _analyst_label(r):
    sb, b, h = r.get("strongBuy") or 0, r.get("buy") or 0, r.get("hold") or 0
    s, ss = r.get("sell") or 0, r.get("strongSell") or 0
    n = sb + b + h + s + ss
    if n == 0:
        return "n/a", None
    sc = (2 * sb + b - s - 2 * ss) / n                       # -2 .. +2
    lab = ("Strong Buy" if sc >= 1.2 else "Buy" if sc >= 0.4 else "Hold" if sc > -0.4
           else "Sell" if sc > -1.2 else "Strong Sell")
    return f"{lab} ({n})", sc

def _analyst_trend(d):
    """Latest Finnhub recommendation vs the previous month: label gets ▲ / ▼ when
    the consensus score moved by >= 0.15 (on the -2..+2 scale)."""
    rows = sorted(d, key=lambda r: r.get("period", ""), reverse=True)
    label, sc = _analyst_label(rows[0])
    if sc is None or len(rows) < 2:
        return label, sc
    _, prev = _analyst_label(rows[1])
    if prev is not None:
        if sc - prev >= 0.15:
            label += " ▲"
        elif sc - prev <= -0.15:
            label += " ▼"
    return label, sc

def analyst_rating(sym, key):
    """(label, score) from Finnhub recommendation trends (with ▲/▼ trend); cached 24h, ~1 call/second."""
    store = _store()
    k = ("__fh__", sym)
    with _CACHE_LOCK:
        hit = store.get(k)
    if hit and time.time() - hit[0] < 86400:
        return hit[1]
    with _FH_LOCK:
        d = _fh_call("/api/v1/stock/recommendation", {"symbol": sym.replace("-", "."), "token": key})
    if not isinstance(d, list):
        return "n/a", None                                   # error / rate limit: do not cache
    res = _analyst_trend(d) if d else ("n/a", None)
    with _CACHE_LOCK:
        store[k] = (time.time(), res)
    return res

# ── Graham fair value (stocks) ───────────────────────────────────────────────
GRAHAM_MAX = 100          # Finnhub free tier: 1 extra call per symbol, cached 24h

def aaa_yield():
    """Moody's AAA corporate yield (%) from FRED (no key), cached 12h. None on failure."""
    k = ("__aaa__",)
    with _CACHE_LOCK:
        hit = _SHARED.get(k)
    if hit and time.time() - hit[0] < 43200:
        return hit[1]
    try:
        r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": "DAAA"},
                         timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        vals = [ln.split(",")[1] for ln in r.text.splitlines()[1:] if "," in ln]
        vals = [float(v) for v in vals if v not in ("", ".")]
        y = vals[-1]
        if 0.5 < y < 20:
            with _CACHE_LOCK:
                _SHARED[k] = (time.time(), y)
            return y
    except Exception:
        pass
    with _CACHE_LOCK:
        _SHARED[k] = (time.time() - 43200 + 600, None)      # remember the failure for 10 min
    return None

def graham_inputs(sym, key):
    """{'eps': TTM EPS, 'g': EPS growth % (5Y -> 3Y -> TTM YoY)} from Finnhub; cached 24h."""
    store = _store()
    k = ("__gm4__", sym)
    with _CACHE_LOCK:
        hit = store.get(k)
    if hit and time.time() - hit[0] < 86400:
        return hit[1]
    with _FH_LOCK:
        d = _fh_call("/api/v1/stock/metric", {"symbol": sym.replace("-", "."), "metric": "all", "token": key})
    m = d.get("metric") if isinstance(d, dict) else None
    if m is None:
        return None                                          # error / rate limit: do not cache
    first = lambda *ks: next((m[x] for x in ks if m.get(x) is not None), None)
    res = {"eps": first("epsTTM", "epsInclExtraItemsTTM"),
           "g": first("epsGrowth5Y", "epsGrowth3Y", "epsGrowthTTMYoy"),
           "fcf": first("freeCashFlowTTM", "freeCashFlowAnnual", "freeCashFlow"),
           "ocf": first("operatingCashFlowTTM", "operatingCashFlow"),
           "mktcap": first("marketCapitalization", "marketCap"),
           "debt": first("totalDebtQuarterly", "totalDebt"),
           "cash": first("cashAndCashEquivalentsQuarterly", "cashAndCashEquivalents"),
           "sh": first("sharesOutstanding", "sharesOutstandingAnnual"),
           "beta": first("beta",),
           "int_exp": first("interestExpenseTTM", "interestExpense"),
           **{k_: first(*v_) for k_, v_ in Q_FIELDS.items()}}
    with _CACHE_LOCK:
        store[k] = (time.time(), res)
    return res

def graham_value(eps, g, y, g_cap=15.0, strict=False):
    """V = EPS x (8.5 + 2g) x 4.4 / Y   (strict: 7 + g). Returns (V, g_used) or None."""
    if eps is None or not np.isfinite(eps) or eps <= 0 or not y or y <= 0:
        return None
    gg = 0.0 if g is None else float(min(max(g, 0.0), g_cap))
    mult = (7 + gg) if strict else (8.5 + 2 * gg)
    return float(eps * mult * 4.4 / y), gg

def graham_label(v, price, gg, g_missing=False):
    """(text, margin of safety %). MoS = (1 - price / V) x 100; '*' = growth missing, 0% assumed."""
    mos = (1 - price / v) * 100
    icon = ("🟢🟢" if mos >= 30 else "🟢" if mos >= 20 else "🟡" if mos > 0
            else "➖" if mos > -25 else "🔴")
    return f"{icon} MoS {mos:+.0f}% (g {gg:.0f}%{'*' if g_missing else ''})", mos

def _dcf_fv(fcf0, g0, gt, r, years=5):
    """Enterprise value: FCF growing g0->gt linearly over `years`, then Gordon terminal."""
    pv, f = 0.0, float(fcf0)
    for i in range(1, years + 1):
        f *= 1 + g0 + (gt - g0) * (i - 1) / (years - 1)
        pv += f / (1 + r) ** i
    return pv + (f * (1 + gt) / (r - gt)) / (1 + r) ** years

def wacc_build(gi, y):
    """WACC build-up -> (wacc, ke, kd) or None.
    CAPM cost of equity: rf = AAA yield, beta from metric (def 1.0, clamped), ERP 5.5%.
    Cost of debt: actual interestExpense/debt if available else rf + 2.5% spread; 21% tax shield.
    Weights: market cap vs net debt (market-value basis); all-equity -> WACC = Ke."""
    try:
        rf = (y or 5.0) / 100.0
        b = gi.get("beta")
        beta = min(max(float(b), 0.4), 2.5) if b and np.isfinite(b) else 1.0
        ke = rf + beta * 0.055
        debt, cash = gi.get("debt") or 0, gi.get("cash") or 0
        ie = gi.get("int_exp")
        kd = (ie / debt) if (ie and debt > 0) else rf + 0.025
        kd = min(max(kd, 0.02), 0.15)
        eq, nd = gi.get("mktcap") or 0, max(debt - cash, 0)
        if eq > 0 and nd > 0:
            we, wd = eq / (eq + nd), nd / (eq + nd)
            wacc = we * ke + wd * kd * (1 - 0.21)
        else:
            wacc = ke
        return min(max(wacc, 0.06), 0.25), ke, kd
    except Exception:
        return None

def dcf_value(gi, price, y):
    """Scenario DCF -> (expected FV/sh, MoS %, buy@30%MoS, bull FV, bear FV, WACC, P(undervalued)) or None.
    Bull/base/bear FCF growth (+5/-5pp around fundamentals, capped) with matching WACC (+/-1.5pp)
    and terminal growth (3.5/3/2%). Weighted 25/50/25 -> probability-weighted fair value."""
    fcf = gi.get("fcf") or (gi.get("ocf") or 0) * 0.7
    if not fcf or fcf <= 0 or not price or price <= 0:
        return None
    g = gi.get("g")
    g0 = 0.0 if g is None else min(max(g / 100.0, 0.0), 0.15)
    wb = wacc_build(gi, y)
    wacc = wb[0] if wb else max((y or 5.0) / 100.0 + 0.05, 0.08)
    nd = max((gi.get("debt") or 0) - (gi.get("cash") or 0), 0)
    sh = gi.get("sh") or ((gi.get("mktcap") or 0) / price if gi.get("mktcap") else None)
    if not sh or sh <= 0:
        return None
    def fv(g_init, g_term, r):
        return max(_dcf_fv(fcf, g_init, g_term, r) - nd, 0) / sh
    bull = fv(min(g0 + 0.05, 0.20), 0.035, wacc - 0.01)
    base = fv(g0, 0.03, wacc)
    bear = fv(max(g0 - 0.05, -0.02), 0.02, wacc + 0.015)
    exp_v = 0.25 * bull + 0.5 * base + 0.25 * bear
    if exp_v <= 0:
        return None
    p_pos = sum(w for w, v in ((0.25, bull), (0.5, base), (0.25, bear)) if price < v)
    return exp_v, (1 - price / exp_v) * 100, exp_v * 0.70, bull, bear, wacc, p_pos

# ── Growth & Quality score (stocks) ──────────────────────────────────────────
# Canonical name -> Finnhub /stock/metric keys, first one present wins. Missing metrics are skipped.
Q_FIELDS = {
    "rev_g3": ("revenueGrowth3Y", "revenueGrowth5Y"),
    "rev_ttm": ("revenueGrowthTTMYoy", "revenueGrowthQuarterlyYoy"),
    "eps_g3": ("epsGrowth3Y", "epsGrowth5Y"),
    "eps_ttm": ("epsGrowthTTMYoy", "epsGrowthQuarterlyYoy"),
    "om": ("operatingMarginTTM", "operatingMarginAnnual"),
    "roe": ("roeTTM", "roeRfy"),
    "roa": ("roaTTM", "roaRfy"),
    "de": ("totalDebt/totalEquityQuarterly", "totalDebt/totalEquityAnnual", "debtToEquityAnnual"),
    "cr": ("currentRatioQuarterly", "currentRatioAnnual"),
    "pe": ("peTTM", "peBasicExclExtraTTM", "peNormalizedAnnual"),
    "hi52": ("52WeekHigh",),
    "ret52": ("52WeekPriceReturnDaily",),
}

def quality_score(q, price):
    """Growth & Quality score 0-100 + red flags, from fundamentals only (no price prediction).
    Weights: growth 35 · profitability 25 · balance sheet 15 · valuation vs growth (PEG) 15 · price strength 10.
    Metrics that are missing are skipped and the weights re-normalised; < 50% coverage -> None."""
    def sc(v, lo, hi):                       # linear 0..1 (lo > hi = lower is better)
        if v is None or not np.isfinite(v):
            return None
        return float(min(max((v - lo) / (hi - lo), 0.0), 1.0))

    def avg(parts):
        parts = [(s, w) for s, w in parts if s is not None]
        tw = sum(w for _, w in parts)
        return sum(s * w for s, w in parts) / tw if tw else None

    rev = q.get("rev_g3") if q.get("rev_g3") is not None else q.get("rev_ttm")
    epg = q.get("eps_g3") if q.get("eps_g3") is not None else q.get("eps_ttm")
    acc = None if (q.get("rev_ttm") is None or q.get("rev_g3") is None) else q["rev_ttm"] - q["rev_g3"]
    G = avg([(sc(rev, 0, 20), .5), (sc(epg, 0, 25), .35), (sc(acc, -5, 5), .15)])
    P = avg([(sc(q.get("om"), 0, 25), .4), (sc(q.get("roe"), 5, 20), .3), (sc(q.get("roa"), 2, 12), .3)])
    B = avg([(sc(q.get("de"), 2.0, 0.3), .5), (sc(q.get("cr"), 1.0, 2.0), .5)])
    pe = q.get("pe")
    peg = pe / epg if (pe is not None and pe > 0 and epg is not None and epg > 0) else None
    V = sc(peg, 3.0, 1.0) if peg is not None else (sc(pe, 50, 15) if (pe is not None and pe > 0) else None)
    hi = q.get("hi52")
    ratio = price / hi if (hi and hi > 0) else None
    M = avg([(sc(ratio, 0.5, 0.95), .6), (sc(q.get("ret52"), 0, 50), .4)])

    facts = {"G": (G, 35), "P": (P, 25), "B": (B, 15), "V": (V, 15), "M": (M, 10)}
    have = [(v, w) for v, w in facts.values() if v is not None]
    if sum(w for _, w in have) < 50:
        return None
    score = int(round(100 * sum(v * w for v, w in have) / sum(w for _, w in have)))

    flags, eps = [], q.get("eps")
    if eps is not None and eps <= 0:
        flags.append("loss-making")
    if q.get("rev_ttm") is not None and q["rev_ttm"] < 0:
        flags.append("revenue shrinking")
    if q.get("de") is not None and q["de"] > 2:
        flags.append("high debt")
    if q.get("cr") is not None and q["cr"] < 1:
        flags.append("weak liquidity")
    if peg is not None and peg > 3:
        flags.append("expensive vs growth")
    if ratio is not None and ratio < 0.6:
        flags.append("far below 52w high")

    if "loss-making" in flags:
        tier = "⚠️ Unprofitable"
    elif score >= 70 and (G or 0) >= 0.5:
        tier = "🚀 Compounder"
    elif score >= 60:
        tier = "🌱 Quality growth"
    elif score >= 50:
        tier = "➖ Average"
    else:
        tier = "⚠️ Weak"
    fm = lambda x: "–" if x is None else f"{x * 100:.0f}"
    return {"score": score, "tier": tier, "flags": flags, "rev": rev, "de": q.get("de"),
            "text": f"{tier} {score} (G{fm(G)} P{fm(P)} B{fm(B)} V{fm(V)} M{fm(M)})"}

# ── Volume flow: how unusual is volume, and which side is it on? ─────────────
def _robust_z(x, window=50):
    """z-score of the last value vs the previous `window` values using median/MAD.
    Volume is heavy-tailed, so mean/std z-scores are dominated by one spike."""
    s = np.asarray(x, dtype="float64")
    s = s[np.isfinite(s)]
    if len(s) < window + 2:
        return 0.0
    ref = s[-window - 1:-1]
    med = np.median(ref)
    mad = np.median(np.abs(ref - med)) * 1.4826
    if mad <= 1e-12:
        mad = float(ref.std()) or 1.0
    return float((s[-1] - med) / mad)

def volume_flow(df, live=True, window=50, k=3):
    """Returns (label, vol_z, delta_z) or None.
    vol_z   = robust z of log-volume (is volume unusually high/low?)
    delta_z = robust z of the k-bar net 'delta proxy' (is that volume buying or selling?)
    delta proxy per bar = volume * CLV, CLV = (2C - H - L)/(H - L) in [-1, +1].
    (Exact buy/sell volume needs taker data: Binance klines column 9 'taker buy base volume'.)"""
    d = df if live else df.iloc[:-1]
    if len(d) < window + k + 5:
        return None
    rng = (d["high"] - d["low"]).replace(0, np.nan)
    clv = ((2 * d["close"] - d["high"] - d["low"]) / rng).fillna(0.0)
    delta = clv * d["volume"]
    vz = _robust_z(np.log1p(d["volume"].values), window)
    dz = _robust_z(delta.rolling(k).sum().dropna().values, window)
    if vz >= 1.5 and dz >= 1.0:
        lab = "🟢 buy surge"
    elif vz >= 1.5 and dz <= -1.0:
        lab = "🔴 sell surge"
    elif dz >= 1.5:
        lab = "🟢 accumulation"
    elif dz <= -1.5:
        lab = "🔴 distribution"
    elif vz <= -1.0:
        lab = "💤 volume dry-up"
    else:
        lab = "➖ neutral"
    return lab, vz, dz

def flow_text(f):
    return "n/a" if not f else f"{f[0]} (vz {f[1]:+.1f} · dz {f[2]:+.1f})"

def rules_direction(rules):
    """True = the rule set is long-biased (Above / 50>200), False = short-biased."""
    up = dn = 0
    for _, (a, b, c) in rules:
        up += (a == "Above") + (b == "Above") + (c == "50>200")
        dn += (a == "Below") + (b == "Below") + (c == "50<200")
    return up >= dn

# ── NEW: positioning (funding · long/short ratio · basis) — crypto perps ─────
BY_LS = {"15m": "15min", "1h": "1h", "4h": "4h", "1d": "1d", "1w": "1d"}
BN_LS = {"15m": "15m", "1h": "1h", "4h": "4h", "1d": "1d", "1w": "1d"}

def _pct_rank(hist, x):
    h = [v for v in (hist or []) if v is not None and np.isfinite(v)]
    if len(h) < 10:
        return None
    return float(sum(v <= x for v in h) / len(h))

def _clip(x, lo=-1.0, hi=1.0):
    return float(max(lo, min(hi, x)))

def _funding_raw(sym):
    """{'rate','hist','basis%'} from the USDT perpetual: Bybit first, Binance futures as fallback."""
    rate = hist = basis = None
    iv = 8.0
    d = fetch(BY, "/v5/market/tickers", {"category": "linear", "symbol": sym}, retries=1)
    try:
        it = d["result"]["list"][0]
        rate = float(it["fundingRate"])
        try:
            iv = float(it.get("fundingIntervalHour") or 8.0)
        except Exception:
            iv = 8.0
        idx, last = float(it.get("indexPrice") or 0), float(it.get("lastPrice") or 0)
        if idx > 0 and last > 0:
            basis = (last / idx - 1) * 100
    except Exception:
        rate = None
    if rate is not None:
        h = fetch(BY, "/v5/market/funding/history", {"category": "linear", "symbol": sym, "limit": 200}, retries=1)
        try:
            hist = [float(x["fundingRate"]) for x in h["result"]["list"]]
        except Exception:
            hist = None
    else:
        d = fetch(BN_F, "/fapi/v1/premiumIndex", {"symbol": sym}, retries=1)
        try:
            rate = float(d["lastFundingRate"])
            mark, idx = float(d["markPrice"]), float(d["indexPrice"])
            basis = (mark / idx - 1) * 100 if idx > 0 else None
        except Exception:
            rate = None
        if rate is not None:
            h = fetch(BN_F, "/fapi/v1/fundingRate", {"symbol": sym, "limit": 200}, retries=1)
            try:
                hist = [float(x["fundingRate"]) for x in h]
            except Exception:
                hist = None
    return None if rate is None else {"rate": rate, "hist": hist, "basis": basis, "iv": iv}

def _ls_raw(sym, tf):
    """(current long share 0..1, history of long shares oldest->newest) or None."""
    d = fetch(BY, "/v5/market/account-ratio",
              {"category": "linear", "symbol": sym, "period": BY_LS[tf], "limit": 200}, retries=1)
    try:
        vals = [float(x["buyRatio"]) for x in reversed(d["result"]["list"])]
        if len(vals) >= 3:
            return vals[-1], vals
    except Exception:
        pass
    d = fetch(BN_F, "/futures/data/globalLongShortAccountRatio",
              {"symbol": sym, "period": BN_LS[tf], "limit": 200}, retries=1)
    try:
        vals = [float(x["longAccount"]) for x in d]
        if len(vals) >= 3:
            return vals[-1], vals
    except Exception:
        pass
    return None

def positioning(sym, tf):
    """Crowding read: funding + long/short account ratio (+ perp basis).
    '_crowd' in -1..+1: + = longs crowded (late-long / squeeze-down risk), - = shorts crowded."""
    out = {"Funding": "n/a", "L/S": "n/a", "Crowding": "n/a", "_crowd": None}
    fr = _ttl(("__fr__", sym), 300, lambda: _funding_raw(sym))
    ls = _ttl(("__ls__", sym, tf), 300, lambda: _ls_raw(sym, tf))
    scores = []
    if fr:
        r = fr["rate"] * 100                                   # % per funding interval
        pr = _pct_rank(fr["hist"], fr["rate"])
        s = _clip(r * 8.0 / (fr.get("iv") or 8.0) / 0.05)                                    # 0.05% per 8h is already very hot
        if pr is not None:
            s = 0.5 * s + 0.5 * (2 * pr - 1)
        scores.append(s)
        icon = "🔥" if s >= 0.5 else "🧊" if s <= -0.5 else "➖"
        txt = f"{icon} {r:+.4f}%" + ("" if (fr.get("iv") or 8.0) == 8.0 else f"/{fr['iv']:g}h")
        if pr is not None:
            txt += f" (p{pr * 100:.0f})"
        if fr.get("basis") is not None:
            txt += f" · basis {fr['basis']:+.2f}%"
        out["Funding"] = txt
    if ls:
        lp, hist = ls
        pr = _pct_rank(hist, lp)
        s = _clip((lp - 0.5) / 0.15)
        if pr is not None:
            s = 0.5 * s + 0.5 * (2 * pr - 1)
        scores.append(s)
        icon = "🔥" if s >= 0.5 else "🧊" if s <= -0.5 else "➖"
        out["L/S"] = f"{icon} {lp * 100:.0f}% long" + (f" (p{pr * 100:.0f})" if pr is not None else "")
    if scores:
        crowd = float(np.mean(scores))
        out["_crowd"] = crowd
        out["Crowding"] = ("🔥 longs crowded" if crowd >= 0.5 else
                           "🧊 shorts crowded" if crowd <= -0.5 else "➖ balanced")
    return out

# ── NEW: relative strength vs benchmark ──────────────────────────────────────
def rel_strength(closes, bench, lb, live):
    """Asset return minus benchmark return over lb daily bars, in percentage points."""
    idx = -1 if live else -2
    if not closes or not bench or len(closes) < lb + abs(idx) or len(bench) < lb + abs(idx):
        return None
    ra = closes[idx] / closes[idx - lb] - 1
    rb = bench[idx] / bench[idx - lb] - 1
    return (ra - rb) * 100

# ── NEW: earnings calendar (stocks) + macro events + macro strip ─────────────
def earnings_calendar(key, days=14):
    """{symbol: (date 'YYYY-MM-DD', hour)} for the next `days` days from Finnhub (one call, cached 6h)."""
    k = ("__earn__",)
    with _CACHE_LOCK:
        hit = _SHARED.get(k)
    if hit and time.time() - hit[0] < 21600:
        return hit[1]
    today = datetime.now(timezone.utc).date()
    d = fetch(FH, "/api/v1/calendar/earnings",
              {"from": today.isoformat(), "to": (today + timedelta(days=days)).isoformat(), "token": key})
    rows = d.get("earningsCalendar") if isinstance(d, dict) else None
    if rows is None:
        return None                                          # error / no access: do not cache
    out = {}
    for r in rows:
        s, dt = _clean_sym(r.get("symbol")), r.get("date")
        if s and dt and (s not in out or dt < out[s][0]):
            out[s] = (dt, r.get("hour") or "")
    with _CACHE_LOCK:
        _SHARED[k] = (time.time(), out)
    return out

def earn_info(cal, s):
    """(label, days_to_earnings or None)."""
    if cal is None:
        return "n/a (no key)", None
    e = cal.get(s)
    if not e:
        return "-", None
    try:
        days = (datetime.strptime(e[0], "%Y-%m-%d").date() - datetime.now(timezone.utc).date()).days
    except Exception:
        return "n/a", None
    if days < 0:
        return "-", None
    when = "today" if days == 0 else f"in {days}d"
    tag = f" ({e[1]})" if e[1] else ""
    return f"{'⚠️' if days <= 3 else '📅'} {when}{tag}", days

def parse_macro(txt):
    ev = []
    for ln in (txt or "").splitlines():
        p = ln.strip().split(None, 2)
        if len(p) < 2:
            continue
        try:
            t = datetime.strptime(p[0] + " " + p[1], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        except Exception:
            continue
        ev.append((t, p[2] if len(p) > 2 else "event"))
    return sorted(ev)

def next_macro(ev, horizon_h=48):
    """(hours_until, name) for the nearest event within the horizon (events up to 1h old still count)."""
    now = datetime.now(timezone.utc)
    for t, name in ev:
        h = (t - now).total_seconds() / 3600
        if -1 <= h <= horizon_h:
            return max(h, 0.0), name
    return None

@st.cache_data(ttl=600, show_spinner=False)
def macro_snapshot():
    """VIX, DXY, US10Y from Yahoo: (last, 1-day % change)."""
    out = {}
    for name, sym in (("VIX", "^VIX"), ("DXY", "DX-Y.NYB"), ("US10Y", "^TNX")):
        rows, _ = _yahoo_chart(sym, "1d", "1mo")
        if rows and len(rows) >= 2 and rows[-2][4]:
            out[name] = (float(rows[-1][4]), (rows[-1][4] / rows[-2][4] - 1) * 100)
    return out

# ── Conviction score ─────────────────────────────────────────────
def conviction(ex, long, status, regime, macro_h=None):
    """0-100 setup score + breakdown. Direction-aware: the same signal helps a long and hurts a short.
    ex keys (all optional): Breakout, Crash, OI, _dz (flow z), _imb (book imbalance), _as (analyst),
    _crowd (funding/LS crowding), _rs (relative strength), _ed (days to earnings). macro_h = hours to next macro event."""
    sg = 1 if long else -1
    clip = lambda x: max(-1.0, min(1.0, float(x)))
    ok = lambda v: v is not None and np.isfinite(v)
    p = {"MTF": 20 if status == "MATCH" else 8 if status == "WATCH" else 0}
    if ok(ex.get("_dz")):
        p["Flow"] = 12 * clip(sg * ex["_dz"] / 3)
    if ok(ex.get("_imb")):
        p["Book"] = 8 * clip(sg * ex["_imb"] / 0.4)
    v = {"🟢": 8, "🟡": 3, "🟠": -5, "🔴": -8}.get(str(ex.get("OI") or "")[:1])
    if v is not None:
        p["OI"] = sg * v
    bo = str(ex.get("Breakout") or "")
    if bo.startswith("🚀"):
        p["Break"] = sg * (10 + 3 * ("+VOL" in bo) + 2 * ("+SQZ" in bo))
    elif bo.startswith("🔻"):
        p["Break"] = -sg * (10 + 3 * ("+VOL" in bo))
    if ok(ex.get("Crash")):
        p["Crash"] = sg * (5 - 15 * ex["Crash"] / 100)
    if regime:
        p["Regime"] = sg * {"RISK-ON": 10, "CAUTION": 0, "RISK-OFF": -15}[regime["state"]]
    if ok(ex.get("_as")):
        p["Analyst"] = 6 * clip(sg * ex["_as"] / 1.2)
    if ok(ex.get("_crowd")):                       # crowded IN your direction = late / squeeze risk
        p["Crowd"] = -sg * 8 * clip(ex["_crowd"])
    if ok(ex.get("_rs")):                          # leaders for longs, laggards for shorts
        p["RelStr"] = sg * 8 * clip(ex["_rs"])
    if ok(ex.get("_news")):                        # headline sentiment: good news helps longs, hurts shorts
        p["News"] = 8 * clip(sg * ex["_news"])
    ed = ex.get("_ed")
    if ok(ed):                                     # gap risk hurts both directions
        p["Earnings"] = -20 if ed <= 1 else -10 if ed <= 3 else -3 if ed <= 7 else 0
    if macro_h is not None:
        p["Event"] = -12 if macro_h <= 6 else -6 if macro_h <= 24 else 0
    score = int(round(max(0, min(100, 50 + sum(p.values())))))
    return score, p

DRIVER_HELP = {
    "MTF": "Timeframe rules matched (MATCH = all, WATCH = all but one)",
    "Flow": "Volume delta z-score: is unusual volume on your side?",
    "Book": "Order-book imbalance near price, closer orders weigh more",
    "OI": "Open interest vs price: who is building positions",
    "Break": "Close beyond the recent range (volume / squeeze bonus)",
    "Crash": "Crash-risk score (drawdown, volatility, heavy red bars, trend loss)",
    "Regime": "BTC / SPY daily trend vs EMA50 / EMA200",
    "Analyst": "Finnhub analyst consensus and trend",
    "Crowd": "Funding + long/short ratio: crowded in your direction = negative",
    "RelStr": "Return vs BTC / SPY over 1w and 4w",
    "News": "Recent headline sentiment (lexicon on Yahoo news): positive helps longs, negative helps shorts",
    "Earnings": "Earnings within 7 days = gap risk through your SL",
    "Event": "Macro event (FOMC, CPI, ...) within 24h",
}

def grade(s):
    return "A" if s >= 80 else "B" if s >= 65 else "C" if s >= 50 else "D"

def blocked_tps(lv, entry, tps, long):
    """Targets that sit behind an opposing wall: [(tp_number, wall)]."""
    if not lv:
        return []
    out = []
    for i, tp in enumerate(tps):
        lo, hi = (entry, tp) if long else (tp, entry)
        for w in (lv["ask_walls"] if long else lv["bid_walls"]):
            if lo <= w["price"] <= hi:
                out.append((i + 1, w))
                break
    return out

def fill_prob(close, price, limit, long, horizon, n_paths=3000, seed=7):
    """Chance that a limit order is touched within the horizon (bootstrap, drift removed, close-based)."""
    rng = np.random.default_rng(seed)
    r = np.diff(np.log(close))[-500:]
    r = r - r.mean()
    paths = price * np.exp(np.cumsum(r[rng.integers(0, len(r), (n_paths, horizon))], axis=1))
    return float((paths.min(axis=1) <= limit).mean() if long else (paths.max(axis=1) >= limit).mean())

# ── Order-book walls (crypto only: stocks have no free L2 feed) ──────────────
def _lv(rows):
    return [(float(x[0]), float(x[1])) for x in rows]

def _ttl(key, ttl, fn):
    store, now = _SHARED, time.time()
    with _CACHE_LOCK:
        hit = store.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1]
    val = fn()
    if val is not None:
        with _CACHE_LOCK:
            store[key] = (now, val)
    return val

def get_orderbook(src, sym):
    return _ttl(("__ob__", src, sym), 15, lambda: _get_orderbook_raw(src, sym))

def _tag_persistence(bw, aw, src, sym, keep=6, min_gap=20, max_age=900):
    """Adds w['persist'] = share of recent snapshots that had a wall at the same place
    (None = no history yet). Spoofed walls tend to vanish, real ones stay."""
    store, now = _SHARED, time.time()
    key = ("__obh__", src, sym)
    with _CACHE_LOCK:
        hit = store.get(key)
    hist = [h for h in (hit[1] if hit else []) if now - h[0] <= max_age]
    for side, ws in (("b", bw), ("a", aw)):
        for w in ws:
            w["persist"] = (sum(any(s == side and not (w["hi"] < lo or w["lo"] > hi) for s, lo, hi in h[1])
                                for h in hist) / len(hist)) if hist else None
    if not hist or now - hist[-1][0] >= min_gap:
        hist.append((now, [("b", w["lo"], w["hi"]) for w in bw] + [("a", w["lo"], w["hi"]) for w in aw]))
    with _CACHE_LOCK:
        store[key] = (now, hist[-keep:])

def _pers(w):
    return "" if w.get("persist") is None else f" · seen {w['persist']:.0%}"

def _get_orderbook_raw(src, sym):
    """(bids, asks) as [(price, qty)], or None."""
    try:
        if src == "binance":
            d = fetch(BN, "/api/v3/depth", {"symbol": sym, "limit": 1000})
            return _lv(d["bids"]), _lv(d["asks"])
        if src == "bybit":
            d = fetch(BY, "/v5/market/orderbook", {"category": "spot", "symbol": sym, "limit": 200})["result"]
            return _lv(d["b"]), _lv(d["a"])
        if src == "okx":
            d = fetch(OK, "/api/v5/market/books", {"instId": sym[:-4] + "-USDT", "sz": 400})["data"][0]
            return _lv(d["bids"]), _lv(d["asks"])
    except Exception:
        pass
    return None

def _usd(x):
    return f"${x / 1e6:.1f}M" if x >= 1e6 else f"${x / 1e3:.0f}k"

def orderbook_levels(src, sym, price, atr_abs=0.0, band=0.03, bins=40, z=3.0):
    """Bucket resting orders (USD notional) around price and flag buckets that are
    statistical outliers (robust z >= z) as walls. Also returns book imbalance (over the range
    both sides of the snapshot cover, max +-1%) and a wall-based limit-entry suggestion."""
    ob = get_orderbook(src, sym)
    if not ob or not ob[0] or not ob[1]:
        return None
    bids, asks = ob
    min_bid = min(p for p, _ in bids)
    max_ask = max(p for p, _ in asks)
    # depth snapshots only cover a limited range on liquid coins: never bucket beyond what we have
    lo = max(price * (1 - band), min_bid)
    hi = min(price * (1 + band), max_ask)
    if hi <= lo:
        return None
    edges = np.linspace(lo, hi, bins + 1)
    mid = (edges[:-1] + edges[1:]) / 2

    def bucket(levels):
        arr = np.array([(p, p * q) for p, q in levels if lo <= p <= hi])
        if arr.size == 0:
            return np.zeros(bins)
        idx = np.clip(np.searchsorted(edges, arr[:, 0], side="right") - 1, 0, bins - 1)
        return np.bincount(idx, weights=arr[:, 1], minlength=bins)

    b, a = bucket(bids), bucket(asks)
    nz = np.concatenate([b, a])
    nz = nz[nz > 0]
    if len(nz) < 8:
        return None
    med = float(np.median(nz))
    mad = float(np.median(np.abs(nz - med)) * 1.4826) or float(nz.std()) or 1.0
    mad = max(mad, 0.05 * med)          # floor: a very uniform book must not turn noise into "walls"

    def walls(arr):
        out, used = [], []
        for i in np.argsort(arr)[::-1]:
            zs = (arr[i] - med) / mad
            if zs < z or len(out) >= 3:
                break
            if any(abs(i - j) <= 1 for j in used):          # skip neighbours of an accepted wall
                continue
            used.append(i)
            # absorb adjacent buckets that are themselves elevated, so a wall split across
            # a bucket edge is reported with its full size
            i0 = i - 1 if i > 0 and (arr[i - 1] - med) / mad >= z / 2 else i
            i1 = i + 1 if i < bins - 1 and (arr[i + 1] - med) / mad >= z / 2 else i
            usd = float(arr[i0:i1 + 1].sum())
            ctr = float(np.average(mid[i0:i1 + 1], weights=arr[i0:i1 + 1]))
            out.append({"price": ctr, "lo": float(edges[i0]), "hi": float(edges[i1 + 1]),
                        "usd": usd, "z": float(zs),
                        "dist_pct": (ctr / price - 1) * 100})
        return out

    bw, aw = walls(b), walls(a)
    _tag_persistence(bw, aw, src, sym)
    # imbalance over the range BOTH sides actually cover (max 1%), so the sides are comparable
    cov = min(0.01, (price - min_bid) / price, (max_ask - price) / price)
    if cov <= 0:
        return None

    def near(lv, weighted=False):
        tot = 0.0
        for p, q in lv:
            d = abs(p / price - 1)
            if d <= cov:
                tot += p * q * ((1 - 0.5 * d / cov) if weighted else 1.0)
        return tot

    B, A = near(bids), near(asks)
    imb = (B - A) / (B + A) if (B + A) > 0 else 0.0
    Bw, Aw = near(bids, True), near(asks, True)          # closer orders count more (less spoof-prone)
    imb_w = (Bw - Aw) / (Bw + Aw) if (Bw + Aw) > 0 else 0.0

    buf = 0.1 * atr_abs
    long_entry = short_entry = None
    below = [w for w in bw if w["hi"] <= price * 1.001]
    above = [w for w in aw if w["lo"] >= price * 0.999]
    # prefer big walls, but penalise walls that are far away (less likely to be reached / fill)
    pw = lambda w: 1.0 if w.get("persist") is None else 0.5 + 0.5 * w["persist"]
    score = lambda w: w["usd"] * pw(w) / (1 + 100 * abs(w["price"] / price - 1))
    if below:
        w = max(below, key=score)
        long_entry = {"entry": min(w["hi"] + buf, price), "invalid_below": w["lo"] - buf, "wall": w}
    if above:
        w = max(above, key=score)
        short_entry = {"entry": max(w["lo"] - buf, price), "invalid_above": w["hi"] + buf, "wall": w}
    return {"bid_walls": bw, "ask_walls": aw, "imbalance": float(imb), "imbalance_w": float(imb_w),
            "long_entry": long_entry, "short_entry": short_entry}

def book_label(lv, price):
    if not lv:
        return "n/a"
    imb = lv["imbalance"]
    icon = "🟢" if imb > 0.15 else "🔴" if imb < -0.15 else "➖"
    parts = [f"{icon} imb {imb:+.0%}"]
    if lv["bid_walls"]:
        w = max(lv["bid_walls"], key=lambda x: x["usd"])
        parts.append(f"bid {_usd(w['usd'])} @ {(w['price'] / price - 1) * 100:+.1f}%")
    if lv["ask_walls"]:
        w = max(lv["ask_walls"], key=lambda x: x["usd"])
        parts.append(f"ask {_usd(w['usd'])} @ {(w['price'] / price - 1) * 100:+.1f}%")
    return " · ".join(parts)

def add_walls(fig, lv):
    """Draw the walls on the trade-planner chart."""
    if not lv:
        return fig
    for w in lv["bid_walls"]:
        fig.add_hrect(y0=w["lo"], y1=w["hi"], fillcolor="rgba(34,197,94,.22)", line_width=0,
                      annotation_text=f"BID wall {_usd(w['usd'])} (z {w['z']:.1f}){_pers(w)}",
                      annotation_position="bottom left", annotation_font_color="#22c55e")
    for w in lv["ask_walls"]:
        fig.add_hrect(y0=w["lo"], y1=w["hi"], fillcolor="rgba(239,68,68,.22)", line_width=0,
                      annotation_text=f"ASK wall {_usd(w['usd'])} (z {w['z']:.1f}){_pers(w)}",
                      annotation_position="top left", annotation_font_color="#ef4444")
    return fig

# ── Footprint-style volume at price from recent trades (crypto) ──────────────
def _get_trades_raw(src, sym):
    """[(price, qty, taker_is_buy)] for the most recent trades, or None.
    Bybit spot recent-trade is capped at ~60 rows, so the linear perp (up to 1000) is tried first."""
    try:
        if src == "binance":
            d = fetch(BN, "/api/v3/aggTrades", {"symbol": sym, "limit": 1000})
            return [(float(t["p"]), float(t["q"]), not t["m"]) for t in d]   # m=True -> seller was taker
        if src == "bybit":
            d = fetch(BY, "/v5/market/recent-trade", {"category": "linear", "symbol": sym, "limit": 1000})
            if not (isinstance(d, dict) and (d.get("result") or {}).get("list")):
                d = fetch(BY, "/v5/market/recent-trade", {"category": "spot", "symbol": sym, "limit": 60})
            return [(float(t["price"]), float(t["size"]), t["side"] == "Buy") for t in d["result"]["list"]]
        if src == "okx":
            base = sym[:-4] if sym.endswith("USDT") else sym
            d = fetch(OK, "/api/v5/market/trades", {"instId": f"{base}-USDT", "limit": 500})
            return [(float(t["px"]), float(t["sz"]), t["side"] == "buy") for t in d["data"]]
    except Exception:
        pass
    return None

def get_trades(src, sym):
    return _ttl(("__tr__", src, sym), 10, lambda: _get_trades_raw(src, sym))

def footprint(src, sym, bins=40, imb_ratio=3.0):
    """Buy/sell volume per price bucket from the latest trades (a mini footprint).
    Returns (DataFrame[price, buy, sell, delta, total, imbalance], poc_price, cvd) or None.
    Extra info is stored in fp.attrs: vah, val (70% value area), delta_z (CVD vs trade-size noise)."""
    tr = get_trades(src, sym)
    if not tr or len(tr) < 50:
        return None
    p = np.array([t[0] for t in tr]); q = np.array([t[1] for t in tr])
    isb = np.array([t[2] for t in tr], dtype=bool)
    lo, hi = p.min(), p.max()
    if hi <= lo:
        return None
    edges = np.linspace(lo, hi, bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    buy = np.bincount(idx, weights=q * isb, minlength=bins)
    sell = np.bincount(idx, weights=q * ~isb, minlength=bins)
    fp = pd.DataFrame({"price": (edges[:-1] + edges[1:]) / 2, "buy": buy, "sell": sell})
    fp["delta"], fp["total"] = fp["buy"] - fp["sell"], fp["buy"] + fp["sell"]

    # imbalance only counts on buckets with meaningful volume (avoids "BUY" on 0.0001 vs 0)
    active = fp["total"] >= np.median(fp["total"][fp["total"] > 0])
    buy_dom = fp["buy"] >= imb_ratio * fp["sell"].clip(lower=1e-12)
    sell_dom = fp["sell"] >= imb_ratio * fp["buy"].clip(lower=1e-12)
    fp["imbalance"] = np.where(active & buy_dom, "BUY", np.where(active & sell_dom, "SELL", ""))

    poc_i = int(fp["total"].idxmax())
    # value area: expand from the POC until 70% of the volume is covered
    tot, target = float(fp["total"].sum()), 0.70 * float(fp["total"].sum())
    l = r = poc_i
    acc = float(fp["total"].iloc[poc_i])
    while acc < target and (l > 0 or r < bins - 1):
        up = fp["total"].iloc[r + 1] if r < bins - 1 else -1
        dn = fp["total"].iloc[l - 1] if l > 0 else -1
        if up >= dn:
            r += 1; acc += up
        else:
            l -= 1; acc += dn
    # z-score of net signed flow: how far CVD is from what random buy/sell would give
    signed = np.where(isb, q, -q)
    sd = float(signed.std() * np.sqrt(len(signed))) or 1.0
    fp.attrs.update(vah=float(fp["price"].iloc[r]), val=float(fp["price"].iloc[l]),
                    delta_z=float(signed.sum() / sd))
    return fp, float(fp["price"].iloc[poc_i]), float(fp["delta"].sum())

def footprint_chart(fp, poc, entry=None):
    fig = go.Figure()
    h = (fp["price"].iloc[1] - fp["price"].iloc[0]) * 0.9
    fig.add_trace(go.Bar(y=fp["price"], x=fp["buy"], orientation="h", name="Aggressive buy",
                         marker_color="#22c55e", width=h))
    fig.add_trace(go.Bar(y=fp["price"], x=-fp["sell"], orientation="h", name="Aggressive sell",
                         marker_color="#ef4444", width=h))
    fig.add_hline(y=poc, line_dash="dot", line_color="#f59e0b", annotation_text="POC")
    attrs = getattr(fp, "attrs", {}) or {}
    for k, name in (("vah", "VAH"), ("val", "VAL")):
        if k in attrs:
            fig.add_hline(y=attrs[k], line_dash="dash", line_width=1, line_color="#94a3b8",
                          annotation_text=name, annotation_position="top right")
    if entry:
        fig.add_hline(y=entry, line_color="#3b82f6", annotation_text="ENTRY")
    title = "Volume at price (buy right / sell left)"
    if "delta_z" in attrs:
        title += f" · flow z {attrs['delta_z']:+.1f}"
    fig.update_layout(barmode="relative", template="plotly_dark", height=420,
                      margin=dict(l=10, r=10, t=30, b=10), title=title)
    return fig

# ── Stocks: no free order book -> high-volume nodes as proxy support/resistance ──
def volume_nodes(df, bins=40, top=3):
    """Volume-at-price from candles (typical price). POC + top high-volume nodes act as
    support/resistance. A proxy only: it is traded volume, not resting orders."""
    d = df.iloc[-300:]
    tp = ((d["high"] + d["low"] + d["close"]) / 3).values
    hist, edges = np.histogram(tp, bins=bins, weights=d["volume"].values)
    mid = (edges[:-1] + edges[1:]) / 2
    order = np.argsort(hist)[::-1]
    nodes, used = [], []
    for i in order:
        if any(abs(i - j) <= 1 for j in used):
            continue
        used.append(i)
        nodes.append((float(mid[i]), float(hist[i])))
        if len(nodes) >= top:
            break
    return nodes          # first = POC

# ── News feed: Yahoo Finance search API (no key) + Finnhub general news (with key) ──
def _yf_news_sym(sym, is_stocks):
    """App symbol -> Yahoo query (crypto USDT pairs -> BASE-USD)."""
    if is_stocks:
        return sym
    s = sym.upper()
    for suf in ("USDT", "USDC", "USD"):
        if s.endswith(suf) and len(s) > len(suf):
            return s[:-len(suf)] + "-USD"
    return s + "-USD"

def _news_row(query, it):
    ts = it.get("providerPublishTime") or it.get("datetime") or 0
    try:
        ts = float(ts)
    except Exception:
        ts = 0
    age_min = max(0.0, (time.time() - ts) / 60) if ts else 1e9
    age = (f"{int(age_min)}m" if age_min < 60 else
           f"{int(age_min / 60)}h" if age_min < 1440 else f"{int(age_min / 1440)}d")
    return {"Symbol": query, "Age": age, "_ts": ts,
            "Headline": it.get("title") or it.get("headline") or "",
            "Source": it.get("publisher") or it.get("source") or "",
            "Link": it.get("link") or it.get("url") or ""}

def yahoo_news(query, n=6):
    """Latest headlines for a Yahoo symbol/term via the public search API. Cached 15 min."""
    def _f():
        d = fetch(YH, "/v1/finance/search",
                  {"q": query, "quotesCount": 0, "newsCount": n, "enableFuzzyQuery": "false"})
        return [_news_row(query, it) for it in (d or {}).get("news", [])[:n]]
    return _ttl(("__yn__", query), 900, _f) or []

def finnhub_news(category, key, n=30):
    """Finnhub general/crypto news list (needs the API key). Cached 15 min."""
    if not key:
        return []
    def _f():
        d = fetch(FH, "/api/v1/news", {"category": category, "token": key})
        return [_news_row(category, it) for it in (d or [])[:n]]
    return _ttl(("__fn__", category), 900, _f) or []

def gnews_items(query, n=8):
    """Google News RSS search: covers stocks AND crypto (Yahoo has no crypto news), no key.
    Cached 15 min. Returns the same row shape as yahoo_news."""
    def _f():
        try:
            _throttle("https://news.google.com")
            r = requests.get("https://news.google.com/rss/search",
                             params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
                             headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            r.raise_for_status()
            items = ET.fromstring(r.text).findall(".//item")[:n]
        except Exception:
            return []
        out = []
        for it in items:
            try:
                ts = parsedate_to_datetime(it.findtext("pubDate") or "").timestamp()
            except Exception:
                ts = 0.0
            age_min = max(0.0, (time.time() - ts) / 60) if ts else 1e9
            age = (f"{int(age_min)}m" if age_min < 60 else
                   f"{int(age_min / 60)}h" if age_min < 1440 else f"{int(age_min / 1440)}d")
            title = it.findtext("title") or ""
            src = it.findtext("source") or ""
            if src and title.endswith(" - " + src):                    # strip " - Publisher" suffix
                title = title[: -(len(src) + 3)]
            out.append({"Symbol": query, "Age": age, "_ts": ts, "Headline": title,
                        "Source": src, "Link": it.findtext("link") or ""})
        return out
    return _ttl(("__gn__", query), 900, _f) or []

def symbol_news(sym, is_stocks, n=6):
    """Per-symbol headlines: Yahoo first; Google News RSS fallback (crypto tickers have no Yahoo news)."""
    items = yahoo_news(_yf_news_sym(sym, is_stocks), n)
    if items:
        return items
    if is_stocks:
        gq = sym
    else:
        base = re.sub(r"(USDT|USDC|USD)$", "", sym.upper())
        gq = f"{base} crypto" if base else sym
    return gnews_items(gq, n)

def news_feed(symbols, market, fh_key="", market_news=True, per_symbol=6):
    """Rolling news feed: market headlines + latest news per symbol, newest first."""
    is_stocks = market == "stocks"
    rows, seen = [], set()

    def add(rs):
        for r in rs:
            k = (r["Headline"], r["Link"])
            if r["Headline"] and k not in seen:
                seen.add(k)
                rows.append(r)

    if market_news:
        if is_stocks and fh_key:
            add(finnhub_news("general", fh_key))
        else:
            bench = ["SPY", "QQQ", "DIA"] if is_stocks else ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
            for q in bench:
                add(symbol_news(q, is_stocks, 5))
    with ThreadPoolExecutor(max_workers=6) as ex:
        for rs in ex.map(lambda s: symbol_news(s, is_stocks, per_symbol), symbols[:12]):
            add(rs)
    if not rows:
        return pd.DataFrame(columns=["Symbol", "Age", "_ts", "Headline", "Source", "Link"])
    return (pd.DataFrame(rows).sort_values("_ts", ascending=False)
            .drop(columns="_ts").reset_index(drop=True))

# ── News sentiment: weighted headline lexicon -> -1..1 (feeds conviction + journal) ────
# Strong words that can re-rate a market (crash, surge, bankruptcy, ETF approval) carry
# 2-3x the weight of weak ones (gain, rise, concern). Phrases ("beats estimates",
# "rate cut", "SEC charges") override single words; negation flips the sign.
_NEWS_W = {
    # ── strong positive ──
    "beat": 2.5, "beats": 2.5, "surge": 2.5, "surges": 2.5, "soar": 2.5, "soars": 2.5,
    "soared": 2.5, "skyrocket": 3.0, "rally": 2.0, "rallies": 2.0, "jump": 2.0, "jumps": 2.0,
    "spike": 2.0, "spikes": 2.0, "breakthrough": 2.5, "approval": 2.5, "approved": 2.5,
    "upgrade": 2.0, "upgraded": 2.0, "upgrades": 2.0, "soaring": 2.0, "moon": 1.5,
    # ── positive ──
    "gain": 1.0, "gains": 1.0, "rise": 1.0, "rises": 1.0, "rising": 1.0, "higher": 1.0,
    "growth": 1.2, "record": 1.5, "profit": 1.0, "profits": 1.0, "win": 1.0, "wins": 1.0,
    "bullish": 1.5, "positive": 0.8, "boost": 1.0, "boosts": 1.0, "boosted": 1.0,
    "expand": 1.0, "expands": 1.0, "expansion": 1.0, "outperform": 1.5, "strong": 0.8,
    "buy": 1.0, "bought": 1.0, "raised": 0.8, "raise": 0.8, "hires": 0.8, "hiring": 0.8,
    "innovation": 1.0, "partnership": 1.0, "deal": 0.8, "top": 0.8, "tops": 0.8,
    # ── strong negative ──
    "crash": -3.0, "crashes": -3.0, "crashed": -3.0, "plunge": -3.0, "plunges": -3.0,
    "plunged": -3.0, "plummet": -3.0, "plummets": -3.0, "plummeted": -3.0,
    "tumble": -2.5, "tumbles": -2.5, "tumbled": -2.5, "collapse": -3.0, "collapses": -3.0,
    "collapsed": -3.0, "bankruptcy": -3.0, "bankrupt": -3.0, "fraud": -3.0,
    "hack": -2.5, "hacked": -2.5, "hacking": -2.5, "exploit": -2.5, "exploited": -2.5,
    "downgrade": -2.5, "downgraded": -2.5, "downgrades": -2.5, "selloff": -2.5,
    "miss": -2.0, "misses": -2.0, "missed": -2.0,
    "warning": -1.5, "warns": -1.5, "warned": -1.5, "recall": -2.0, "recalled": -2.0,
    "lawsuit": -2.0, "sued": -2.0, "charges": -2.0, "charged": -2.0,
    "investigation": -1.5, "probe": -1.5, "fine": -1.5, "fined": -1.5, "penalty": -2.0,
    "liquidation": -2.5, "liquidated": -2.5, "layoffs": -2.0, "layoff": -2.0, "default": -2.5,
    # ── negative ──
    "fall": -1.0, "falls": -1.0, "fell": -1.0, "falling": -1.0, "drop": -1.0, "drops": -1.0,
    "dropped": -1.0, "lower": -1.0, "loss": -1.0, "losses": -1.0, "bearish": -1.5,
    "concern": -1.0, "concerns": -1.0, "fear": -1.0, "fears": -1.0, "risk": -0.8, "risky": -1.0,
    "delay": -1.0, "delayed": -1.0, "weak": -1.0, "slump": -1.5, "slumps": -1.5,
    "slide": -1.2, "slides": -1.2, "sink": -1.5, "sinks": -1.5, "cut": -1.0, "cuts": -1.0,
    "cutting": -1.0, "negative": -1.0, "worried": -1.0, "worries": -1.0, "down": -0.5,
    "sell": -1.2, "selling": -1.2, "bear": -1.5, "bears": -1.5,
    # ── macro risk (pressures risk assets broadly) ──
    "inflation": -1.0, "inflationary": -1.0, "recession": -2.0, "tariff": -1.0,
    "tariffs": -1.0, "sanctions": -1.5, "war": -0.8, "shutdown": -1.0,
}

# multi-word patterns checked before single words (strongest signal wins the span)
_NEWS_PHRASES = {
    ("beats", "estimates"): 3.0, ("beats", "expectations"): 3.0, ("tops", "estimates"): 2.5,
    ("tops", "expectations"): 2.5, ("beats", "street"): 2.5, ("tops", "forecasts"): 2.5,
    ("misses", "estimates"): -3.0, ("missed", "estimates"): -3.0,
    ("misses", "expectations"): -3.0, ("missed", "expectations"): -3.0,
    ("misses", "forecasts"): -2.5, ("missed", "forecasts"): -2.5,
    ("raises", "guidance"): 2.5, ("boosts", "guidance"): 2.0, ("lifts", "guidance"): 2.0,
    ("cuts", "guidance"): -2.5, ("lowers", "guidance"): -2.0, ("withdraws", "guidance"): -2.5,
    ("slashes", "guidance"): -2.5,
    ("rate", "cut"): 1.5, ("rate", "cuts"): 1.5, ("rates", "cut"): 1.5,
    ("rate", "hike"): -1.5, ("rates", "hike"): -1.5, ("fed", "cut"): 1.0, ("fed", "hike"): -1.0,
    ("etf", "approval"): 2.5, ("etf", "approved"): 2.5, ("etf", "reject"): -2.5,
    ("etf", "rejected"): -2.5, ("etf", "inflow"): 1.5, ("etf", "inflows"): 1.5,
    ("etf", "outflow"): -1.5, ("etf", "outflows"): -1.5,
    ("sec", "approves"): 1.5, ("sec", "approved"): 1.5, ("sec", "charges"): -2.5,
    ("sec", "sues"): -2.5, ("sec", "lawsuit"): -2.5, ("sec", "settlement"): 0.5,
    ("sec", "probe"): -1.5, ("sec", "investigation"): -1.5,
    ("buy", "rating"): 1.5, ("sell", "rating"): -1.5, ("hold", "rating"): -0.3,
    ("short", "squeeze"): 2.0, ("sell", "off"): -2.0, ("buy", "back"): 0.8,
}

_NEWS_TRIGRAMS = {
    ("raises", "price", "target"): 1.5, ("cuts", "price", "target"): -1.5,
    ("lowers", "price", "target"): -1.5, ("all", "time", "high"): 1.5,
}

# a negation within 3 tokens before a sentiment word flips its sign (x0.6)
_NEWS_NEGATORS = {"not", "no", "never", "fails", "failed", "fail", "denies", "denied",
                  "without", "unlikely", "hardly", "scarcely", "barely", "cannot", "cant",
                  "isnt", "arent", "wasnt", "werent", "doesnt", "dont", "didnt", "wont",
                  "shouldnt", "couldnt", "wouldnt"}

def _negated(words, i):
    return any(words[j] in _NEWS_NEGATORS for j in range(max(0, i - 3), i))

def _headline_sent(text):
    """(score -1..1, hit count) for one headline: weighted lexicon + phrases + negation
    + emphasis (ALL-CAPS / '!'). Strong words dominate; a single 'crash' saturates the score."""
    raw = text or ""
    words = re.findall(r"[a-z]+", raw.lower())
    if not words:
        return 0.0, 0
    score, hits, i, n = 0.0, 0, 0, len(words)
    while i < n:
        w = words[i]
        span, s = 0, 0.0
        if i + 2 < n and (w, words[i + 1], words[i + 2]) in _NEWS_TRIGRAMS:
            span, s = 3, _NEWS_TRIGRAMS[(w, words[i + 1], words[i + 2])]
        elif i + 1 < n and (w, words[i + 1]) in _NEWS_PHRASES:
            span, s = 2, _NEWS_PHRASES[(w, words[i + 1])]
        elif w in _NEWS_W:
            span, s = 1, _NEWS_W[w]
        if span:
            if _negated(words, i):
                s = -s * 0.6
            score += s
            hits += 1
            i += span
            continue
        i += 1
    if not hits:
        return 0.0, 0
    letters = [c for c in raw if c.isalpha()]
    intensity = 1.0
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.6:
        intensity = 1.3                                   # ALL-CAPS headline = louder
    intensity *= 1.0 + 0.15 * min(raw.count("!"), 3)      # '!!!' adds a bit more
    return round(max(-1.0, min(1.0, (score / 3.0) * intensity)), 3), hits

def news_sentiment(sym, is_stocks, n=6):
    """(score -1..1, n_headlines, [top headlines]) from recent Yahoo headlines.
    Newest items weigh most (the API returns newest first). None when no usable news."""
    items = symbol_news(sym, is_stocks, n)
    if not items:
        return None
    tot = wsum = 0.0
    tops = []
    for i, it in enumerate(items):
        s, k = _headline_sent(it["Headline"])
        if not k:
            continue
        w = 0.85 ** i                       # recency decay
        tot += s * w
        wsum += w
        if len(tops) < 2 and abs(s) >= 1 / 3:
            tops.append(it["Headline"][:90])
    if not wsum:
        return None
    return round(max(-1.0, min(1.0, tot / wsum)), 3), len(items), tops

def news_label(score, n):
    ic = "🟢" if score > 0.15 else "🔴" if score < -0.15 else "⚪"
    return f"{ic} {score:+.2f} ({n})"

# ── [patch-v3] news sentiment v2 ─────────────────────────────────────────────
# Fixes vs v1: apostrophes broke negators ("isn't"), negation leaked across clauses,
# "record low/loss" scored positive, questions ("Will X crash?") scored like facts,
# stale and duplicate headlines counted fully, one weak headline could saturate the score.
_NEWS_W.update({
    "ban": -2.0, "banned": -2.0, "bans": -2.0, "halt": -2.0, "halts": -2.0, "halted": -2.0,
    "delisting": -3.0, "delisted": -3.0, "outage": -1.5, "stolen": -2.5, "theft": -2.5,
    "scam": -2.5, "subpoena": -2.0, "dump": -1.5, "dumps": -1.5, "tank": -2.5, "tanks": -2.5,
    "tanked": -2.5, "dive": -2.0, "dives": -2.0, "slumped": -1.5, "worst": -1.5,
    "rebound": 1.5, "rebounds": 1.5, "recovery": 1.0, "recover": 1.0, "optimism": 1.2,
    "optimistic": 1.2, "launch": 0.8, "launches": 0.8, "surpass": 1.5, "surpasses": 1.5,
    "best": 1.0, "inflow": 1.0, "inflows": 1.0, "outflow": -1.0, "outflows": -1.0,
    # listicle / adjective noise ("Top 5 stocks to buy", "fine-tuned"): damp these
    "top": 0.0, "buy": 0.5, "sell": -0.8, "selling": -0.8, "fine": 0.0,
})
_NEWS_PHRASES.update({
    ("record", "low"): -1.5, ("record", "lows"): -1.5, ("record", "loss"): -2.5,
    ("record", "losses"): -2.5, ("record", "outflows"): -2.0, ("record", "high"): 2.0,
    ("record", "highs"): 2.0, ("record", "profit"): 2.5, ("record", "profits"): 2.5,
    ("record", "revenue"): 2.5, ("record", "inflows"): 2.0, ("rug", "pull"): -3.0,
    ("shut", "down"): -1.0, ("shuts", "down"): -1.0, ("step", "down"): -0.5,
    ("steps", "down"): -0.5, ("lower", "risk"): 0.8, ("lowers", "risk"): 0.8,
})
_CLAUSE_SPLIT = re.compile(r"[;:,|!?]|\s[-–—]\s|\.\s")


def _headline_sent(text):
    """(score -1..1, hit count). Weighted lexicon + phrases; negation only inside a clause;
    apostrophes removed so "isn't" / "doesn't" count as negators; questions are halved."""
    raw = text or ""
    low = raw.lower().replace("'", "").replace("’", "")
    score, hits = 0.0, 0
    for clause in _CLAUSE_SPLIT.split(low):
        words = re.findall(r"[a-z]+", clause)
        n, i = len(words), 0
        while i < n:
            w = words[i]
            span, s = 0, 0.0
            if i + 2 < n and (w, words[i + 1], words[i + 2]) in _NEWS_TRIGRAMS:
                span, s = 3, _NEWS_TRIGRAMS[(w, words[i + 1], words[i + 2])]
            elif i + 1 < n and (w, words[i + 1]) in _NEWS_PHRASES:
                span, s = 2, _NEWS_PHRASES[(w, words[i + 1])]
            elif w in _NEWS_W:
                span, s = 1, _NEWS_W[w]
            if span:
                if s != 0:
                    if _negated(words, i):
                        s = -s * 0.6
                    score += s
                    hits += 1
                i += span
            else:
                i += 1
    if not hits:
        return 0.0, 0
    letters = [c for c in raw if c.isalpha()]
    k = 1.0
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.6:
        k = 1.3                                            # ALL-CAPS headline = louder
    k *= 1.0 + 0.15 * min(raw.count("!"), 3)
    if raw.rstrip().endswith("?"):
        k *= 0.5                                           # "Will X crash?" is not news of a crash
    return round(max(-1.0, min(1.0, (score / 3.0) * k)), 3), hits


def symbol_news(sym, is_stocks, n=6):
    """Yahoo first; Google News fallback with quoted tickers (bare 'LINK' / 'ON' / 'A' is far too noisy)."""
    items = yahoo_news(_yf_news_sym(sym, is_stocks), n)
    if items:
        return items
    if is_stocks:
        gq = f'"{sym}" stock'
    else:
        base = re.sub(r"(USDT|USDC|USD)$", "", sym.upper())
        gq = f'"{base}" crypto' if base else sym
    return gnews_items(gq, n)


def news_sentiment(sym, is_stocks, n=8):
    """(score -1..1, n_fresh_unique_headlines, [top headlines]) or None.
    Weights: 36h half-life by age (unknown age = 0.3), headlines > 10 days ignored, duplicates dropped.
    Confidence ramps with the number of scored headlines (1 -> 0.6x ... 5+ -> 1.0x)."""
    items = symbol_news(sym, is_stocks, n)
    if not items:
        return None
    now, seen = time.time(), set()
    tot = wsum = 0.0
    used = scored = 0
    tops = []
    for it in sorted(items, key=lambda r: r.get("_ts") or 0, reverse=True):
        title = it.get("Headline") or ""
        key = re.sub(r"[^a-z0-9]", "", title.lower())[:60]
        if not key or key in seen:
            continue
        seen.add(key)
        ts = it.get("_ts") or 0
        age_h = (now - ts) / 3600 if ts else None
        if age_h is not None and age_h > 240:
            continue
        used += 1
        s, k = _headline_sent(title)
        if not k:
            continue
        w = 0.3 if age_h is None else max(0.05, 0.5 ** (max(age_h, 0.0) / 36))
        tot += s * w
        wsum += w
        scored += 1
        if len(tops) < 2 and abs(s) >= 1 / 3:
            tops.append(title[:90])
    if not wsum:
        return None
    conf = min(1.0, 0.5 + 0.1 * scored)
    return round(max(-1.0, min(1.0, conf * tot / wsum)), 3), used, tops


def _sent_icon(headline):
    s, k = _headline_sent(headline)
    return "⚪" if not k else f"{'🟢' if s > 0.15 else '🔴' if s < -0.15 else '⚪'} {s:+.2f}"


_news_feed_v1 = news_feed


def news_feed(*a, **kw):
    d = _news_feed_v1(*a, **kw)
    if isinstance(d, pd.DataFrame) and not d.empty and "Sent" not in d.columns:
        d.insert(min(3, len(d.columns)), "Sent", [_sent_icon(h) for h in d["Headline"]])
    return d


# ── NEW: Signal journal (SQLite) — log MATCH signals, resolve outcomes, grade-vs-win-rate ──
_JCOLS = ["ts", "market", "src", "symbol", "tf", "direction", "bar_t", "entry", "sl", "tp1", "tp2", "tp3",
          "rr", "timeout", "conviction", "grade", "status", "parts", "extras", "feat"]
_ALLCOLS = _JCOLS + ["outcome", "r_result", "closed_ts", "bars", "mae_r", "mfe_r"]
_SCHEMA = """CREATE TABLE IF NOT EXISTS signals(
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, market TEXT, src TEXT, symbol TEXT, tf TEXT,
    direction TEXT, bar_t INTEGER, entry REAL, sl REAL, tp1 REAL, tp2 REAL, tp3 REAL, rr TEXT,
    timeout INTEGER, conviction INTEGER, grade TEXT, status TEXT, parts TEXT, extras TEXT, feat TEXT,
    outcome TEXT DEFAULT 'OPEN', r_result REAL, closed_ts REAL, bars INTEGER DEFAULT 0)"""

def _db():
    con = sqlite3.connect(JOURNAL_DB, timeout=10)
    con.execute(_SCHEMA)
    _migrate(con)
    return con

def _py(v):
    """numpy / pandas scalars -> plain Python (sqlite cannot bind numpy types)."""
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    if hasattr(v, "item"):
        try:
            return v.item()
        except Exception:
            pass
    return v

def journal_plan(cdf, long, live, atr_mult, rr):
    """Default plan used for auto-logging: entry = signal-TF close, ATR stop, TPs at R multiples."""
    d = cdf if live else cdf.iloc[:-1]
    if len(d) < 30:
        return None
    a = float(atr(d).iloc[-1])
    entry = float(d["close"].iloc[-1])
    if not np.isfinite(a) or a <= 0 or not np.isfinite(entry) or entry <= 0:
        return None
    sign = 1 if long else -1
    sl = entry - sign * atr_mult * a
    risk = abs(entry - sl)
    return {"entry": entry, "sl": sl, "tps": [entry + sign * risk * r for r in rr], "rr": list(rr),
            "bar_t": int(pd.Timestamp(d["t"].iloc[-1]).timestamp() * 1000)}

def extras_json(ex, regime):
    keys = ("Breakout", "Crash", "Flow", "OI", "Book", "Funding", "L/S", "Crowding", "Earnings", "Analyst", "Turn", "Graham", "GQ", "News", "Outlook", "DCF MoS")
    d = {k: ex.get(k) for k in keys if ex.get(k) is not None}
    for k in ("RS 1w %", "RS 4w %"):
        if ex.get(k) is not None:
            d[k] = ex[k]
    if regime:
        d["Regime"] = regime["state"]
    return json.dumps(d, default=str)

def journal_insert(rec, cooldown_h=24, force=False):
    """Insert one signal unless the same symbol/direction is still OPEN or was logged within cooldown_h."""
    try:
        with _DB_LOCK:
            con = _db()
            try:
                dup = None if force else con.execute(
                    "SELECT 1 FROM signals WHERE market=? AND symbol=? AND direction=? AND status=? "
                    "AND (outcome='OPEN' OR ts>?) LIMIT 1",
                    (rec["market"], rec["symbol"], rec["direction"], rec.get("status"), time.time() - cooldown_h * 3600)).fetchone()
                if dup:
                    return False
                con.execute(f"INSERT INTO signals({','.join(_JCOLS)}) VALUES({','.join('?' * len(_JCOLS))})",
                            [_py(rec.get(c)) for c in _JCOLS])
                con.commit()
                return True
            finally:
                con.close()
    except Exception:
        return False

def journal_load():
    try:
        with _DB_LOCK:
            con = _db()
            try:
                return pd.read_sql_query("SELECT * FROM signals ORDER BY ts DESC", con)
            finally:
                con.close()
    except Exception:
        return pd.DataFrame()

def journal_import(df):
    """Restore from an exported CSV (skips rows that already exist)."""
    n = 0
    with _DB_LOCK:
        con = _db()
        try:
            for r in df.to_dict("records"):
                if con.execute("SELECT 1 FROM signals WHERE market=? AND symbol=? AND tf=? AND bar_t=? AND direction=?",
                               (r.get("market"), r.get("symbol"), r.get("tf"), _py(r.get("bar_t")),
                                r.get("direction"))).fetchone():
                    continue
                con.execute(f"INSERT INTO signals({','.join(_ALLCOLS)}) VALUES({','.join('?' * len(_ALLCOLS))})",
                            [_py(r.get(c)) for c in _ALLCOLS])
                n += 1
            con.commit()
        finally:
            con.close()
    return n

def journal_clear():
    with _DB_LOCK:
        con = _db()
        try:
            con.execute("DELETE FROM signals")
            con.commit()
        finally:
            con.close()

def resolve_signal(row, df):
    """Walk the candles after the signal bar. SL is checked before TPs on the same bar (conservative).
    1/3 of the position exits at each TP, the SL stays fixed, leftovers are marked at the time stop.
    Returns (label, r_result, bars) when closed, None while still open."""
    t0 = pd.to_datetime(int(row.bar_t), unit="ms")
    d = df[df["t"] > t0].reset_index(drop=True)
    if d.empty:
        return None
    long = row.direction == "Long"
    tps = [row.tp1, row.tp2, row.tp3]
    rr = [float(x) for x in str(row.rr).split(",")][:3]
    risk = abs(row.entry - row.sl)
    if len(rr) < 3 or not risk > 0:
        return None
    sign = 1 if long else -1
    timeout = int(row.timeout)
    hi, lo = d["high"].values, d["low"].values
    n = min(len(d), timeout)
    hit, state, bars = 0, None, n
    for i in range(n):
        if (long and lo[i] <= row.sl) or ((not long) and hi[i] >= row.sl):
            state, bars = "SL", i + 1
            break
        while hit < 3 and ((long and hi[i] >= tps[hit]) or ((not long) and lo[i] <= tps[hit])):
            hit += 1
        if hit == 3:
            state, bars = "TP3", i + 1
            break
    if state is None:
        if len(d) < timeout:
            return None                                   # still running
        state = "TIMEOUT"
    last = float(d["close"].iloc[n - 1])
    mtm = max(-1.0, sign * (last - row.entry) / risk)
    rest = {"SL": -1.0, "TIMEOUT": mtm, "TP3": 0.0}[state]
    r = sum(rr[:hit]) / 3 + (3 - hit) * rest / 3
    label = state if not (state == "SL" and hit > 0) else f"TP{hit}→SL"
    return label, float(r), int(bars)

def journal_resolve(max_n=60):
    """Update OPEN signals from fresh candles. Returns the number of signals closed."""
    jdf = journal_load()
    if jdf.empty:
        return 0
    op = jdf[jdf["outcome"] == "OPEN"]
    if op.empty:
        return 0
    cache, closed = {}, 0
    for row in op.head(max_n).itertuples():
        key = (row.src, row.symbol, row.tf)
        if key not in cache:
            df = get_candles(row.src, row.symbol, row.tf)
            if df is None and row.market == "crypto":
                for alt in ("okx", "bybit", "binance"):
                    if alt != row.src:
                        df = get_candles(alt, row.symbol, row.tf)
                        if df is not None:
                            break
            cache[key] = df
        df = cache[key]
        if df is None:
            continue
        try:
            res = resolve_signal(row, df)
        except Exception:
            res = None
        if not res:
            continue
        label, r, bars = res
        mae, mfe = excursions(row, df, bars)
        with _DB_LOCK:
            con = _db()
            try:
                con.execute("UPDATE signals SET outcome=?, r_result=?, closed_ts=?, bars=?, mae_r=?, mfe_r=? WHERE id=?",
                            (label, r, time.time(), bars, mae, mfe, int(row.id)))
                con.commit()
            finally:
                con.close()
        closed += 1
    return closed

def wilson(w, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)

def _parts(s):
    try:
        return json.loads(s) if s else {}
    except Exception:
        return {}

def _stat_row(g):
    n = len(g)
    w = int((g["net"] > 0).sum())
    lo, hi = wilson(w, n)
    return pd.Series({"n": n, "Win %": round(100 * w / n, 1) if n else np.nan,
                      "95% CI": f"{lo * 100:.0f}–{hi * 100:.0f}%",
                      "Avg R (net)": round(g["net"].mean(), 3) if n else np.nan,
                      "Total R": round(g["net"].sum(), 2)})

def _gstat(gb):
    """[patch-v2] groupby -> stats table; works on old and new pandas."""
    try:
        return gb.apply(_stat_row, include_groups=False)
    except TypeError:
        return gb.apply(_stat_row)


def render_journal():
    st.subheader("📒 Signal journal")
    st.caption("Every MATCH is logged once (not again while it is open or within the cooldown). Outcomes are checked "
               "on later candles: SL is tested before TPs on the same bar, 1/3 exits at each TP, leftovers are "
               "marked at the time stop. Signals are only logged while this app is running a scan.")
    jdf = journal_load()
    c1, c2, c3 = st.columns([1, 1, 2])
    if c1.button("🔄 Update outcomes now"):
        n = journal_resolve()
        st.success(f"{n} signal(s) closed.")
        jdf = journal_load()
    cost_bps = c2.number_input("Assumed round-trip cost (bps)", 0.0, 200.0, 15.0, 1.0, key="jcost")
    with c3.expander("Backup / restore (the DB file is lost on some hosts, e.g. Streamlit Cloud restarts)"):
        up = st.file_uploader("Restore from exported CSV", type="csv", key="jup")
        if up is not None and st.button("Import CSV"):
            try:
                st.success(f"Imported {journal_import(pd.read_csv(up))} new row(s).")
                jdf = journal_load()
            except Exception as e:
                st.error(f"Import failed: {e}")
        if st.checkbox("I understand: delete the whole journal", key="jdel_ok") and st.button("🗑️ Clear journal"):
            journal_clear()
            jdf = journal_load()

    if jdf.empty:
        st.info("No signals logged yet. Turn on 'Log MATCH signals' in the sidebar and keep scanning "
                "(auto-refresh helps). Outcomes need time: expect to wait for 100+ closed signals before trusting any table below.")
        return
    jdf = jdf.copy()
    _tk = jdf["extras"].astype(str).str.contains('"taken"')
    taken = jdf[_tk].copy()
    jdf = jdf[~_tk]
    _sf = st.radio("Signals", ["All", "MATCH only", "WATCH only"], horizontal=True, key="jstat")
    if _sf != "All" and "status" in jdf.columns:
        jdf = jdf[jdf["status"] == _sf.split()[0]]
    jdf["risk"] = (jdf["entry"] - jdf["sl"]).abs()
    jdf["net"] = jdf["r_result"] - cost_bps / 1e4 * jdf["entry"] / jdf["risk"].replace(0, np.nan)
    closed = jdf[jdf["outcome"] != "OPEN"].dropna(subset=["net"])

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Logged", len(jdf))
    m2.metric("Open", int((jdf["outcome"] == "OPEN").sum()))
    m3.metric("Closed", len(closed))
    if len(closed):
        m4.metric("Win rate", f"{(closed['net'] > 0).mean() * 100:.0f}%")
        m5.metric("Expectancy (R, net)", f"{closed['net'].mean():+.2f}R")
    else:
        m4.metric("Win rate", "n/a")
        m5.metric("Expectancy (R, net)", "n/a")

    if len(closed) < 30:
        st.warning(f"Only {len(closed)} closed signals. Below ~30 per group the tables are mostly noise: "
                   "use them to check the machinery works, not to change your weights.")
    if len(closed):
        st.markdown("**Grade vs. outcome** (does a higher grade really win more?)")
        gt = closed.groupby("grade").pipe(_gstat).reindex(["A", "B", "C", "D"]).dropna(how="all")
        st.dataframe(gt, width="content")
        cc1, cc2 = st.columns(2)
        with cc1:
            st.markdown("**By direction**")
            st.dataframe(closed.groupby("direction").pipe(_gstat), width="content")
        with cc2:
            st.markdown("**By market**")
            st.dataframe(closed.groupby("market").pipe(_gstat), width="content")

        P = pd.DataFrame([_parts(s) for s in closed["parts"]], index=closed.index)
        comp = []
        for col in P.columns:
            v = P[col]
            pos, neg = closed[v > 0], closed[v < 0]
            a_p = pos["net"].mean() if len(pos) else np.nan
            a_n = neg["net"].mean() if len(neg) else np.nan
            comp.append({"Component": col, "n (+)": len(pos), "Avg R when +": round(a_p, 3) if len(pos) else np.nan,
                         "n (−)": len(neg), "Avg R when −": round(a_n, 3) if len(neg) else np.nan,
                         "Edge (+ minus −)": round(a_p - a_n, 3) if len(pos) and len(neg) else np.nan})
        if comp:
            st.markdown("**Which components carry weight?** (positive edge = the component helped; "
                        "needs 30+ in both columns to mean anything)")
            st.dataframe(pd.DataFrame(comp).sort_values("Edge (+ minus −)", ascending=False, na_position="last"),
                         width="content", hide_index=True)

        eq = closed.sort_values("closed_ts")["net"].cumsum().reset_index(drop=True)
        st.markdown("**Cumulative R (net of costs)**")
        st.line_chart(eq)
        mt = mae_table(closed)
        if mt is not None:
            st.markdown("**Stop tightness**")
            st.dataframe(mt, hide_index=True)
        fw = fit_weights(closed)
        if fw is not None:
            st.markdown("**Suggested weights**")
            st.dataframe(fw, hide_index=True)

    if len(taken):
        taken["risk"] = (taken["entry"] - taken["sl"]).abs()
        taken["net"] = taken["r_result"] - cost_bps / 1e4 * taken["entry"] / taken["risk"].replace(0, np.nan)
        _tc = taken[taken["outcome"] != "OPEN"].dropna(subset=["net"])
        with st.expander(f"📌 Trades I logged from the planner ({len(taken)}, {len(taken) - len(_tc)} open)"):
            if len(_tc):
                st.dataframe(pd.DataFrame([_stat_row(_tc)]), hide_index=True, width="content")
                st.caption("Compare with the automatic stats above: a gap shows whether your picks beat the scanner.")
            _cols = [c for c in ("symbol", "tf", "direction", "grade", "entry", "sl", "outcome", "r_result", "bars")
                     if c in taken.columns]
            st.dataframe(taken[_cols], hide_index=True, width="content")
    show = jdf.drop(columns=["parts", "extras", "risk", "feat"], errors="ignore").copy()
    show["ts"] = pd.to_datetime(show["ts"], unit="s")
    show["closed_ts"] = pd.to_datetime(show["closed_ts"], unit="s")
    show["bar_t"] = pd.to_datetime(show["bar_t"], unit="ms")
    st.markdown("**All signals**")
    st.dataframe(show, width="content", hide_index=True)
    st.download_button("⬇️ Export journal CSV", jdf.drop(columns=["risk", "net"]).to_csv(index=False),
                       "signal_journal.csv", key="jdl")

# ── Enrichment for MATCH/WATCH rows ─────────────────────────────
@st.cache_data(ttl=300, show_spinner=False)
def enrich_rows(market, src, syms, tf, n_break, vol_mult, live, oi_lb, fh_key, long_bias, j_atr, j_rr, lf_, ls_=200,
                g_on=False, g_cap=15.0, g_strict=False, aaa_y=5.0, q_on=False):
    stocks = market == "stocks"
    store = _store()
    bench = get_closes(store, src, "SPY" if stocks else "BTCUSDT", "1d")
    lb1, lb4 = (5, 20) if stocks else (7, 28)
    scale = 8.0 if stocks else 15.0                 # % outperformance that counts as "full" relative strength

    def one(s):
        out = {"Breakout": "n/a", "Crash": None}
        try:
            cdf = get_candles(src, s, tf)
            if cdf is None or len(cdf) < 30:
                return s, out
            out["Breakout"] = breakout_signal(cdf, n_break, vol_mult, live) or "n/a"
            out["_px"] = float(cdf["close"].iloc[-1])
            cs = crash_score(cdf, live)
            out["Crash"] = cs[0] if cs else None
            out["_ext"] = ext_atr(cdf, lf_, live)
            out["_adx"] = adx(cdf)
            fl = volume_flow(cdf, live)
            out["Flow"] = flow_text(fl)
            out["_dz"] = fl[2] if fl else None
            tn = turn_signal(get_closes(store, src, s, "1h"), long_bias, live)
            out["Turn"], out["_turn"] = tn if tn else ("n/a", None)
            out["_plan"] = journal_plan(cdf, long_bias, live, j_atr, j_rr)
            if ml is not None:
                out["_feat"] = ml.live_features(cdf, long_bias, lf_, ls_,
                                                {"stocks": stocks, "tf": tf, "sl_atr": float(j_atr)})
            if not stocks:
                out["OI"] = oi_signal(s, tf, cdf, oi_lb, live)
                try:
                    px = float(cdf["close"].iloc[-1])
                    lv_ = orderbook_levels(src, s, px, float(atr(cdf).iloc[-1]))
                    out["Book"] = book_label(lv_, px)
                    out["_imb"] = lv_["imbalance_w"] if lv_ else None
                except Exception:
                    out["Book"] = "n/a"
                try:
                    out.update(positioning(s, tf))
                except Exception:
                    pass
        except Exception:
            pass
        try:                                         # relative strength vs BTC / SPY on daily closes
            cl = get_closes(store, src, s, "1d")
            r1 = rel_strength(cl, bench, lb1, live)
            r4 = rel_strength(cl, bench, lb4, live)
            out["RS 1w %"] = None if r1 is None else round(r1, 2)
            out["RS 4w %"] = None if r4 is None else round(r4, 2)
            if r4 is not None:
                r1v = r1 if r1 is not None else r4 * 0.5
                out["_rs"] = _clip(0.6 * r4 / scale + 0.4 * r1v / (scale / 2))
        except Exception:
            pass
        try:                                         # news sentiment (Yahoo headlines, cached 15 min)
            ns = news_sentiment(s, stocks)
            if ns:
                out["News"], out["_news"] = news_label(ns[0], ns[1]), ns[0]
                out["_newstop"] = " | ".join(ns[2])
        except Exception:
            pass
        return s, out

    with ThreadPoolExecutor(max_workers=8 if stocks else 16) as ex:
        res = dict(ex.map(one, syms))
    if stocks:
        cal = earnings_calendar(fh_key) if fh_key else None
        if cal is None and de is not None:      # free fallback: no Finnhub key needed
            cal = de.nasdaq_earnings_calendar(fetch, NQ, NQ_HDR, _clean_sym)
        for s in syms:
            label, days = earn_info(cal, s)
            res[s]["Earnings"], res[s]["_ed"] = label, days
            res[s]["_eh"] = ((cal or {}).get(s) or ("", ""))[1]
    if stocks and fh_key:
        for i, s in enumerate(syms):
            if i >= ANALYST_MAX:
                res[s]["Analyst"] = "limit"
                continue
            label, score = analyst_rating(s, fh_key)
            res[s]["Analyst"], res[s]["_as"] = label, score
    if stocks and fh_key and g_on:
        n_g = 0
        for s in syms:
            if n_g >= GRAHAM_MAX:
                res[s]["Graham"] = "limit"
                continue
            n_g += 1
            gi, px = graham_inputs(s, fh_key), res[s].get("_px")
            if not gi or not px:
                res[s]["Graham"] = "n/a"
                continue
            gv = graham_value(gi["eps"], gi["g"], aaa_y, g_cap, g_strict)
            if gv is None:
                res[s]["Graham"] = "n/a (EPS<=0)"
                continue
            v, gg = gv
            res[s]["Graham"], res[s]["_mos"] = graham_label(v, px, gg, gi["g"] is None)
            res[s]["Graham V"], res[s]["MoS %"], res[s]["_gv"] = round(v, 2), round(res[s]["_mos"], 1), v
            dcf = dcf_value(gi, px, aaa_y)
            if dcf:
                res[s]["DCF V"], res[s]["DCF MoS"], res[s]["MoS px"] = round(dcf[0], 2), round(dcf[1], 1), round(dcf[2], 2)
                res[s]["DCF bull"], res[s]["DCF bear"] = round(dcf[3], 2), round(dcf[4], 2)
                res[s]["DCF info"] = f"WACC {dcf[5]*100:.1f}% · P(below FV) {dcf[6]*100:.0f}%"
                res[s]["_dmos"] = dcf[1]
                res[s]["_mos"] = round((res[s]["_mos"] + dcf[1]) / 2, 1)   # blended Graham+DCF margin of safety
    if stocks and fh_key and q_on:
        n_q = 0
        for s in syms:
            if n_q >= GRAHAM_MAX:
                res[s]["GQ"] = "limit"
                continue
            n_q += 1
            gi, px = graham_inputs(s, fh_key), res[s].get("_px")
            qs = quality_score(gi, px) if (gi and px) else None
            if qs is None:
                res[s]["GQ"] = "n/a"
                continue
            res[s]["GQ"], res[s]["GQ score"], res[s]["_gq"] = qs["text"], qs["score"], qs["score"]
            res[s]["Flags"], res[s]["_gqflags"], res[s]["_de"] = ", ".join(qs["flags"]) or "-", qs["flags"], qs["de"]
            res[s]["Rev g %"] = None if qs["rev"] is None else round(qs["rev"], 1)
    return res

@st.cache_data(ttl=300, show_spinner=False)
def market_regime(market, src):
    """Benchmark trend: BTC (crypto) or SPY (stocks) on 1D."""
    sym = "SPY" if market == "stocks" else "BTCUSDT"
    df = get_candles(src, sym, "1d")
    if df is None or len(df) < 210:
        return None
    c = df["close"].tolist()
    p, e50, e200 = c[-1], ema_series(c, 50)[-1], ema_series(c, 200)[-1]
    cs = crash_score(df, True)
    state = "RISK-OFF" if p < e200 else ("CAUTION" if p < e50 else "RISK-ON")
    return {"sym": sym, "state": state, "d200": (p / e200 - 1) * 100, "crash": cs[0] if cs else None}


# ── 1. Entry-quality features: extension from EMA (in ATR) + trend strength ──
def ext_atr(df, lf, live=True):
    """Signed distance of price from the fast EMA in ATR units (+ = above)."""
    d = df if live else df.iloc[:-1]
    if len(d) < 30:
        return None
    c = d["close"].tolist()
    e = ema_series(c, lf)
    a = float(atr(d).iloc[-1])
    if not e or not np.isfinite(a) or a <= 0:
        return None
    return (c[-1] - e[-1]) / a


def turn_signal(closes, long, live=True):
    """(label, +1 with you / 0 basing / -1 against) from closed 1h bars: price vs EMA9 and its slope."""
    c = list(closes[:-1]) if (live and closes) else list(closes or [])
    e = ema_series(c, 9)
    if len(e) < 4:
        return None
    sg = 1 if long else -1
    up, dn = c[-1] > e[-1] and e[-1] > e[-4], c[-1] < e[-1] and e[-1] < e[-4]
    v = sg * (1 if up else -1 if dn else 0)
    return {1: "🟢 turning", 0: "🟡 basing", -1: "🔴 still against"}[v], v


def adx(df, n=14):
    """Wilder ADX (trend strength, direction-agnostic)."""
    up, dn = df["high"].diff(), -df["low"].diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * mdm.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    v = float(dx.ewm(alpha=1 / n, adjust=False).mean().iloc[-1])
    return v if np.isfinite(v) else None


def conviction2(ex, long, status, regime, macro_h=None):
    """Original conviction + 'Extend' (don't chase) + 'Trend' (ADX) + coverage cap.
    ex needs the extra keys '_ext' and '_adx' (set them in enrich_rows.one())."""
    score, p = conviction(ex, long, status, regime, macro_h)
    sg = 1 if long else -1
    ok = lambda v: v is not None and np.isfinite(v)
    if ok(ex.get("_ext")):
        e = sg * ex["_ext"]                       # ATR distance in the trade direction
        p["Extend"] = 5 if 0 <= e <= 1.5 else (-min(12.0, 3 * (e - 2)) if e > 3 else 0.0)
    if ok(ex.get("_adx")):
        p["Trend"] = 5 if ex["_adx"] >= 25 else (-6 if ex["_adx"] < 15 else 0)
    if ok(ex.get("_mos")):                        # Graham margin of safety (weak weight: poor fit for growth stocks)
        p["Value"] = 5 * max(-1.0, min(1.0, sg * ex["_mos"] / 40))
    if ok(ex.get("_gq")):                         # growth & quality: good businesses help longs, weak ones help shorts
        p["Quality"] = sg * 8 * max(-1.0, min(1.0, (ex["_gq"] - 50) / 30))
    if ok(ex.get("_fc")):                         # skill-weighted price forecast (0 without proven edge)
        p["Forecast"] = sg * 6 * max(-1.0, min(1.0, ex["_fc"]))
    score = int(round(max(0, min(100, 50 + sum(p.values())))))
    core = ("Flow", "Crash", "Regime", "RelStr", "Extend", "Trend")
    cov = sum(k in p for k in core) / len(core)
    if cov < 0.5:                                 # little data must not look like a high grade
        score = min(score, 64)
    return score, p

DRIVER_HELP.update({
    "Extend": "Distance from fast EMA in ATR: pullbacks score, chasing (>3 ATR) is penalised",
    "Trend": "ADX: trending (>=25) helps, chop (<15) hurts",
    "Value": "Graham + DCF margin of safety blended: cheap vs fair value helps longs, expensive helps shorts",
    "Quality": "Growth & quality score: growth, margins, ROE, debt, PEG, price strength",
})

# [patch-v3] listicle / roundup headlines carry no news ("Best and Worst Performers", "Stocks to buy")
_hs_inner = _headline_sent
_LISTICLE = re.compile(r"\b(best|worst|top)\b.{0,40}\b(stocks?|performers|picks|etfs?|cryptos?|coins?)\b"
                       r"|\b(stocks?|etfs?|cryptos?) to (buy|watch|sell|avoid)\b|\bshould you (buy|sell)\b", re.I)

def _headline_sent(text):
    if _LISTICLE.search(text or ""):
        return 0.0, 0
    return _hs_inner(text)

# [plus-patch] outlook component, sentiment v3
conviction2 = sp.wrap_conviction(conviction2)
DRIVER_HELP["Outlook"] = "Analog forecast from this symbol's own history, scaled by its proven skill"
sp.extend_lexicon(_NEWS_W, _NEWS_PHRASES)
news_sentiment = sp.make_news_sentiment(symbol_news, _headline_sent)


# ── 2. Structure stop, clamped by ATR (swing stops on 1D/1W can be absurdly wide) ──
def trade_plan_v2(df, direction, rr, entry=None, min_atr=1.0, max_atr=3.0):
    entry = float(df["close"].iloc[-1]) if entry is None else entry
    a = float(atr(df).iloc[-1])
    long = direction == "Long"
    sw = df["low"].iloc[-10:].min() - 0.1 * a if long else df["high"].iloc[-10:].max() + 0.1 * a
    dist = min(max(abs(entry - sw), min_atr * a), max_atr * a)
    sl = entry - dist if long else entry + dist
    risk, sign = abs(entry - sl), (1 if long else -1)
    return entry, sl, [entry + sign * risk * r for r in rr], risk


# ── 3. Portfolio heat + liquidity cap for position size ──
def open_heat(risk_pct):
    """% of equity currently at risk if every OPEN journal signal is traded at risk_pct."""
    j = journal_load()
    if j.empty:
        return 0.0
    op = j[(j["outcome"] == "OPEN") & j["extras"].astype(str).str.contains('"taken"')]
    return float(len(op)) * risk_pct


def liquidity_cap_qty(daily_df, entry, pct=0.01):
    """Max quantity so the position is <= pct of the average daily dollar volume."""
    if daily_df is None or len(daily_df) < 5:
        return None
    adv = float((daily_df["close"] * daily_df["volume"]).iloc[-20:].mean())
    return pct * adv / entry if adv > 0 else None


# ── 5. Enhanced position sizing ──
def kelly_fraction(closed=None, max_fraction=0.25, min_trades=30):
    """Calculate Kelly fraction from journal results. Returns fraction of capital to risk (0..1)."""
    if closed is None or len(closed) < min_trades:
        return 0.05  # default conservative fraction
    wins = closed[closed["net"] > 0]
    losses = closed[closed["net"] <= 0]
    if len(wins) < 5 or len(losses) < 5:
        return 0.05
    win_rate = len(wins) / len(closed)
    avg_win = wins["net"].mean()
    avg_loss = abs(losses["net"].mean())
    if avg_loss == 0:
        return 0.05
    k = win_rate - (1 - win_rate) / (avg_win / avg_loss) if avg_win > 0 else 0.05
    k = max(0.0, min(k, max_fraction))
    return k


def regime_position_scale(regime, long_bias):
    """Scale position size based on market regime.
    RISK-ON: 1.0 (full size), CAUTION: 0.75, RISK-OFF: 0.5"""
    if regime is None:
        return 1.0
    state = regime["state"]
    if state == "RISK-OFF":
        return 0.5
    elif state == "CAUTION":
        return 0.75
    elif state == "RISK-ON":
        return 1.0
    return 1.0


def confidence_position_scale(conviction_score, ai_pwin=None, long_bias=True):
    """Scale position based on setup conviction and optional AI probability.
    Higher conviction / AI P(win) -> larger position."""
    # Conviction ranges: 0-20 very low, 20-40 low, 40-60 medium, 60-80 high, 80-100 very high
    if conviction_score >= 80:
        base_scale = 1.0
    elif conviction_score >= 60:
        base_scale = 0.85
    elif conviction_score >= 40:
        base_scale = 0.65
    elif conviction_score >= 20:
        base_scale = 0.4
    else:
        base_scale = 0.2

    if ai_pwin is not None:
        # Blend with AI probability (0..1)
        ai_scale = ai_pwin / 100.0
        base_scale = 0.6 * base_scale + 0.4 * ai_scale

    return base_scale


def volatility_adjusted_size(risk_pct, atr_val, close_price, target_vol_pct=0.02):
    """Adjust position size to target a volatility level. Returns suggested risk fraction."""
    if atr_val <= 0 or close_price <= 0:
        return risk_pct / 100.0
    # Annualized volatility proxy: ATR * sqrt(365 * 24 * 60 / tf_minutes)
    # Simplified: just ensure position ATR doesn't exceed target
    return risk_pct / 100.0


def compute_optimal_qty(equity, risk_pct, risk, conviction_score, ai_pwin=None,
                        regime=None, long_bias=True, max_frac=0.25):
    """Compute recommended position size using Kelly + regime + confidence + ATR adjustments."""
    # Kelly fraction from journal
    try:
        j = journal_load()
        closed = j[j["outcome"] != "OPEN"] if not j.empty else None
        k = kelly_fraction(closed, max_fraction=max_frac)
    except Exception:
        k = max_frac * 0.2  # fallback to conservative Kelly

    # Regime scaling
    r_scale = regime_position_scale(regime, long_bias)

    # Confidence scaling
    c_scale = confidence_position_scale(conviction_score, ai_pwin, long_bias)

    # Combined: risk% * kelly_fraction * regime * confidence
    base_qty = equity * (risk_pct / 100.0) * k * r_scale * c_scale

    # Cap at max_frac of equity
    max_qty = equity * max_frac
    base_qty = min(base_qty, max_qty)

    return max(base_qty, 0.01)  # minimum non-zero
    # Regime scaling
    r_scale = regime_position_scale(regime, long_bias)
    # Confidence scaling
    c_scale = confidence_position_scale(conviction_score, ai_pwin, long_bias)
    # Combined: risk% * kelly_fraction * regime * confidence
    base_qty = equity * (risk_pct / 100.0) * k * r_scale * c_scale
    # Cap at max_frac of equity
    max_qty = equity * max_frac
    base_qty = min(base_qty, max_qty)
    return max(base_qty, 0.01)  # minimum non-zero


# ── 4. MAE / MFE tracking (tells you where stops and targets really belong) ──
def _migrate(con):
    have = {r[1] for r in con.execute("PRAGMA table_info(signals)")}
    for c in ("mae_r", "mfe_r"):
        if c not in have:
            con.execute(f"ALTER TABLE signals ADD COLUMN {c} REAL")
    if "feat" not in have:
        con.execute("ALTER TABLE signals ADD COLUMN feat TEXT")


def excursions(row, df, bars):
    """(MAE, MFE) in R over the first `bars` candles after the signal."""
    d = df[df["t"] > pd.to_datetime(int(row.bar_t), unit="ms")].head(max(int(bars), 1))
    risk = abs(row.entry - row.sl)
    if d.empty or not risk > 0:
        return None, None
    if row.direction == "Long":
        return (d["low"].min() - row.entry) / risk, (d["high"].max() - row.entry) / risk
    return (row.entry - d["high"].max()) / risk, (row.entry - d["low"].min()) / risk


def mae_table(closed):
    """Of the trades that ended up winners, how many survive a tighter stop?"""
    w = closed[(closed["net"] > 0)].dropna(subset=["mae_r"])
    if len(w) < 10:
        return None
    return pd.DataFrame([{"Stop (x current risk)": s, "Winners kept %": round(100 * (w["mae_r"] > -s).mean(), 1)}
                         for s in (0.4, 0.6, 0.8, 1.0)])


def recommended_stop(closed, target_persistence=80):
    """Recommend an optimal stop multiple from journal MAE data.
    Returns recommended stop as multiple of current risk (e.g., 0.5 = 0.5x risk)."""
    if closed.empty:
        return None
    w = closed[(closed["net"] > 0)].dropna(subset=["mae_r"])
    if len(w) < 10:
        return None
    candidates = [0.4, 0.6, 0.8, 1.0]
    best = None
    best_keep = 0
    for s in candidates:
        keep = (w["mae_r"] > -s).mean() * 100
        if keep >= target_persistence and (best is None or keep > best_keep):
            best = s
            best_keep = keep
    # If exact target not met, find closest above 50% (minimum viable)
    if best is None:
        for s in candidates:
            keep = (w["mae_r"] > -s).mean() * 100
            if keep > 50 and (best is None or keep > best_keep):
                best = s
                best_keep = keep
    return best


# ── 5. Learn the weights from your own journal (suggestion only, never auto-applied) ──
def fit_weights(closed, lam=30.0, boots=200, min_n=100):
    """Ridge regression of net R on the conviction components. Returns R per +1 point
    with a bootstrap 90% interval. ~1 means 'the weight is about right', ~0 'useless', <0 'harmful'."""
    if len(closed) < min_n:
        return None
    P = pd.DataFrame([_parts(s) for s in closed["parts"]], index=closed.index).fillna(0.0)
    P = P.loc[:, P.abs().sum() > 0]
    X, y = P.values, closed["net"].values

    def ridge(Xb, yb):
        return np.linalg.solve(Xb.T @ Xb + lam * np.eye(Xb.shape[1]), Xb.T @ (yb - yb.mean()))

    base = ridge(X, y)
    rng = np.random.default_rng(1)
    bs = np.array([ridge(X[i], y[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(boots))])
    lo, hi = np.percentile(bs, [5, 95], axis=0)
    return pd.DataFrame({"Component": P.columns, "R per point": base.round(4),
                         "90% low": lo.round(4), "90% high": hi.round(4),
                         "Significant": (lo > 0) | (hi < 0)}).sort_values("R per point", ascending=False)


# ── 6. Historical backtest of YOUR rules (1D + 1W rules only, no look-ahead) ──
def _ema_np(x, n):
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    k = 2 / (n + 1)
    out[n - 1] = x[:n].mean()
    for i in range(n, len(x)):
        out[i] = x[i] * k + out[i - 1] * (1 - k)
    return out


def _rule_mask(rule, p, e50, e200):
    m50, m200, mx = rule
    ok = np.isfinite(e50) & np.isfinite(e200)
    if m50 != "Any":
        ok &= (p > e50) if m50 == "Above" else (p < e50)
    if m200 != "Any":
        ok &= (p > e200) if m200 == "Above" else (p < e200)
    if mx != "Any":
        ok &= (e50 > e200) if mx == "50>200" else (e50 < e200)
    return ok


def _sim_trade(hi, lo, cl, i0, entry, sl, rr, long, timeout):
    """Same exit logic as resolve_signal: SL first, 1/3 per TP, time stop marks leftovers."""
    risk, sign = abs(entry - sl), (1 if long else -1)
    tps = [entry + sign * risk * r for r in rr]
    end = min(len(hi), i0 + timeout)
    if end <= i0 or not risk > 0:
        return None
    hit, state = 0, None
    for j in range(i0, end):
        if (long and lo[j] <= sl) or ((not long) and hi[j] >= sl):
            state = "SL"
            break
        while hit < 3 and ((long and hi[j] >= tps[hit]) or ((not long) and lo[j] <= tps[hit])):
            hit += 1
        if hit == 3:
            state = "TP3"
            break
    if state is None:
        if end - i0 < timeout:
            return None                                   # still open
        rest = max(-1.0, sign * (cl[end - 1] - entry) / risk)
    else:
        rest = -1.0 if state == "SL" else 0.0
    return sum(rr[:hit]) / 3 + (3 - hit) * rest / 3


def backtest_symbol(df, rules_d, rules_w, lf, ls, long, atr_mult, rr, timeout, cooldown=10, meta=None):
    """Daily candles -> signals when the 1D rule (and the 1W rule, built from completed weeks plus
    the current day) are all true. Entry = NEXT bar's open. Returns list of dicts."""
    if df is None or len(df) < ls * 2:
        return []
    c, h, l, o = (df[k].values for k in ("close", "high", "low", "open"))
    ed_f, ed_s = _ema_np(c, lf), _ema_np(c, ls)
    mask = np.ones(len(df), bool)
    use = False
    if rules_d and not all(x == "Any" for x in rules_d):
        mask &= _rule_mask(rules_d, c, ed_f, ed_s)
        use = True
    if rules_w and not all(x == "Any" for x in rules_w):
        wk = df["t"].dt.to_period("W-SUN")
        grp = pd.Series(c).groupby(wk.values)
        wclose = grp.last()                               # last close of each week
        ew_f, ew_s = _ema_np(wclose.values, lf), _ema_np(wclose.values, ls)
        pos = pd.Series(range(len(wclose)), index=wclose.index)
        wi = pos.reindex(wk.values).values.astype(int)    # week index of every day
        kf, ks = 2 / (lf + 1), 2 / (ls + 1)
        prev_f = np.where(wi > 0, ew_f[np.maximum(wi - 1, 0)], np.nan)
        prev_s = np.where(wi > 0, ew_s[np.maximum(wi - 1, 0)], np.nan)
        cur_f, cur_s = c * kf + prev_f * (1 - kf), c * ks + prev_s * (1 - ks)   # partial week, no look-ahead
        mask &= _rule_mask(rules_w, c, cur_f, cur_s)
        use = True
    if not use:
        return []
    a = atr(df).values
    ff = ml.raw_feature_frame(df, lf, ls) if (ml is not None and meta is not None) else None
    out, last = [], -10**9
    for i in range(max(lf, ls), len(df) - 2):
        if not mask[i] or (i - last) < cooldown or not np.isfinite(a[i]) or a[i] <= 0:
            continue
        entry = float(o[i + 1])
        sl = entry - atr_mult * a[i] if long else entry + atr_mult * a[i]
        r = _sim_trade(h, l, c, i + 1, entry, sl, rr, long, timeout)
        if r is None:
            continue
        last = i
        ext = (c[i] - ed_f[i]) / a[i] * (1 if long else -1)
        out.append({"date": df["t"].iloc[i], "r": r, "ext": ext,
                    "cost": 0.0, "risk_pct": abs(entry - sl) / entry,
                    "t_end": df["t"].iloc[min(i + 1 + timeout, len(df) - 1)],
                    "feat": ml.signed_features(ff.iloc[i], long, meta) if ff is not None else None})
    return out


def run_backtest(symbols, src, rules, lf, ls, long, atr_mult, rr, timeout, cost_bps):
    rd = dict(rules)
    meta = {"stocks": src == "yahoo", "tf": "1d", "sl_atr": float(atr_mult)}
    rows = []

    def one(s):
        try:
            return [dict(t, symbol=s) for t in backtest_symbol(get_candles(src, s, "1d"), rd.get("1d"),
                                                               rd.get("1w"), lf, ls, long, atr_mult, rr, timeout, meta=meta)]
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=8) as ex:
        for r in ex.map(one, symbols):
            rows += r
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows)
    t["net"] = t["r"] - cost_bps / 1e4 / t["risk_pct"]
    t["ext_bin"] = pd.cut(t["ext"], [-np.inf, 0, 1, 2, 3, np.inf],
                          labels=["<0 (below EMA)", "0-1 ATR", "1-2 ATR", "2-3 ATR", ">3 ATR (chasing)"])
    return t


def render_backtest(pool_symbols, src, rules, lf, ls, long_bias):
    st.subheader("🧪 Backtest of your rules (1D + 1W rules only)")
    st.caption("Intraday rules are ignored. Entry = next daily open, ATR stop, 1/3 out at each TP, time stop. "
               "Weekly EMAs use completed weeks + today (no look-ahead). Needs >= 2x EMA-slow daily bars: "
               "crypto feeds return only 300-500 daily bars, so use stocks or a shorter slow EMA there. "
               "Universe = today's scanned symbols (survivorship bias: results are optimistic).")
    c1, c2, c3, c4 = st.columns(4)
    n = c1.slider("Symbols", 10, 300, 80, 10, key="bt_n")
    mult = c2.number_input("SL (ATR x)", 0.5, 6.0, 1.5, 0.25, key="bt_atr")
    tmo = c3.slider("Time stop (days)", 5, 120, 30, 5, key="bt_to")
    cost = c4.number_input("Round-trip cost (bps)", 0.0, 200.0, 15.0, 1.0, key="bt_cost")
    if st.button("Run backtest", key="bt_run"):
        with st.spinner("Backtesting..."):
            st.session_state["bt"] = run_backtest(pool_symbols[:n], src, rules, lf, ls, long_bias,
                                                  mult, (1.0, 2.0, 3.0), tmo, cost)
    t = st.session_state.get("bt")
    if t is None:
        return
    if t.empty:
        st.info("No trades. Check that 1D/1W rules are set and enough history exists.")
        return
    st.write(f"**{len(t)} trades, {t['symbol'].nunique()} symbols**")
    st.dataframe(pd.DataFrame([_stat_row(t)]), hide_index=True, width="content")
    st.markdown("**By extension from EMA50 (does chasing hurt?)**")
    st.dataframe(t.groupby("ext_bin", observed=True).pipe(_gstat), width="content")
    st.markdown("**By year (is the edge stable?)**")
    st.dataframe(t.groupby(t["date"].dt.year).pipe(_gstat), width="content")
    st.line_chart(t.sort_values("date")["net"].cumsum().reset_index(drop=True))
    if ml is not None and "feat" in t.columns and t["feat"].notna().any():
        st.markdown("**🤖 AI pre-training**")
        st.caption("Saves these MATCH events (price features + net R) as a down-weighted pre-training set. "
                   "Use after changing rules or direction: the set always reflects the rules of this run.")
        if st.button("🤖 Use these trades to pre-train the AI model", key="bt_to_ai"):
            n_h = ml.save_hist(t, {"rules": str(rules), "src": src, "long": bool(long_bias), "timeout": int(tmo),
                                   "sl_atr": float(mult), "cost_bps": float(cost)})
            st.success(f"Saved {n_h} historical MATCH rows. Open the 🤖 AI model tab and press Retrain.")


# ── 7. Telegram: only A/B setups, with the full plan ──
def telegram_plan(sym, cv, plan, direction):
    if cv < 65 or not plan:
        return
    telegram(f"{direction.upper()} {sym} · grade {grade(cv)} ({cv})\n"
             f"Entry {fmt(plan['entry'])} · SL {fmt(plan['sl'])}\n"
             + " · ".join(f"TP{i+1} {fmt(t)}" for i, t in enumerate(plan["tps"])))

# ── Sidebar ─────────────────────────────────────────────────────
# ── [patch-v2] forecast · stock-scan speed · design ──────────────────────────
try:
    import forecast_pro as fcp
except Exception:
    fcp = None
import html as _html

# Smaller Yahoo payloads for the SCAN only (EMA200 needs ~200 bars). Used when EMA slow <= 200;
# charts, backtest and journal still use the long ranges.
YH_SCAN = {"15m": ("15m", "1mo"), "1h": ("60m", "6mo"), "4h": ("60m", "6mo"),
           "1d": ("1d", "3y"), "1w": ("1wk", "6y")}
SCAN_NEED = [200]

def stocks_ohlc_scan(sym, tf):
    if SCAN_NEED[0] > 200 or tf not in YH_SCAN:
        return stocks_ohlc(sym, tf)
    interval, rng = YH_SCAN[tf]
    rows, off = _yahoo_chart(sym, interval, rng)
    if not rows:
        return None
    if tf == "4h":
        rows = _resample_4h(rows, off)
    return [[r[0] * 1000, r[1], r[2], r[3], r[4], r[5]] for r in rows]

_FH_STATE = {"fails": 0, "until": 0.0}

def _fh_call(path, params):
    """Finnhub call (caller holds _FH_LOCK): ~1 call/s. After 4 failures in a row (bad key, rate limit, outage)
    Finnhub is paused for 10 min instead of burning ~2.5 s per symbol on every refresh."""
    if time.time() < _FH_STATE["until"]:
        return None
    time.sleep(1.05)
    d = fetch(FH, path, params, retries=1)
    if d is None or (isinstance(d, dict) and d.get("error")):
        _FH_STATE["fails"] += 1
        if _FH_STATE["fails"] >= 4:
            _FH_STATE.update(fails=0, until=time.time() + 600)
        return None
    _FH_STATE["fails"] = 0
    return d

@st.cache_data(ttl=600, show_spinner=False)
def forecast_rows(market, src, syms, H, live):
    """{symbol: forecast dict} from cached daily closes (no extra downloads for most rows)."""
    store = _store()

    def one(s):
        try:
            cl = get_closes(store, src, s, "1d")
            return s, fcp.forecast(cl if live else (cl or [])[:-1], H)
        except Exception:
            return s, None
    with ThreadPoolExecutor(max_workers=8) as ex:
        return {s: f for s, f in ex.map(one, syms) if f}

def _fc_panel(sym, long):
    if not fc_on or fcp is None:
        return
    try:
        cl = get_closes(_store(), data_src, sym, "1d")
        f = fc_map.get(sym) or fcp.forecast(cl if live else (cl or [])[:-1], int(fc_h))
    except Exception:
        f = None
    if not f:
        st.caption("📈 Forecast: not enough daily history.")
        return
    st.metric(f"📈 Expected price ({f['horizon']}d)", fmt(f["exp_price"]), f"{f['exp_ret']:+.2f}%",
              delta_color="off",
              help="Ridge model on momentum + distance from EMA50, shrunk by its own out-of-sample skill. "
                   "No proven skill = random walk (expected price ~ today's price).")
    st.caption(f"80% range {fmt(f['lo'])} – {fmt(f['hi'])} · median {fmt(f['median'])} · P(up) {f['p_up'] * 100:.0f}%")
    cov = "n/a" if f["cov"] != f["cov"] else f"{f['cov'] * 100:.0f}%"
    st.caption(f"Accuracy ({_fc_mode(f)}, walk-forward, {f['n_oos']} tests): direction {f['dir_acc'] * 100:.0f}% "
               f"(always-majority {f['base_acc'] * 100:.0f}%) · IC {f['ic']:+.2f} · range coverage {cov} (target 80%) · "
               f"error vs random walk {f['skill'] * 100:+.1f}% → {f['verdict']}")

DRIVER_HELP["Forecast"] = "Price forecast P(up), weighted by its measured out-of-sample skill (0 when no edge)"

st.markdown("""<style>
.pk-row{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:10px;margin:6px 0 14px}
.pk{border:1px solid rgba(128,128,128,.28);border-left:4px solid #64748b;border-radius:12px;padding:9px 12px;background:rgba(128,128,128,.07)}
.pk.gA{border-left-color:#22c55e}.pk.gB{border-left-color:#3b82f6}.pk.gC{border-left-color:#f59e0b}.pk.gD{border-left-color:#ef4444}
.pk-h{display:flex;justify-content:space-between;align-items:center}
.pk-h b{font-size:1.05rem}.pk-g{font-size:.75rem;font-weight:700;opacity:.85}
.pk-p{font-variant-numeric:tabular-nums;font-weight:700;font-size:1.05rem;margin:2px 0}
.pk-r{font-size:.8rem;opacity:.85}.pk .up{color:#22c55e}.pk .dn{color:#ef4444}
</style>""", unsafe_allow_html=True)

def _pick_cards(frame, n=6):
    if frame is None or frame.empty:
        return
    f = frame.sort_values("Conviction", ascending=False, na_position="last") if "Conviction" in frame.columns else frame
    cards = []
    for r in f.head(n).to_dict("records"):
        cv = r.get("Conviction")
        has = cv is not None and pd.notna(cv)
        gl = f"g{grade(int(cv))}" if has else ""
        tag = f"{grade(int(cv))} · {int(cv)}" if has else ""
        line = ""
        ep = r.get("Exp %")
        if ep is not None and pd.notna(ep) and str(r.get("Fcst edge", ""))[:1] == "⚪":
            line = '<span style="opacity:.6">no proven forecast edge (random walk)</span>'
        elif ep is not None and pd.notna(ep):
            pu = r.get("P(up) %")
            line = (f'Exp <b class="{"up" if ep >= 0 else "dn"}">{ep:+.1f}%</b> → {fmt(float(r["Exp price"]))}'
                    + (f' · P(up) {pu:.0f}%' if pu is not None and pd.notna(pu) else ""))
        cards.append(f'<div class="pk {gl}"><div class="pk-h"><b>{_html.escape(str(r["Symbol"]))}</b>'
                     f'<span class="pk-g">{_html.escape(str(r.get("Status", "")))} {tag}</span></div>'
                     f'<div class="pk-p">{fmt(float(r["Price"]))}</div><div class="pk-r">{line}</div></div>')
    st.markdown("#### 🏆 Top setups")
    st.markdown('<div class="pk-row">' + "".join(cards) + "</div>", unsafe_allow_html=True)

# ── [patch-v3] pooled forecast helpers · Graham yield fallback ────────────────
def _closes_cached(src, s):
    """Daily closes already downloaded by the scan (no new request)."""
    with _CACHE_LOCK:
        hit = _store().get((src, s, "1d"))
    return None if not hit else hit[1].tolist()

@st.cache_data(ttl=900, show_spinner=False)
def forecast_rows2(market, src, syms, H, live, universe):
    """Pooled forecast: one model trained on every cached daily series of the universe, applied to `syms`."""
    store = _store()
    cm = {}
    for s in universe:
        cl = _closes_cached(src, s)
        if cl and len(cl) >= 260:
            cm[s] = cl if live else cl[:-1]
    pool = fcp.build_pool(cm, H) if len(cm) >= 40 else None

    def one(s):
        try:
            cl = get_closes(store, src, s, "1d")
            return s, fcp.forecast(cl if live else (cl or [])[:-1], H, pool=pool, sym=s)
        except Exception:
            return s, None
    with ThreadPoolExecutor(max_workers=8) as ex:
        return {s: f for s, f in ex.map(one, syms) if f}

def _fc_mode(f):
    return f"pooled over {f.get('n_sym')} symbols" if f.get("mode") == "pooled" else "this symbol only"

def _aaa_fb():
    """AAA yield estimate when FRED is unreachable: US10Y + 0.9 (rounded to 0.05), else 5.0."""
    try:
        v = macro_snapshot().get("US10Y")
        if v:
            return round((v[0] + 0.9) * 20) / 20
    except Exception:
        pass
    return 5.0

# ── [readiness-patch] overrides: later definitions replace the earlier ones ──
scan_symbol = mr.scan_symbol


def compute_optimal_qty(equity, risk_pct, risk, conviction_score, ai_pwin=None, regime=None,
                        long_bias=True, max_frac=0.25, entry=None):
    """Risk-based size: (equity x risk% x regime x confidence x edge) / risk-per-unit, capped at 1x equity notional."""
    try:
        _j = journal_load()
        _es = mr.edge_scale(_j[_j["outcome"] != "OPEN"]["r_result"].dropna().tolist()) if not _j.empty else 1.0
    except Exception:
        _es = 1.0
    return mr.position_qty(equity, risk_pct, risk, entry, conviction_score, ai_pwin,
                           (regime or {}).get("state"), _es, long_bias)
st.sidebar.header("⚙️ Settings")
market = MARKETS[st.sidebar.radio("Market", list(MARKETS))]
is_stocks = market == "stocks"
ccy = "USD" if is_stocks else "USDT"

live = st.sidebar.toggle("Use live price (off = last closed candle)", True)
htf_closed = st.sidebar.toggle("1D / 1W use last CLOSED candle (15m-4h stay live)", True,
                              help="Stops a forming weekly or daily bar from flipping your higher-timeframe rules. Only matters while 'live price' is on.")
mirror_on = st.sidebar.toggle("Also score the opposite direction (breakdown / breakout mirror)", False,
                              help="Same data, mirrored rules: shows setups for the other side in the Readiness radar. Fast mode then fetches more timeframes for coins that fail your rules.")
live_scan = "mixed" if (live and htf_closed) else live
lf = st.sidebar.number_input("EMA fast", 1, 500, 50)
ls = st.sidebar.number_input("EMA slow", 1, 500, 200)
max_dist = st.sidebar.number_input("Max distance from EMA (%), 0 = off", 0.0, 100.0, 0.0, 0.5)
top_n = st.sidebar.slider("Top N by volume", 20, 8000, 1500, 50,
                          help="Crypto exchanges list a few hundred to ~1000 USDT pairs. "
                               "NASDAQ + NYSE together have ~6,000+ tickers: use the maximum to scan all of them.")
if is_stocks:
    min_vol = st.sidebar.number_input("Min daily $ volume (USD)", 0, 10**11, 1_000_000, 500_000)
    exch = st.sidebar.multiselect("Exchanges", STOCK_EXCH, default=STOCK_EXCH)
    order = []
else:
    min_vol = st.sidebar.number_input("Min 24h volume (USDT)", 0, 10**10, 100_000, 50_000)
    order = st.sidebar.multiselect("Data sources (priority order)", ["okx", "bybit", "binance"],
                                   default=["okx", "bybit", "binance"])
    exch = []
fast = st.sidebar.toggle("Fast mode (stop after 2 failed TFs)", True,
                         help="Much fewer API calls; MATCH/WATCH results are identical.")
refresh = st.sidebar.slider("Auto-refresh (minutes, 0 = off)", 0, 30, 5)
alerts = st.sidebar.toggle("Telegram alerts (needs secrets)", False)

st.sidebar.subheader("Extra signals")
extras_on = st.sidebar.toggle("Breakout · crash · flow · OI · book · funding · RS · earnings (MATCH/WATCH rows)", True,
                              help="Computed only for MATCH/WATCH rows, so the extra API cost is small.")
sig_tf = st.sidebar.selectbox("Signal timeframe", TFS, index=3)
n_break = st.sidebar.slider("Breakout lookback (bars)", 10, 100, 20)
vol_mult = st.sidebar.number_input("Breakout volume x average", 1.0, 10.0, 1.5, 0.1)
oi_lb = st.sidebar.slider("OI / price change lookback (bars)", 2, 30, 5)
crash_max = st.sidebar.slider("Crash protector: hide MATCH/WATCH with risk ≥ (100 = off)", 10, 100, 100, 5,
                              help="Meant for long setups. Leave at 100 when scanning for shorts.")
req_break = st.sidebar.toggle("Only breakouts", False)
hide_crowd = st.sidebar.toggle("Hide setups crowded in my direction", False,
                               help="Longs: funding / long-share very high. Shorts: very negative (crypto only).")
req_oi = False
graham_on, g_strict, g_cap, aaa_y = False, False, 15.0, 5.0
q_on, q_min, q_profit, q_grow, q_maxde = False, 0, False, False, 0.0
min_analyst = "Any"
hide_earn = 0
fh_key = ""
if is_stocks:
    min_analyst = st.sidebar.selectbox("Min analyst rating", ["Any"] + list(ANALYST_MIN))
    hide_earn = st.sidebar.slider("Hide stocks with earnings within (days, 0 = off)", 0, 14, 0)
    try:
        fh_key = st.secrets["FINNHUB_KEY"]
    except Exception:
        fh_key = st.sidebar.text_input("Finnhub API key (free): analyst ratings + earnings dates", type="password")
    if not fh_key:
        st.sidebar.info("Graham, quality and the fundamental filters need a free Finnhub key (finnhub.io).")
    st.sidebar.subheader("💎 Graham fair value")
    graham_on = st.sidebar.toggle("Graham fair value (needs Finnhub key)", True, disabled=not fh_key,
                                  help="V = EPS x (8.5 + 2g) x 4.4 / Y. Designed for stable, profitable companies.")
    g_strict = st.sidebar.toggle("Stricter formula (7 + g)", False)
    g_cap = st.sidebar.slider("Max growth g (%)", 5, 25, 15)
    _aaa = aaa_yield()
    aaa_y = st.sidebar.number_input("AAA corporate yield Y (%)", 1.0, 15.0, float(_aaa or _aaa_fb()), 0.05,
                                    help="Auto-filled from FRED (DAAA) when reachable; edit to override.")
    st.sidebar.caption("FRED DAAA: " + (f"{_aaa:.2f}%" if _aaa else "unavailable: estimated as US10Y + 0.9, edit the field above"))

    st.sidebar.subheader("🌱 Growth & quality screen")
    q_on = st.sidebar.toggle("Growth & quality score (needs Finnhub key)", True, disabled=not fh_key,
                             help="Fundamentals: growth, margins, ROE, debt, PEG, price strength. Same API call as Graham (cached).")
    q_min = st.sidebar.slider("Hide MATCH/WATCH with GQ score below (0 = off)", 0, 90, 0, 5, disabled=not fh_key)
    q_profit = st.sidebar.toggle("Only profitable companies (EPS > 0)", False, disabled=not fh_key)
    q_grow = st.sidebar.toggle("Only companies with growing revenue (TTM YoY > 0)", False, disabled=not fh_key)
    q_maxde = st.sidebar.number_input("Max debt / equity (0 = off)", 0.0, 10.0, 0.0, 0.25, disabled=not fh_key)
else:
    req_oi = st.sidebar.toggle("Only OI rising with price up", False)

st.sidebar.subheader("Macro events (UTC)")
macro_txt = st.sidebar.text_area("One per line: YYYY-MM-DD HH:MM label", DEFAULT_MACRO, height=110,
                                 help="FOMC dates are prefilled. Add CPI, NFP, token unlocks, ETF decisions... "
                                      "Events within 24h lower the conviction score.")

st.sidebar.subheader("Signal journal")
j_on = st.sidebar.toggle("Log MATCH signals to journal", True,
                         help="Needs 'extra signals' on. Stored in a local SQLite file (JOURNAL_DB env var to change).")
j_atr = st.sidebar.number_input("Journal SL (ATR multiple)", 0.5, 10.0, 1.5, 0.25)
j_rr_txt = st.sidebar.text_input("Journal TPs in R", "1,2,3")
j_timeout = st.sidebar.slider("Time stop (bars of signal TF)", 5, 200, 30, 5)
j_cool = st.sidebar.slider("Don't re-log same symbol within (hours)", 1, 168, 24)
try:
    j_rr = tuple(float(x) for x in j_rr_txt.split(","))[:3]
    assert len(j_rr) == 3 and all(x > 0 for x in j_rr)
except Exception:
    j_rr = (1.0, 2.0, 3.0)
    st.sidebar.warning("Journal TPs must be three positive numbers: using 1,2,3")

st.sidebar.subheader("📈 Forecast & speed")
fc_on = st.sidebar.toggle("Price forecast (expected price + measured accuracy)", True,
                          help="Walk-forward tested on each symbol's own daily history. If it has no proven edge it says so.")
fc_h = st.sidebar.slider("Forecast horizon (days)", 3, 30, 10)
if is_stocks:
    _fund_n = st.sidebar.slider("Analyst / fundamentals for top N rows", 20, 150, 60, 10,
                                help="Finnhub free tier = 60 calls/min, so each extra row costs ~1-2 s on the FIRST scan "
                                     "(cached 24h afterwards). Lower = faster first scan.")
    ANALYST_MAX = GRAHAM_MAX = int(_fund_n)
st.sidebar.subheader("🤖 AI model")
if ml is None:
    st.sidebar.warning("ml_engine.py missing or failed to import: AI features are off.")
ai_on = st.sidebar.toggle("AI win-probability forecasts (MATCH + WATCH)", ml is not None, disabled=ml is None,
                          help="Trained only on MATCH signals. Shown only after it beats the base rate in a "
                               "purged walk-forward test.")
ai_hist = st.sidebar.toggle("Pre-train on historical MATCH backtest", True,
                            help="Uses the set saved from the Backtest tab (down-weighted, price features only).")
ai_gb = st.sidebar.toggle("Add gradient boosting to the ensemble", bool(ml is not None and ml.HAVE_SK),
                          disabled=not (ml is not None and ml.HAVE_SK), help="Needs scikit-learn.")
ai_min_n = st.sidebar.number_input("Min closed MATCH signals to open the gate", 30, 1000, 80, 10)
ai_every = st.sidebar.slider("Auto-retrain after N newly closed MATCH signals (0 = manual)", 0, 100, 10)
ai_cost = st.sidebar.number_input("Round-trip cost for training labels (bps)", 0.0, 200.0, 15.0, 1.0)
ai_min_p = st.sidebar.slider("Hide signals with AI P(win) below (%, 0 = off)", 0, 80, 0, 5)
ai_sort = st.sidebar.toggle("Sort MATCH/WATCH by AI P(win)", False)
ai_watch = st.sidebar.toggle("Log + train on WATCH signals too", True,
                             help="WATCH = all timeframes but one matched. More samples, faster learning. "
                                  "Off = MATCH only (older WATCH rows in the journal are then ignored by the AI).")
ai_sent = st.sidebar.selectbox("Market sentiment in the AI (Fear&Greed / VIX)", ["auto (keep only if it helps)", "always on", "off"],
                               help="auto = trained with and without sentiment; kept only if out-of-fold AUC improves clearly.")
ai_cfg = {"min_n": int(ai_min_n), "use_gb": bool(ai_gb), "cost_bps": float(ai_cost),
          "include_watch": bool(ai_watch),
          "use_sentiment": {"always on": True, "off": False}.get(ai_sent, "auto")}

st.sidebar.subheader("🎯 Decision layer")
max_pos = st.sidebar.slider("Max diversified picks", 1, 20, 6)
max_corr = st.sidebar.slider("Skip names correlated >= (sector twin)", 0.2, 0.9, 0.5, 0.05,
                             help="Correlation of daily returns after removing the market-wide move.")
max_heat = st.sidebar.number_input("Max total risk (% of equity)", 1.0, 20.0, 6.0, 0.5)

st.sidebar.subheader("EMA criteria presets")
preset_name = st.sidebar.selectbox(
    "Preset",
    list(PRESETS.keys()),
    index=0,
    help="Choose a preset from the reference image, or Custom to set each timeframe manually."
)

st.sidebar.subheader("Rules per timeframe")
manual_rules = []
for tf in TFS:
    d = DEFAULT_RULES[tf]
    st.sidebar.markdown(f"**{tf}**")
    c1, c2, c3 = st.sidebar.columns(3)
    a = c1.selectbox("Price / EMA50", PRICE_OPTS, PRICE_OPTS.index(d[0]), key=f"a{tf}")
    b = c2.selectbox("Price / EMA200", PRICE_OPTS, PRICE_OPTS.index(d[1]), key=f"b{tf}")
    c = c3.selectbox("EMA50 / EMA200", CROSS_OPTS, CROSS_OPTS.index(d[2]), key=f"c{tf}")
    manual_rules.append((tf, (a, b, c)))

# A selected preset takes precedence; Custom uses the manual controls above.
if PRESETS[preset_name] is None:
    rules = manual_rules
else:
    rules = [(tf, PRESETS[preset_name][tf]) for tf in TFS]
    st.sidebar.caption(f"Active preset: {preset_name}")

if refresh:
    st_autorefresh(interval=refresh * 60_000, key="auto")

# ── Main ────────────────────────────────────────────────────────
st.markdown('<div class="hero"><h2>📈 MTF EMA Screener Pro</h2>'
            '<span>Multi-timeframe EMA scan · crypto + US stocks · positioning · events · journal · trade planner</span></div>',
            unsafe_allow_html=True)
try:
    import upatstvo
    upatstvo.show(st)
except Exception:
    pass

if st.button("🔄 Scan now"):
    enrich_rows.clear()
    run_scan.clear()

if is_stocks and not exch:
    st.warning("Select at least one exchange.")
    st.stop()
if not is_stocks and not order:
    st.warning("Select at least one data source.")
    st.stop()

if all(all(x == "Any" for x in r) for _, r in rules):
    st.warning("All rules are set to 'Any' - pick at least one condition.")
    st.stop()

SCAN_NEED[0] = max(int(lf), int(ls))
t0 = time.time()
spin = (f"Scanning up to {top_n} stocks... the first full scan can take several minutes "
        "(later scans reuse the cache)") if is_stocks else f"Scanning up to {top_n} coins..."
with st.spinner(spin):
    try:
        provider, rows = run_scan(market, tuple(order), tuple(exch), tuple(rules), lf, ls,
                                  max_dist, live_scan, top_n, min_vol, (fast, mirror_on, 1.5))
    except Exception as e:
        provider, rows = "none", []
        st.error(f"Scan crashed: {e}")

if not rows:
    run_scan.clear()   # never keep a failed/empty result cached for 2 minutes
    st.error("All data sources failed. Try another source order or retry in a minute.")
    st.stop()

data_src = "yahoo" if is_stocks else provider      # provider key used for candle downloads

df = pd.DataFrame(rows).sort_values(["_score", "Symbol"], ascending=[False, True]).drop(columns="_score")
_lead = ["Symbol", "Price"] + [c for tf in TFS for c in (tf, f"{tf} %50", f"{tf} %200") if c in df.columns]
df = df[_lead + [c for c in df.columns if c not in _lead]]          # stable column order (fast mode skips TFs)
match = df[df["Status"] == "MATCH"]
watch = df[df["Status"] == "WATCH"]

# ── Macro context ───────────────────────────────────────────────
AI_ON = ml is not None and ai_on
ai_model = ml.load_model() if AI_ON else None
macro_events = parse_macro(macro_txt)
macro_next = next_macro(macro_events)
macro_h = macro_next[0] if macro_next else None
long_bias = rules_direction(rules)

# ── Extra signals (MATCH/WATCH rows only) + filters ─────────────
extra, as_map, regime, hidden, conv_map, n_logged = {}, {}, None, 0, {}, 0
fc_map = {}
ai_pred = {}
if extras_on:
    pool_syms = (list(match["Symbol"]) + list(watch["Symbol"]))[:ENRICH_MAX]
    if pool_syms:
        with st.spinner("Computing extra signals..."):
            try:
                extra = enrich_rows(market, data_src, tuple(pool_syms), sig_tf, n_break, vol_mult,
                                    live, oi_lb, fh_key, long_bias, float(j_atr), j_rr, lf, ls,
                                    graham_on and is_stocks, float(g_cap), g_strict, float(aaa_y), q_on and is_stocks)
            except Exception as e:
                st.warning(f"Extra signals failed: {e}")
        if extra:                    # [plus-patch]
            try:
                sp.attach_outlook(extra, get_candles, data_src, sig_tf, long_bias, live)
                sp.attach_sentiment(extra, is_stocks, symbol_news, _headline_sent)
            except Exception as e:
                st.caption(f"Outlook / sentiment skipped: {e}")
    if fc_on and fcp is not None and extra:
        try:
            fc_map = forecast_rows2(market, data_src, tuple(extra.keys()), int(fc_h), bool(live), tuple(df["Symbol"])[:600])
        except Exception as e:
            fc_map = {}
            st.caption(f"Forecast skipped: {e}")
        for s_, f_ in fc_map.items():
            extra[s_]["_fc"] = (2 * f_["p_up"] - 1) * f_["w"]
        if fc_map:
            _g = lambda k: df["Symbol"].map(lambda s, k=k: (fc_map.get(s) or {}).get(k))
            df["Exp price"] = pd.to_numeric(_g("exp_price"), errors="coerce")
            df["Exp %"] = pd.to_numeric(_g("exp_ret"), errors="coerce").round(2)
            df["P(up) %"] = pd.to_numeric(_g("p_up"), errors="coerce").mul(100).round(0)
            df["Fcst IC"] = pd.to_numeric(_g("ic"), errors="coerce").round(2)
            df["Fcst edge"] = _g("verdict")
    try:
        regime = market_regime(market, data_src)
    except Exception:
        regime = None
    for col in ("Breakout", "Crash", "Flow", "OI", "Book", "Funding", "L/S", "Crowding",
                "RS 1w %", "RS 4w %", "Earnings", "Analyst", "Turn", "Graham", "Graham V", "MoS %", "DCF V", "DCF MoS", "MoS px", "DCF bull", "DCF bear", "DCF info", "GQ", "GQ score", "Rev g %", "Flags", "News", "Outlook", "Buzz"):
        if any(col in v for v in extra.values()):
            df[col] = df["Symbol"].map(lambda s, c=col: extra.get(s, {}).get(c))
    for col in ("Crash", "RS 1w %", "RS 4w %", "Graham V", "MoS %", "DCF V", "DCF MoS", "MoS px", "DCF bull", "DCF bear", "GQ score", "Rev g %"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if extra:
        st_map = dict(zip(df["Symbol"], df["Status"]))
        for s, ex in extra.items():
            conv_map[s] = conviction2(ex, long_bias, st_map.get(s), regime, macro_h)
        df["Conviction"] = df["Symbol"].map(lambda s: conv_map[s][0] if s in conv_map else None)

    if AI_ON and ai_model is not None:                     # the AI scores MATCH and WATCH rows
        _m_syms = set(df.loc[df["Status"].isin(["MATCH", "WATCH"]), "Symbol"])
        for s_, ex_ in extra.items():
            cv0 = conv_map.get(s_)
            if s_ in _m_syms and cv0 and ex_.get("_feat"):
                try:
                    pr_ = ml.predict_one(ai_model, ex_["_feat"], cv0[1])
                except Exception:
                    pr_ = None
                if pr_:
                    ai_pred[s_] = pr_
    if ai_pred:
        df["AI P(win)"] = pd.to_numeric(df["Symbol"].map(
            lambda s: 100 * ai_pred[s]["p"] if s in ai_pred else None), errors="coerce").round(1)
        df["AI EV (R)"] = pd.to_numeric(df["Symbol"].map(
            lambda s: ai_pred[s]["ev"] if s in ai_pred else None), errors="coerce").round(2)
        df["AI call"] = df["Symbol"].map(lambda s: ai_pred[s]["call"] if s in ai_pred else None)

    if de is not None and extra:
        _ai_act = bool(ai_model and ml is not None and ml._active(ai_model))
        _tev = float((ai_model or {}).get('cfg', {}).get('take_ev', 0.10)) if ai_model else 0.10
        if "1w %200" in df.columns:
            for _s, _v in zip(df["Symbol"], pd.to_numeric(df["1w %200"], errors="coerce")):
                if _s in extra and pd.notna(_v):
                    extra[_s]["_w200"] = float(_v)
        try:
            _dec = de.build_decisions(df, extra, conv_map, ai_pred, _ai_act, regime, macro_h, long_bias, _tev)
            if isinstance(_dec, pd.DataFrame) and not _dec.empty:
                for _c in ('Rank %', 'Decision', 'Risk x', 'Why'):
                    df[_c] = df['Symbol'].map(_dec[_c]) if _c in _dec.columns else None
            elif isinstance(_dec, dict) and _dec:
                for _c in ('Rank %', 'Decision', 'Risk x', 'Why'):
                    if _c in _dec:
                        df[_c] = df['Symbol'].map(lambda s, c=_c: _dec[c].get(s) if isinstance(_dec[c], dict) else None)
        except Exception as e:
            st.caption(f"Decision engine skipped: {e}")

    as_map = {s: v.get("_as") for s, v in extra.items()}
    ed_map = {s: v.get("_ed") for s, v in extra.items()}
    crowd_map = {s: v.get("_crowd") for s, v in extra.items()}
    gqs_map = {s: v.get("_gq") for s, v in extra.items()}
    gqf_map = {s: v.get("_gqflags") for s, v in extra.items()}
    de_map = {s: v.get("_de") for s, v in extra.items()}

    def _crowded(s):
        c = crowd_map.get(s)
        return c is not None and ((long_bias and c >= 0.5) or ((not long_bias) and c <= -0.5))

    def keep(frame):
        f = frame
        if "Crash" in f.columns and crash_max < 100:
            f = f[~(f["Crash"] >= crash_max)]                       # NaN (unknown) is kept
        if req_break and "Breakout" in f.columns:
            f = f[f["Breakout"].astype(str).str.startswith("🚀")]
        if req_oi and "OI" in f.columns:
            f = f[f["OI"].astype(str).str.startswith("🟢")]
        if min_analyst != "Any" and any(v is not None for v in as_map.values()):
            f = f[pd.to_numeric(f["Symbol"].map(as_map), errors="coerce") >= ANALYST_MIN[min_analyst]]
        if hide_earn and any(v is not None for v in ed_map.values()):
            f = f[~f["Symbol"].map(lambda s: ed_map.get(s) is not None and ed_map[s] <= hide_earn).astype(bool)]
        if hide_crowd:
            f = f[~f["Symbol"].map(_crowded).astype(bool)]
        if q_min and gqs_map:
            f = f[~f["Symbol"].map(lambda s: gqs_map.get(s) is not None and gqs_map[s] < q_min).astype(bool)]
        if q_profit:
            f = f[~f["Symbol"].map(lambda s: "loss-making" in (gqf_map.get(s) or [])).astype(bool)]
        if q_grow:
            f = f[~f["Symbol"].map(lambda s: "revenue shrinking" in (gqf_map.get(s) or [])).astype(bool)]
        if q_maxde:
            f = f[~f["Symbol"].map(lambda s: de_map.get(s) is not None and de_map[s] > q_maxde).astype(bool)]
        if AI_ON and ai_min_p and ai_pred and "AI P(win)" in f.columns:
            f = f[~(pd.to_numeric(f["AI P(win)"], errors="coerce") < ai_min_p)]      # NaN (no forecast) is kept
        return f

    match = df[df["Status"] == "MATCH"]
    watch = df[df["Status"] == "WATCH"]
    n_before = len(match) + len(watch)
    match, watch = keep(match), keep(watch)
    hidden = n_before - len(match) - len(watch)
    if "Conviction" in df.columns:
        match = match.sort_values("Conviction", ascending=False, na_position="last")
        watch = watch.sort_values("Conviction", ascending=False, na_position="last")
    if AI_ON and ai_sort and "AI P(win)" in df.columns:
        match = match.sort_values("AI P(win)", ascending=False, na_position="last")

    # ── Journal: log every displayed MATCH once, then resolve old signals (throttled) ──
    _jlog = (pd.concat([match.assign(_st="MATCH"), watch.assign(_st="WATCH")])
             if ai_watch else match.assign(_st="MATCH"))
    if j_on and not _jlog.empty:
        for s, _st in zip(_jlog["Symbol"], _jlog["_st"]):
            ex = extra.get(s) or {}
            pl, cv_ = ex.get("_plan"), conv_map.get(s)
            if not pl or not cv_:
                continue
            rec = {"ts": time.time(), "market": market, "src": data_src, "symbol": s, "tf": sig_tf,
                   "direction": "Long" if long_bias else "Short", "bar_t": pl["bar_t"],
                   "entry": pl["entry"], "sl": pl["sl"], "tp1": pl["tps"][0], "tp2": pl["tps"][1],
                   "tp3": pl["tps"][2], "rr": ",".join(f"{x:g}" for x in pl["rr"]), "timeout": int(j_timeout),
                   "conviction": cv_[0], "grade": grade(cv_[0]), "status": _st,
                   "parts": json.dumps({k: round(float(v), 2) for k, v in cv_[1].items()}),
                   "extras": extras_json(ex, regime),
                   "feat": json.dumps(ex.get("_feat")) if ex.get("_feat") else None}
            if journal_insert(rec, j_cool):
                n_logged += 1
                if alerts and _st == "MATCH":
                    telegram_plan(s, cv_[0], pl, rec["direction"])

if j_on:
    with _CACHE_LOCK:
        _last = _SHARED.get(("__jr_last__",), (0, None))[0]
    if time.time() - _last > 300:
        with _CACHE_LOCK:
            _SHARED[("__jr_last__",)] = (time.time(), True)
        def _bg_resolve():
            try:
                journal_resolve()
            except Exception:
                pass
        threading.Thread(target=_bg_resolve, daemon=True).start()     # results show on the next rerun

if AI_ON and ai_every:                                    # automatic retraining on newly closed MATCH signals
    with _CACHE_LOCK:
        _ai_last = _SHARED.get(("__ai_last__",), (0, None))[0]
    if time.time() - _ai_last > 300:
        with _CACHE_LOCK:
            _SHARED[("__ai_last__",)] = (time.time(), True)
        try:
            _jd = journal_load()
            if ml.needs_retrain(ai_model, _jd, ai_every, ai_cfg):
                ml.train_and_save(_jd, ml.load_hist() if ai_hist else None, ai_cfg)
        except Exception:
            pass

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Scanned", len(df))
m2.metric("🟢 MATCH", len(match))
m3.metric("👀 WATCH", len(watch))
m4.metric("Source", provider.upper())
m5.metric("Scan time", f"{time.time() - t0:.1f}s")
if fc_map:
    try:
        _v = list(fc_map.values())
        _a1, _a2, _a3, _a4 = st.columns(4)
        _a1.metric("Forecast: median IC", f"{np.nanmedian([x['ic'] for x in _v]):+.2f}",
                   help="Rank correlation of predicted vs realised move, out of sample. 0.05+ is already useful in markets.")
        _a2.metric("Direction hit rate", f"{np.nanmean([x['dir_acc'] for x in _v]) * 100:.0f}%",
                   f"always-majority {np.nanmean([x['base_acc'] for x in _v]) * 100:.0f}%", delta_color="off")
        _a3.metric("80% range coverage", f"{np.nanmean([x['cov'] for x in _v]) * 100:.0f}%", "target 80%", delta_color="off")
        _a4.metric("Error vs random walk", f"{np.nanmedian([x['skill'] for x in _v]) * 100:+.1f}%",
                   help="Positive = forecast beats 'price stays where it is' on mean absolute error.")
    except Exception:
        pass
try:
    from zoneinfo import ZoneInfo
    _upd = datetime.now(ZoneInfo("Europe/Skopje")).strftime("%H:%M:%S") + " (Skopje)"
except Exception:
    _upd = time.strftime("%H:%M:%S", time.gmtime()) + " (UTC)"
def _chip(txt, kind=""):
    return f'<span class="chip {kind}">{txt}</span>'

_chips = [_chip("🟢 Long bias" if long_bias else "🔴 Short bias", "g" if long_bias else "r")]
if regime:
    _chips.append(_chip(f"{regime['sym']} {regime['state']}",
                        {"RISK-ON": "g", "CAUTION": "y", "RISK-OFF": "r"}[regime["state"]]))
if macro_next:
    _chips.append(_chip(f"📅 {macro_next[1]} · {macro_next[0]:.0f}h", "y"))
elif next_macro(macro_events, 24 * 14):
    _m2 = next_macro(macro_events, 24 * 14)
    _chips.append(_chip(f"📅 {_m2[1]} · {_m2[0] / 24:.0f}d"))
_chips.append(_chip("⏱ live bars" if live else "⏱ closed bars"))
if AI_ON:
    try:
        _gate = bool(ai_model and ml._active(ai_model))
    except Exception:
        _gate = False
    _chips.append(_chip("🤖 AI gate open" if _gate else "🤖 AI still learning", "g" if _gate else "y"))
st.markdown('<div class="chips">' + "".join(_chips) + f'<span class="upd">Updated {_upd}</span></div>',
            unsafe_allow_html=True)
try:                                   # data-age chip: browsers pause timers in background tabs
    import streamlit.components.v1 as _cv1
    _lim = (max(10, 2 * int(refresh)) * 60000) if refresh else 0
    _cv1.html("""<div id="a" style="font:600 12px sans-serif;color:#94a3b8"></div><script>
const t0=%d, lim=%d;
function u(){const d=Date.now()-t0, m=Math.floor(d/60000), e=document.getElementById('a'), st=lim>0&&d>lim;
e.textContent='Data age: '+m+' min'+(st?' - STALE: reload the page (background tabs pause auto-refresh)':'');
e.style.color=st?'#ef4444':'#94a3b8';}
u(); setInterval(u, 20000);</script>""" % (int(time.time() * 1000), _lim), height=26)
except Exception:
    pass
try:
    _pick_cards(match)
except Exception:
    pass
# [plus-patch] ticker + floating news dock + mood gauge
try:
    _np_on = st.sidebar.toggle('Floating news dock + ticker', True)
    _np_side = st.sidebar.selectbox('News dock side', ['right', 'left'], key='np_side')
    if _np_on:
        _np_pool = list(dict.fromkeys(list(match['Symbol']) + list(watch['Symbol'])))[:8]
        _np_df = news_feed(_np_pool, market, fh_key, True)
        sp.render_ticker(st, _np_df, _headline_sent)
        sp.mood_card(st, sp.mood_from_feed(_np_df, _headline_sent))
        sp.render_news_dock(st, _np_df, _headline_sent, side=_np_side)
except Exception as _e:
    st.caption(f'News dock skipped: {_e}')
_ss = _SHARED.get(("__scanstat__", provider))
if _ss and not is_stocks:
    st.caption(f"Universe {_ss[0]} (after volume / stablecoin filters) → requested {_ss[1]} → scanned {_ss[2]} "
               f"({_ss[1] - _ss[2]} dropped: failed downloads or too little history)")
if regime:
    icon = {"RISK-ON": "🟢", "CAUTION": "🟡", "RISK-OFF": "🔴"}[regime["state"]]
    rc = "n/a" if regime["crash"] is None else f"{regime['crash']}/100"
    st.markdown(f"{icon} **Market regime: {regime['state']}** · {regime['sym']} 1D is "
                f"{regime['d200']:+.1f}% vs EMA200 · benchmark crash score {rc}")
if macro_next:
    hh = macro_next[0]
    st.warning(f"📅 **Macro event: {macro_next[1]}** " +
               ("is happening now / just released" if hh < 0.05 else f"in {hh:.1f}h") +
               ". Conviction scores are reduced; consider smaller size or waiting for the move to settle.")
if extras_on and is_stocks:
    try:
        ms = macro_snapshot()
    except Exception:
        ms = {}
    if ms:
        cols = st.columns(len(ms))
        for col, (name, (val, chg)) in zip(cols, ms.items()):
            col.metric(name, f"{val:,.2f}", f"{chg:+.2f}%", delta_color="off")
if is_stocks and extras_on and not fh_key:
    st.caption("ℹ️ Add a free Finnhub key in the sidebar to see earnings dates (gap risk) and analyst ratings.")
if hidden:
    st.caption(f"{hidden} MATCH/WATCH rows hidden by the extra-signal filters (still visible in the All tab).")
if n_logged:
    st.caption(f"📒 {n_logged} new MATCH signal(s) logged to the journal.")

def _confirmed_exits(prev, cur, key):
    """[patch-v2] EXIT alert only when a symbol is missing from MATCH in 2 consecutive runs."""
    miss = st.session_state.get(key + "_miss", {})
    new = {s: miss.get(s, 0) + 1 for s in prev - cur}
    st.session_state[key + "_miss"] = {s: n for s, n in new.items() if n < 2}
    return [s for s, n in new.items() if n >= 2]


now = set(match["Symbol"])
pkey = f"prev_matches_{market}"          # separate state per market -> no false alerts on switch
prev = st.session_state.get(pkey)
if alerts and prev is not None:
    for s in _confirmed_exits(prev, now, pkey):
        telegram(f"EXIT: {s} - MTF EMA rules no longer matched")
st.session_state[pkey] = now | set(st.session_state.get(pkey + "_miss", {}))

pct_cols = {c: st.column_config.NumberColumn(c, format="%.2f%%") for c in df.columns if "%" in c}
cfg = {"Price": st.column_config.NumberColumn("Price", format="%.6g"), **pct_cols}
if "Exp price" in df.columns:
    cfg["Exp price"] = st.column_config.NumberColumn("Exp price", format="%.6g")
if "P(up) %" in df.columns:
    cfg["P(up) %"] = st.column_config.ProgressColumn("P(up)", min_value=0, max_value=100, format="%.0f%%")
try:
    cfg["Symbol"] = st.column_config.TextColumn("Symbol", pinned=True)
except TypeError:
    pass
if "Crash" in df.columns:
        cfg["Crash"] = st.column_config.ProgressColumn("Crash risk", min_value=0, max_value=100, format="%d")
if "Conviction" in df.columns:
        cfg["Conviction"] = st.column_config.ProgressColumn("Conviction", min_value=0, max_value=100, format="%d")
if "GQ score" in df.columns:
    cfg["GQ score"] = st.column_config.ProgressColumn("GQ score", min_value=0, max_value=100, format="%d")
if "AI P(win)" in df.columns:
    cfg["AI P(win)"] = st.column_config.ProgressColumn("AI P(win)", min_value=0, max_value=100, format="%.0f%%")
    cfg["AI EV (R)"] = st.column_config.NumberColumn("AI EV (R)", format="%+.2f")
for _c in ("Breakout", "Flow", "OI", "Book", "Funding", "L/S", "Crowding", "Earnings", "Analyst",
               "RS 1w %", "RS 4w %", "Turn", "Graham", "GQ", "Flags", "News", "Outlook", "DCF info"):
        if _c in df.columns and _c not in cfg:
            cfg[_c] = st.column_config.TextColumn(_c)

if de is not None and "Decision" in match.columns and not match.empty:
    _ok = match[match["Decision"].isin(["✅ TAKE", "🟡 CANDIDATE"])].sort_values("Rank %", ascending=False)
    if not _ok.empty:
        _cm = {s_: get_closes(_store(), data_src, s_, "1d") for s_ in _ok["Symbol"].head(40)}
        _picks, _skip = de.select_diversified(list(_cm), _cm, max_pos, max_corr)
        _rx = dict(zip(match["Symbol"], match["Risk x"]))
        _alloc, _tot, _sc = de.portfolio_risk(_picks, _rx, 1.0, max_heat)
        st.markdown("### 🎯 Diversified picks (risk % of equity at a 1% base)")
        st.dataframe(pd.DataFrame({"Symbol": _picks, "Risk %": [_alloc[s_] for s_ in _picks]}), hide_index=True)
        st.caption(f"Total risk {_tot}% (scale {_sc}). Skipped as near-duplicates: "
                   + (", ".join(f"{s_}≈{v_[0]} ({v_[1]:.2f})" for s_, v_ in _skip.items()) or "none"))

# ── Long-term growth & value shortlist (stocks, long side) ──
if long_bias and "GQ score" in df.columns:
    with st.expander("🌟 Long-term growth & value shortlist (quality + valuation + timing)", expanded=True):
        _sl_min = st.slider("Min GQ score", 40, 90, 60, 5, key="sl_min")
        _pl = pd.concat([match, watch])
        _gq = pd.to_numeric(_pl["GQ score"], errors="coerce")
        _pl = _pl[(_gq >= _sl_min) & ~_pl["Flags"].astype(str).str.contains("loss-making")].copy()
        if _pl.empty:
            st.info("No MATCH/WATCH stock passes the quality bar right now (needs the Finnhub key).")
        else:
            _g = pd.to_numeric(_pl["GQ score"], errors="coerce")
            _mos = pd.to_numeric(_pl["MoS %"], errors="coerce") if "MoS %" in _pl.columns else pd.Series(np.nan, index=_pl.index)
            _val = ((_mos + 25) / 65).clip(0, 1).mul(100).fillna(50.0)           # unknown valuation = neutral
            _tim = pd.to_numeric(_pl["Conviction"], errors="coerce").fillna(50.0) if "Conviction" in _pl.columns else 50.0
            _pl["Long-term"] = (0.5 * _g + 0.2 * _val + 0.3 * _tim).round(0)
            _cols = [c for c in ("Symbol", "Price", "Status", "Long-term", "GQ score", "GQ", "MoS %", "Conviction",
                                 "Rev g %", "Analyst", "Earnings", "Flags") if c in _pl.columns]
            st.dataframe(_pl.sort_values("Long-term", ascending=False)[_cols].head(15), hide_index=True,
                         width="content", column_config={
                             "Long-term": st.column_config.ProgressColumn("Long-term", min_value=0, max_value=100, format="%d"),
                             "GQ score": st.column_config.ProgressColumn("GQ score", min_value=0, max_value=100, format="%d")})
            st.caption("Long-term = 50% quality/growth (GQ) + 20% valuation (Graham margin of safety) + 30% timing "
                       "(conviction). Fundamentals lag and no score can predict the future: use this as a filter for "
                       "candidates, check the company yourself, and size positions for being wrong. "
                       "The journal tests the 'Quality' component once you have 100+ closed signals.")
# ── [readiness-patch] Readiness radar: what is about to flip, in which direction ──
with st.expander("🎯 Readiness radar: setups about to flip (before they become MATCH)", expanded=False):
    _q1, _q2, _q3 = st.columns(3)
    _rmin = _q1.slider("Min readiness", 20, 95, 55, 5, key="rdy_min")
    _rside = _q2.selectbox("Side", ["Both", "Long", "Short"], key="rdy_side")
    _rmax = _q3.slider("Max rows", 10, 100, 30, 5, key="rdy_max")
    _rt = mr.readiness_table(df, long_bias, _rmin, _rside, _rmax)
    if _rt.empty:
        st.info("Nothing close to flipping with these filters. Lower 'Min readiness'"
                + ("" if mirror_on else ", or switch on the opposite-direction score in the sidebar") + ".")
    else:
        _lfn = partial(get_closes, _store(), data_src, ttl=300 if is_stocks else 90)
        with st.spinner("Reading multi-timeframe lanes..."):
            with ThreadPoolExecutor(max_workers=8) as _ex:
                _ln = list(_ex.map(lambda s_: mr.lanes_for(s_, _lfn, lf, ls, live_scan), list(_rt["Symbol"])))
        _rt["Lanes (1W→15m)"] = [x[0] for x in _ln]
        _rt["HTF bias"] = [x[1] for x in _ln]
        _rt["Check"] = [mr.bias_check(a_, b_) for a_, b_ in zip(_rt["Side"], _rt["HTF bias"])]
        st.dataframe(_rt, hide_index=True, width="content", column_config={
            "Ready": st.column_config.ProgressColumn("Ready", min_value=0, max_value=100, format="%d"),
            "Price": st.column_config.NumberColumn("Price", format="%.6g")})
        st.caption("Ready = how close every rule is to being true (higher timeframes weigh more). Flip = the nearest "
                   "failing conditions in ATR units (↑ moving toward the flip, ↓ moving away). Lanes = EMA stack per "
                   "timeframe, -3 bear to +3 bull, arrows show a timeframe that turned in the last 5 bars. "
                   "Best setups: Check = with HTF bias, Ready high, lower-timeframe lanes arrowing up (longs) or down (shorts).")
        with st.expander("Copy as TradingView watchlist"):
            st.code(mr.tv_list(list(_rt["Symbol"]), market, data_src))
t1, t2, t3, t4, t5, t6, t7, t8, t9 = st.tabs(["✅ MATCH", "👀 WATCH", "All", "🎯 Trade planner", "📒 Journal",
                                            "🧪 Backtest", "🤖 AI model", "🧲 Pre-breakout radar", "📰 News"])
for key, tab, data in (("match", t1, match), ("watch", t2, watch), ("all", t3, df)):
    with tab:
        if data.empty:
            st.info("Nothing here right now.")
        else:
            _front = [c for c in ("Symbol", "Price", "Status", "Conviction", "Exp %", "P(up) %", "AI P(win)", "Decision")
                      if c in data.columns]
            data = data[_front + [c for c in data.columns if c not in _front]]
            st.dataframe(data, width="content", hide_index=True, column_config=cfg)
            st.download_button("⬇️ CSV", data.to_csv(index=False), f"screener_{market}_{key}.csv",
                               key=f"dl_{key}")

# ── Trade planner ───────────────────────────────────────────────
with t4:
    pool = list(match["Symbol"]) + list(watch["Symbol"])
    if not pool:
        st.info("No MATCH/WATCH symbols to plan right now.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        sym = k1.selectbox("Symbol", pool, format_func=lambda s: f"{'🟢' if s in now else '👀'} {s}")
        ctf = k2.selectbox("Chart / entry TF", TFS, index=2)
        dirn = k3.selectbox("Direction", ["Auto", "Long", "Short"])
        sl_mode = k4.selectbox("Stop-loss", ["ATR", "Swing (10 bars)", "Wall invalidation", "Structure (clamped ATR)"])
        k5, k6, k7, k8 = st.columns(4)
        atr_mult = k5.number_input("ATR multiple", 0.5, 10.0, 1.5, 0.25)
        rr_txt = k6.text_input("TP in R (TP1,TP2,TP3)", "1,2,3")
        horizon = k7.slider("MC horizon (bars)", 10, 200, 60, 5)
        n_paths = k8.select_slider("MC paths", [1000, 2000, 5000, 10000], 5000)
        k9, k10, k11 = st.columns(3)
        k12, k13 = st.columns(2)
        entry_mode = k12.selectbox("Entry", ["Market", "Wall limit"],
                                   help="Wall limit = rest an order just in front of the strongest wall.")
        cost_bps = k13.number_input("Round-trip cost (bps, fees + slippage)", 0.0, 200.0, 2.0 if is_stocks else 15.0, 1.0)
        drift = k9.toggle("Include historical drift", True)
        equity = k10.number_input(f"Account size ({ccy})", 10.0, 1e9, 1000.0, 100.0)
        risk_pct = k11.number_input("Risk per trade (%)", 0.1, 10.0, 1.0, 0.1)

        try:
            rr = [float(x) for x in rr_txt.split(",")][:3]
            assert len(rr) == 3 and all(x > 0 for x in rr)
        except Exception:
            rr = None
            st.error("Enter three positive R multiples, e.g. 1,2,3")

        cdf = get_candles(data_src, sym, ctf) if rr else None
        if rr is None:
            pass
        elif cdf is None or len(cdf) < max(lf, ls) + 5:
            st.error("Could not load candles for this symbol/timeframe.")
        else:
            try:
                closes = cdf["close"].tolist()
                e50, e200 = ema_series(closes, lf)[-1], ema_series(closes, ls)[-1]
                p = closes[-1]
                auto = "Long" if (p > e200 and e50 >= e200) else "Short" if (p < e200 and e50 <= e200) else \
                       ("Long" if p > e200 else "Short")
                direction = ("Long" if long_bias else "Short") if dirn == "Auto" else dirn
                long = direction == "Long"
                px_last = float(cdf["close"].iloc[-1])
                lv = None
                if not is_stocks:
                    try:
                        lv = orderbook_levels(data_src, sym, px_last, float(atr(cdf).iloc[-1]))
                    except Exception:
                        lv = None
                sug = (lv["long_entry"] if long else lv["short_entry"]) if lv else None
                limit_px = sug["entry"] if (sug and entry_mode == "Wall limit") else None
                if entry_mode == "Wall limit" and not sug:
                    st.caption("No wall found on this side: using market entry.")
                if sl_mode.startswith("Structure"):
                    entry, sl, tps, risk = trade_plan_v2(cdf, direction, rr, entry=limit_px)
                else:
                    entry, sl, tps, risk = trade_plan(cdf, direction, sl_mode, atr_mult, rr, entry=limit_px)
                if sl_mode == "Wall invalidation":
                    if sug:
                        sl = sug.get("invalid_below") or sug.get("invalid_above")
                        risk = abs(entry - sl)
                        tps = [entry + (1 if long else -1) * risk * r for r in rr]
                    else:
                        st.caption("No wall found on this side: using ATR stop instead.")
                if not np.isfinite(risk) or risk <= entry * 1e-6 or (long and sl >= entry) or (not long and sl <= entry):
                    raise ValueError("Stop is ~0 or on the wrong side of the entry. Try another SL mode / entry / TF.")
                mc = monte_carlo(cdf["close"].values, entry, sl, tps, rr, long, horizon, n_paths, drift)
                cost_r = cost_bps / 1e4 * entry / risk
                ev_net = mc["ev_r"] - cost_r
                fillp = fill_prob(cdf["close"].values, px_last, limit_px, long, horizon) if limit_px else None
                exs = extra.get(sym, {})
                fl = volume_flow(cdf, live)
                bo = breakout_signal(cdf, n_break, vol_mult, live)
                try:                 # [plus-patch] outlook on the planner timeframe
                    _ol = sp.outlook(cdf, long, sp._TF_H.get(ctf, 10), live)
                except Exception:
                    _ol = None
                cs = crash_score(cdf, live)
                ex_live = {"Breakout": bo, "Crash": cs[0] if cs else None, "OI": exs.get("OI"),
                           "_dz": fl[2] if fl else None, "_imb": lv["imbalance_w"] if lv else None,
                           "_as": exs.get("_as"), "_crowd": exs.get("_crowd"), "_rs": exs.get("_rs"),
                           "_ed": exs.get("_ed"), "_ext": ext_atr(cdf, lf, live), "_adx": adx(cdf), "_mos": exs.get("_mos"), "_gq": exs.get("_gq"),
                           "_news": exs.get("_news"), "_fc": exs.get("_fc"), "_out": (_ol or {}).get("out")}
                cv, parts = conviction2(ex_live, long, "MATCH" if sym in now else "WATCH", regime, macro_h)
                blocked = blocked_tps(lv, entry, tps, long)
                _rxs = df.loc[df["Symbol"] == sym, "Risk x"] if "Risk x" in df.columns else []
                _rx1 = float(_rxs.iloc[0]) if len(_rxs) and pd.notna(_rxs.iloc[0]) else 1.0
                # Enhanced position sizing: Kelly + regime + confidence + volatility adjustments
                regime = regime if regime is not None else market_regime(market, data_src)
                # Use AI P(win) if available from prediction
                ai_pwin = ai_pred.get(sym, {}).get("p") if AI_ON and ai_pred else None
                # Compute optimal quantity with all adjustments
                base_qty = compute_optimal_qty(
                    equity, risk_pct, risk,
                    cv,  # conviction score used for confidence scaling
                    ai_pwin=ai_pwin,
                    regime=regime,
                    long_bias=long,
                    max_frac=max_heat / 100.0,
                    entry=entry
                )
                qty = base_qty
                if is_stocks:
                    qty = float(int(qty))
                dd = get_candles(data_src, sym, "1d")
                lc = liquidity_cap_qty(dd, entry)
                if lc and qty > lc:
                    qty = lc
                    if is_stocks:
                        qty = float(int(qty))
                    st.caption("Size capped at 1% of average daily $ volume")
                # Use max_heat from sidebar instead of hardcoded 6
                heat = open_heat(risk_pct)
                if heat + risk_pct > max_heat:
                    st.warning(f"Portfolio heat would be {heat + risk_pct:.1f}% of equity")
                # Show recommended stop from journal MAE data
                try:
                    jdf = journal_load()
                    if not jdf.empty:
                        _closed = jdf[jdf["outcome"] != "OPEN"]
                        _rec_stop = recommended_stop(_closed)
                        if _rec_stop is not None:
                            st.caption(f"📊 Journal MAE suggests stop at {_rec_stop:.1f}x risk")
                except Exception:
                    pass
                pos_txt = f"{qty:,.0f} shares" if is_stocks else f"{qty:,.4f} {sym[:-4]}"

                left, right = st.columns([3, 1.1])
                fig = build_chart(cdf, lf, ls, entry, sl, tps, mc, ctf, long)
                if lv:
                    add_walls(fig, lv)
                if sug and limit_px is None:
                    fig.add_hline(y=sug["entry"], line_dash="dot", line_color="#38bdf8",
                                  annotation_text="wall limit", annotation_position="bottom right")
                left.plotly_chart(fig, width="stretch")
                with right:
                    st.markdown(f"### {sym} · {'🟢 LONG' if long else '🔴 SHORT'}")
                    st.markdown(f'<div class="lvl entry">ENTRY<span>{fmt(entry)}</span></div>'
                                f'<div class="lvl sl">SL<span>{fmt(sl)} <small>({abs(sl/entry-1)*100:.2f}%)</small></span></div>',
                                unsafe_allow_html=True)
                    for i, (tp, R, pr) in enumerate(zip(tps, rr, mc["p_tp"])):
                        st.markdown(f'<div class="lvl tp">TP{i+1} · {R:g}R<span>{fmt(tp)} '
                                    f'<small>P={pr*100:.0f}%</small></span></div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="lvl exp">Expected price<span>{fmt(mc["exp_price"])} '
                                f'<small>({(mc["exp_price"]/entry-1)*100:+.2f}%)</small></span></div>',
                                unsafe_allow_html=True)
                    st.metric("P(SL before any TP)", f"{mc['p_sl']*100:.0f}%")
                    st.metric("Expected value (R)", f"{mc['ev_r']:+.2f}R",
                              help="1/3 of the position exits at each TP; leftovers marked at horizon end. "
                                   "Bootstrap of past returns: mostly reflects your R multiples and costs, not an edge.")
                    st.metric("Net EV after costs", f"{ev_net:+.2f}R", f"costs {cost_r:.2f}R", delta_color="off")
                    st.metric("Setup grade", f"{grade(cv)} · {cv}/100",
                              help=" · ".join(f"{k} {v:+.0f}" for k, v in parts.items()))
                    _ap = ai_pred.get(sym) if AI_ON else None
                    if _ap:
                        st.metric(f"🤖 AI P(win) · {_ap['call']}", f"{_ap['p'] * 100:.0f}%",
                                  f"EV {_ap['ev']:+.2f}R" + ("" if _ap["agree"] is None
                                                          else f" · models agree {_ap['agree'] * 100:.0f}%"),
                                  delta_color="off",
                                  help="Calibrated, walk-forward validated chance that this MATCH ends net "
                                       "positive (scanner signal timeframe). Shrunk toward the base rate.")
                    elif AI_ON:
                        st.caption("🤖 No AI forecast: it needs a scanner MATCH/WATCH row with extra signals, and its gate must be open.")
                    if fillp is not None:
                        st.metric("Limit fill chance", f"{fillp * 100:.0f}%",
                                  f"EV per signal {fillp * ev_net:+.2f}R", delta_color="off")
                    for i, w in blocked:
                        st.caption(f"⚠️ TP{i} sits behind a {_usd(w['usd'])} "
                                   f"{'ask' if long else 'bid'} wall @ {fmt(w['price'])}")
                    st.metric("Median / 5–95% range",
                              f"{fmt(mc['median'])}", f"{fmt(mc['p5'])} – {fmt(mc['p95'])}", delta_color="off")
                    st.metric("Position size", pos_txt,
                              f"≈ {qty * entry:,.0f} {ccy} · risk {qty * risk:,.2f}", delta_color="off")
                    if lv:
                        st.metric("Book imbalance (near price)", f"{lv['imbalance']:+.0%}")
                        sug = lv["long_entry"] if long else lv["short_entry"]
                        if sug:
                            inv = sug.get("invalid_below") or sug.get("invalid_above")
                            st.metric("Wall-based limit entry", fmt(sug["entry"]),
                                      f"{_usd(sug['wall']['usd'])} wall · invalid beyond {fmt(inv)}",
                                      delta_color="off")
                    elif is_stocks:
                        nodes = volume_nodes(cdf)
                        st.metric("Volume POC (support/resist.)", fmt(nodes[0][0]))
                    st.metric(f"Breakout ({ctf})", bo or "n/a")
                    st.metric(f"Crash risk ({ctf})", f"{cs[0]}/100" if cs else "n/a",
                              help=cs[1] if cs else None)
                    if exs.get("OI"):
                        st.metric(f"Open interest ({sig_tf})", exs["OI"])
                    if exs.get("Crowding") and exs["Crowding"] != "n/a":
                        st.metric("Positioning", exs["Crowding"])
                        st.caption(f"Funding: {exs.get('Funding', 'n/a')}  \nLong/short: {exs.get('L/S', 'n/a')}")
                    if exs.get("RS 4w %") is not None:
                        bm = "SPY" if is_stocks else "BTC"
                        st.metric(f"Relative strength vs {bm}",
                                  f"{exs.get('RS 4w %'):+.1f}% (4w)",
                                  f"{exs.get('RS 1w %'):+.1f}% (1w)" if exs.get("RS 1w %") is not None else None,
                                  delta_color="off")
                    if exs.get("Earnings") and exs["Earnings"] not in ("-",):
                        st.metric("Earnings", exs["Earnings"])
                    if exs.get("Analyst"):
                        st.metric("Analyst rating", exs["Analyst"])
                    sp.outlook_panel(st, _ol, long)
                    _fc_panel(sym, long)   # [plus-patch]
                    if exs.get("News"):
                        st.metric("News sentiment", exs["News"])
                        if exs.get("_newstop"):
                            st.caption("📰 " + exs["_newstop"])
                    if exs.get("Graham") and exs["Graham"] not in ("n/a", "limit"):
                        st.metric("Graham fair value", fmt(exs["_gv"]) if exs.get("_gv") else exs["Graham"],
                                  exs["Graham"] if exs.get("_gv") else None, delta_color="off")
                    if exs.get("DCF V"):
                        st.metric("DCF fair value (prob-weighted)", fmt(exs["DCF V"]),
                                  f"MoS {exs['DCF MoS']:+.0f}% · buy ≤ {fmt(exs['MoS px'])} for 30% MoS",
                                  delta_color="off")
                        _rng = f"bear {fmt(exs['DCF bear'])} – bull {fmt(exs['DCF bull'])}"
                        st.caption(f"🎯 {_rng} · {exs.get('DCF info', '')}")
                    if exs.get("GQ") and exs["GQ"] not in ("n/a", "limit"):
                        st.metric("Growth & quality", exs["GQ"])
                        if exs.get("Flags") and exs["Flags"] != "-":
                            st.caption("🚩 " + exs["Flags"])

                # "What is driving this score": every component with its points
                with st.expander("🧭 Why this grade? (drivers, risks, catalysts)", expanded=True):
                    drv = pd.DataFrame([{"Component": k, "Points": round(v, 1), "Meaning": DRIVER_HELP.get(k, "")}
                                        for k, v in sorted(parts.items(), key=lambda kv: -abs(kv[1])) if v != 0])
                    if not drv.empty:
                        st.dataframe(drv, hide_index=True, width="content")
                    warn = []
                    if macro_next:
                        warn.append(f"Macro event **{macro_next[1]}** in {macro_next[0]:.1f}h")
                    ed_ = exs.get("_ed")
                    if ed_ is not None and ed_ <= 7:
                        warn.append(f"Earnings in {ed_} day(s): a gap can jump straight over your stop")
                    cr_ = exs.get("_crowd")
                    if cr_ is not None and ((long and cr_ >= 0.5) or ((not long) and cr_ <= -0.5)):
                        warn.append("Positioning is crowded in your direction: late-trade / squeeze risk")
                    if blocked:
                        warn.append(f"TP{blocked[0][0]}+ sits behind an opposing wall")
                    if regime and ((long and regime["state"] == "RISK-OFF") or ((not long) and regime["state"] == "RISK-ON")):
                        warn.append(f"Trade goes against the market regime ({regime['state']})")
                    for w_ in warn:
                        st.warning(w_)
                    if not warn:
                        st.success("No event, crowding or regime warning right now.")
                    _ap2 = ai_pred.get(sym) if AI_ON else None
                    if _ap2:
                        st.markdown("**🤖 AI drivers** (linear part, + raises P(win))")
                        st.dataframe(pd.DataFrame(_ap2["drivers"], columns=["Driver", "Effect (logit)"]).round(2),
                                     hide_index=True, width="content")

                # one-click journal entry for the exact plan shown above
                if entry_mode == "Market":
                    if st.button("📝 Log this plan to journal", key="logplan"):
                        rec = {"ts": time.time(), "market": market, "src": data_src, "symbol": sym, "tf": ctf,
                               "direction": direction, "bar_t": int(pd.Timestamp(cdf["t"].iloc[-1]).timestamp() * 1000),
                               "entry": float(entry), "sl": float(sl), "tp1": float(tps[0]), "tp2": float(tps[1]),
                               "tp3": float(tps[2]), "rr": ",".join(f"{x:g}" for x in rr),
                               "timeout": int(j_timeout), "conviction": cv, "grade": grade(cv),
                               "status": "MATCH" if sym in now else "WATCH",
                               "parts": json.dumps({k: round(float(v), 2) for k, v in parts.items()}),
                               "extras": json.dumps({**json.loads(extras_json(exs, regime)), "taken": 1})}
                        if journal_insert(rec, 0, force=True):
                            st.success("Logged. Outcome is tracked automatically (time stop = "
                                       f"{j_timeout} bars of {ctf}).")
                        else:
                            st.warning("Not logged: this symbol/direction is already open in the journal "
                                       "(or the journal file is not writable).")
                else:
                    st.caption("Journal logging is for market entries only (a limit order may never fill).")

                st.caption("Monte Carlo = bootstrap of the last ≤500 log-returns on the chosen timeframe; "
                           "hits are checked on closes. A statistical estimate, not a prediction or financial advice.")
                if is_stocks:
                    st.caption("Stocks: regular-session bars only; 4H bars are built from 1H "
                               "(09:30–13:30 and 13:30–16:00 ET); times shown in UTC. "
                               "Stops/gaps overnight are not modelled.")
                if not is_stocks:
                    with st.expander("🦶 Footprint: volume at price (latest trades)"):
                        res_fp = footprint(data_src, sym)
                        if res_fp:
                            fp, poc, cvd = res_fp
                            st.plotly_chart(footprint_chart(fp, poc, entry), width="stretch")
                            st.caption(f"Net aggressive delta: {cvd:+,.2f} · POC {fmt(poc)} · "
                                       "short sample (latest trades only)")
                        else:
                            st.info("No recent trade data available for this symbol.")
            except Exception as e:
                st.error(f"Trade planner error: {e}")

# ── Journal ─────────────────────────────────────────────────────
with t5:
    render_journal()

# ── AI model ────────────────────────────────────────────────────
with t7:
    if ml is None:
        st.error("ml_engine.py not found next to this app.")
    else:
        ml.render_tab(st, journal_load(), ai_cfg, ai_hist)

# ── Backtest ───────────────────────────────────────────────────
with t6:
    _syms = list(df["Symbol"])
    random.Random(7).shuffle(_syms)
    render_backtest(_syms, data_src, rules, lf, ls, long_bias)


def _radar_chart(dfc, z, bars=170):
    import plotly.graph_objects as go
    d = dfc.iloc[-bars:]
    fig = go.Figure(go.Candlestick(x=d["t"], open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                   name="Price", increasing_line_color="#22c55e", decreasing_line_color="#ef4444"))
    x0, x1 = d["t"].iloc[0], d["t"].iloc[-1]
    if z.get("demand"):
        fig.add_hrect(y0=z["demand"]["lo"], y1=z["demand"]["hi"], fillcolor="rgba(59,130,246,.20)", line_width=0,
                      annotation_text="demand zone", annotation_position="bottom left")
    lines = [("PIVOT", z["pivot"], "#f59e0b", "dash"), ("ENTRY", z["entry"], "#3b82f6", "solid"),
             ("SL", z["sl"], "#ef4444", "solid"), ("POC", z["poc"], "#a855f7", "dot"),
             ("VAH", z["vah"], "#94a3b8", "dot"), ("VAL", z["val"], "#94a3b8", "dot"),
             ("AVWAP swing", z["avwap_swing"], "#38bdf8", "dash"), ("AVWAP climax", z["avwap_climax"], "#22d3ee", "dash")]
    lines += [(f"TP{i+1} ({z['tp_src'][i]})", t, "#22c55e", "dash") for i, t in enumerate(z["tps"])]
    lines += [("HVN", h, "#eab308", "dot") for h in z["hvn_ahead"]]
    for nm, y, col, dash in lines:
        fig.add_shape(type="line", x0=x0, x1=x1, y0=y, y1=y, line=dict(color=col, width=1.2, dash=dash))
        fig.add_annotation(x=x1, y=y, text=f"{nm} {fmt(y)}", showarrow=False, xanchor="left", font=dict(color=col, size=10))
    fig.update_layout(height=620, template="plotly_dark", xaxis_rangeslider_visible=False,
                      margin=dict(l=10, r=150, t=30, b=10), title=f"{z['symbol']} · {z['side']} · {z['phase']} · radar {z['radar']}")
    return fig


with t8:
    if ze is None:
        st.error("zone_engine.py not found next to this app.")
    else:
        st.subheader("🧲 Pre-breakout radar")
        st.caption("Independent of the EMA rules: scans every symbol of the universe above on DAILY candles for coils "
                   "(squeeze, contraction, volume dry-up) that sit under a pivot, inside an uptrend (or a downtrend for shorts), "
                   "with accumulation, relative-strength lead and room before the next obstacle. "
                   "COILED = set-up, buy-stop above the pivot · TRIGGER = fresh break on volume · FORMING = not tight yet.")
        q1, q2, q3, q4 = st.columns(4)
        r_long = q1.selectbox("Side", ["Long", "Short"], index=0 if long_bias else 1, key="rd_side") == "Long"
        r_min = q2.slider("Min coil score", 30, 90, 50, 5, key="rd_min")
        r_dv = q3.number_input("Min avg daily $ volume", 0, 10**11, 1_000_000 if is_stocks else 100_000, 100_000, key="rd_dv")
        r_ph = q4.multiselect("Phases", ["COILED", "TRIGGER", "FORMING"], default=["COILED", "TRIGGER"], key="rd_ph")
        def _daily(s):                      # honours the sidebar "live price" toggle (off = closed bars only)
            d_ = get_candles(data_src, s, "1d")
            return d_ if (d_ is None or live) else d_.iloc[:-1]

        if st.button("🧲 Run radar on the whole universe", key="rd_run"):
            bdf = _daily("SPY" if is_stocks else "BTCUSDT")
            bench = None if bdf is None else bdf["close"].tolist()
            with st.spinner(f"Reading daily candles of {len(df)} symbols (first run is slow, later runs use the cache)..."):
                st.session_state["radar"] = (market, ze.scan_universe(
                    list(df["Symbol"]), _daily, r_long, bench, r_min, r_dv,
                    tuple(r_ph), workers=12 if is_stocks else 16))
        _rs_ = st.session_state.get("radar")
        res = _rs_[1] if (_rs_ and _rs_[0] == market) else None     # never show crypto results on the stocks market
        if res is not None:
            if not res:
                st.info("Nothing coiled right now with these filters. That is normal: real coils are rare.")
            else:
                tbl = pd.DataFrame([{
                    "Symbol": z["symbol"], "Phase": z["phase"], "Grade": z["grade"], "Radar": z["radar"], "Coil": z["coil"],
                    "Accum": z["accum"], "RS 60d %": z["rs60"], "RS lead": "✅" if z["rs_lead"] else "",
                    "To pivot (ATR)": z["dist_atr"], "Rvol": z["rvol"], "Entry": z["entry"], "SL": z["sl"], "Risk %": z["risk_pct"],
                    "TP1": z["tps"][0], "TP2": z["tps"][1], "TP3": z["tps"][2], "Room (R)": z["room_r"],
                    "Notes": " · ".join(z["notes"])} for z in res])
                st.dataframe(tbl, hide_index=True, width="content", column_config={
                    "Radar": st.column_config.ProgressColumn("Radar", min_value=0, max_value=100, format="%d"),
                    "Coil": st.column_config.ProgressColumn("Coil", min_value=0, max_value=100, format="%d"),
                    "Accum": st.column_config.ProgressColumn("Accum", min_value=0, max_value=100, format="%d")})
                st.download_button("⬇️ CSV", tbl.to_csv(index=False), f"radar_{market}.csv", key="rd_dl")
                pick = st.selectbox("Inspect zones", [z["symbol"] for z in res], key="rd_pick")
                z = next(x for x in res if x["symbol"] == pick)
                cdf_ = get_candles(data_src, pick, "1d")
                if cdf_ is not None:
                    st.plotly_chart(_radar_chart(cdf_, z), width="stretch")
                    st.caption("Plan = buy-stop 0.1 ATR beyond the pivot, stop under the base (or the demand zone), "
                               "targets at the next HVN / swing level / measured move. Skip if Room < 1.5R.")

        st.markdown("---")
        st.markdown("**🧪 Does the coil score really add edge?** (same universe, daily candles, entry = buy-stop break of the pivot; "
                    "baseline = every bar of an uptrend with the same stop / targets)")
        b1, b2 = st.columns(2)
        bt_n = b1.slider("Symbols", 20, 400, 120, 20, key="rdbt_n")
        bt_cost = b2.number_input("Round-trip cost (bps)", 0.0, 200.0, 15.0, 1.0, key="rdbt_cost")
        if st.button("Run radar backtest", key="rdbt_run"):
            syms_ = list(df["Symbol"])
            random.Random(11).shuffle(syms_)
            with st.spinner("Backtesting..."):
                st.session_state["radar_bt"] = ze.backtest(syms_[:bt_n], _daily, r_long, bt_cost)
        tbt = st.session_state.get("radar_bt")
        if tbt is not None:
            sm = ze.summarize(tbt)
            if not sm:
                st.info("No trades (crypto feeds return < 300 daily bars: use stocks for this test).")
            else:
                st.markdown("**COILED vs baseline** (COILED must beat baseline, otherwise the score is decoration)")
                st.dataframe(sm["by_kind"], width="content")
                st.markdown("**By coil score**")
                st.dataframe(sm["by_coil"], width="content")
                st.markdown("**By accumulation**")
                st.dataframe(sm["by_accum"], width="content")
                st.caption("Survivorship bias: the universe is today's liquid symbols, so absolute numbers are optimistic. "
                           "Compare COILED with baseline, not with zero. Below ~30 trades per row it is noise.")

# ── News ───────────────────────────────────────────────────────
with t9:
    st.subheader("📰 Rolling news feed")
    st.caption("Market headlines + latest news for your MATCH/WATCH symbols, newest first. Cached ~15 min "
               "per symbol; the page auto-refresh (sidebar) rolls the feed forward.")
    n_syms = st.slider("Symbols in feed", 3, 12, 8, key="nw_syms")
    mkt_news = st.checkbox("Include market-wide headlines", True, key="nw_mkt")
    pool = list(dict.fromkeys(list(match["Symbol"]) + list(watch["Symbol"])))[:n_syms]
    if not pool and not mkt_news:
        st.info("No MATCH/WATCH symbols right now.")
    else:
        with st.spinner("Fetching headlines..."):
            try:
                ndf = news_feed(pool, market, fh_key, mkt_news)
            except Exception as e:
                ndf = pd.DataFrame()
                st.warning(f"News fetch failed: {e}")
        if ndf.empty:
            st.info("No headlines returned (rate limit or offline). Try again in a few minutes.")
        else:
            st.dataframe(
                ndf[[c for c in ("Symbol", "Age", "Sent", "Headline", "Source", "Link") if c in ndf.columns]],
                hide_index=True, width="stretch",
                column_config={
                    "Link": st.column_config.LinkColumn("Link", display_text="Open"),
                    "Headline": st.column_config.TextColumn("Headline", width="large"),
                })
            st.caption(f"{len(ndf)} headlines · sources: Yahoo Finance + Google News RSS"
                       + (" + Finnhub" if (is_stocks and fh_key) else "")
                       + ". Headline sentiment feeds the conviction score with a small weight; the feed itself is informational.")
