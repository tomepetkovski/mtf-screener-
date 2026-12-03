"""screener_plus.py  -  add-on for MTF EMA Screener Pro (drop next to app.py).

1. outlook()          analog (k-nearest-neighbour) forecast with a walk-forward self-check
2. sentiment v3       source weights, de-duplication, listicle damping, recency, sentiment TREND
3. floating news dock + scrolling ticker (pure HTML/CSS, no JavaScript)
4. design layer       CSS, KPI strip, outlook card, mood gauge

No streamlit import at module level: every render_* function receives `st`.
"""
from __future__ import annotations

import html
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import numpy as np
import pandas as pd

_LOCK = threading.Lock()
_CACHE: dict = {}


def _cached(key, ttl, fn):
    now = time.time()
    with _LOCK:
        hit = _CACHE.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1]
    val = fn()
    with _LOCK:
        if len(_CACHE) > 6000:
            _CACHE.clear()
        _CACHE[key] = (now, val)
    return val


def _esc(x) -> str:
    return html.escape(str(x if x is not None else ""), quote=True)


def _safe_url(u) -> str:
    try:
        p = urlparse(str(u))
        return str(u) if p.scheme in ("http", "https") and p.netloc else ""
    except Exception:
        return ""


# ═════════════════════════════════════════════════════════════════════════════
# 1. OUTLOOK: analog forecast
# ═════════════════════════════════════════════════════════════════════════════
# Idea: describe "what the chart looks like now" with 7 ATR-normalised features, find the most
# similar situations in THIS symbol's own past (de-clustered, so 5 neighbouring bars count once),
# and read what happened h bars later. The result is shrunk toward the symbol's base rate, and a
# walk-forward self-check on the same history decides how much the forecast is trusted. If the
# method has shown no skill on this symbol, the confidence is 0 and the conviction score ignores it.
_TF_H = {"15m": 16, "1h": 12, "4h": 12, "1d": 10, "1w": 8}


def _features(d: pd.DataFrame):
    c = d["close"].astype(float)
    h, l, v = d["high"].astype(float), d["low"].astype(float), d["volume"].astype(float)
    pc = c.shift()
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    a = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    dc = c.diff()
    up = dc.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-dc.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50)
    e20, e50 = c.ewm(span=20, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()
    vm = v.rolling(20).mean()
    F = pd.DataFrame({
        "r5": (c - c.shift(5)) / a,
        "r20": (c - c.shift(20)) / a,
        "ext": (c - e20) / a,
        "slope": (e50 - e50.shift(5)) / a,
        "rsi": (rsi - 50) / 25,
        "vol": np.log((v + 1) / (vm + 1)).clip(-2, 2),
        "atrr": (a / a.rolling(50).mean() - 1).clip(-1, 2),
    }).replace([np.inf, -np.inf], np.nan)
    return F.values.astype("float64"), c.values.astype("float64")


def _knn(R, fwd, t, h, k, prior_w=3.0):
    """Forecast for row t using only rows whose outcome was already known at t (<= t-h-1)."""
    hi = t - h - 1
    if hi < 60:
        return None
    x = R[t]
    if not np.isfinite(x).all():
        return None
    hist = R[: t + 1]
    ok_hist = np.isfinite(hist).all(1)
    if ok_hist.sum() < 60:
        return None
    med = np.median(hist[ok_hist], axis=0)
    mad = np.median(np.abs(hist[ok_hist] - med), axis=0) * 1.4826
    mad = np.where(mad < 1e-9, 1.0, mad)
    pool = np.arange(0, hi + 1)
    pool = pool[np.isfinite(R[pool]).all(1) & np.isfinite(fwd[pool])]
    if len(pool) < 60:
        return None
    Z = (R[pool] - med) / mad
    z = (x - med) / mad
    dist = np.sqrt(((Z - z) ** 2).sum(1))
    picked, pd_ = [], []
    for j in np.argsort(dist):
        i = pool[j]
        if all(abs(i - p) > h for p in picked):          # de-cluster: neighbours must be > h bars apart
            picked.append(i)
            pd_.append(dist[j])
            if len(picked) >= k:
                break
    if len(picked) < 8:
        return None
    f = fwd[picked]
    bw = max(float(np.median(pd_)), 1e-6)
    w = np.exp(-0.5 * (np.asarray(pd_) / bw) ** 2)
    base = float((fwd[pool] > 0).mean())
    p = (float((w * (f > 0)).sum()) + prior_w * base) / (float(w.sum()) + prior_w)
    return {"p": p, "base": base, "mean": float(np.average(f, weights=w)),
            "q10": float(np.percentile(f, 10)), "q90": float(np.percentile(f, 90)), "n": len(picked)}


def _hurst(c):
    r = np.diff(np.log(c[-400:]))
    r = r[np.isfinite(r)]
    if len(r) < 64:
        return None
    ks, vs = [], []
    for k in (1, 2, 4, 8, 16):
        n = len(r) // k
        if n < 8:
            continue
        s = r[: n * k].reshape(n, k).sum(1)
        ks.append(k)
        vs.append(s.var())
    if len(ks) < 3 or min(vs) <= 0:
        return None
    slope = np.polyfit(np.log(ks), np.log(vs), 1)[0]
    return float(np.clip(slope / 2, 0.0, 1.0))


def outlook(df, long=True, horizon=10, live=True, k=30, checks=30):
    """dict or None. Keys: p_up, long_p, base_dir, edge, exp_pct, q10_pct, q90_pct, n, hurst, hit, skill,
    n_chk, conf, label, out (-1..1 for the conviction score)."""
    d = df if live else df.iloc[:-1]
    if d is None or len(d) < 180:
        return None
    R, c = _features(d)
    fwd = np.full(len(c), np.nan)
    fwd[:-horizon] = c[horizon:] / c[:-horizon] - 1
    t = len(c) - 1
    cur = _knn(R, fwd, t, horizon, k)
    if cur is None:
        return None
    # walk-forward self-check: same method, only data known at each checkpoint
    hits, bs_m, bs_b = [], 0.0, 0.0
    lo, hi = int(len(c) * 0.5), len(c) - horizon - 1
    if hi > lo:
        for tt in np.unique(np.linspace(lo, hi, checks).astype(int)):
            pr = _knn(R, fwd, int(tt), horizon, k)
            if pr is None or not np.isfinite(fwd[tt]):
                continue
            o = 1.0 if fwd[tt] > 0 else 0.0
            bs_m += (pr["p"] - o) ** 2
            bs_b += (pr["base"] - o) ** 2
            if abs(pr["p"] - pr["base"]) >= 0.03:
                hits.append((pr["p"] > pr["base"]) == (o == 1.0))
    n_chk = len(hits)
    hit = float(np.mean(hits)) if n_chk else None
    skill = (1 - bs_m / bs_b) if bs_b > 0 and n_chk else None
    conf = 0.0
    if hit is not None:
        conf = float(np.clip((hit - 0.5) / 0.12, 0, 1) * min(1.0, n_chk / 15))
        if skill is not None and skill < 0:
            conf *= 0.5                                     # worse than the base rate in Brier terms
    p_up = cur["p"]
    long_p = p_up if long else 1 - p_up
    base_dir = cur["base"] if long else 1 - cur["base"]
    edge = long_p - base_dir
    if conf < 0.15:
        icon = "⚪"
    else:
        icon = "🟢" if edge >= 0.06 else "🔴" if edge <= -0.06 else "🟡"
    label = f"{icon} {long_p * 100:.0f}% · {cur['mean'] * 100:+.1f}%/{horizon}b"
    label += f" · hit {hit * 100:.0f}%" if hit is not None else " · unproven"
    return {"p_up": p_up, "long_p": long_p, "base_dir": base_dir, "edge": edge,
            "exp_pct": cur["mean"] * 100, "q10_pct": cur["q10"] * 100, "q90_pct": cur["q90"] * 100,
            "n": cur["n"], "hurst": _hurst(c), "hit": hit, "skill": skill, "n_chk": n_chk,
            "conf": conf, "horizon": horizon, "label": label,
            "out": float(np.clip(edge / 0.15, -1, 1) * conf)}


def attach_outlook(extra, candle_fn, src, tf, long, live, workers=8):
    """Adds extra[s]['Outlook'] (text), ['_out'] (-1..1), ['_outp'] (P in %), ['_outd'] (dict).
    candle_fn(src, symbol, tf) -> DataFrame (use get_candles)."""
    h = _TF_H.get(tf, 10)

    def one(s):
        def f():
            try:
                return outlook(candle_fn(src, s, tf), long, h, live)
            except Exception:
                return None
        return s, _cached(("out", src, s, tf, bool(long), bool(live)), 300, f)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for s, o in ex.map(one, list(extra)):
            if o:
                extra[s].update({"Outlook": o["label"], "_out": o["out"], "_outp": round(o["long_p"] * 100, 1),
                                 "_outd": o})
    return extra


def wrap_conviction(base_fn):
    """conviction2 = sp.wrap_conviction(conviction2). Adds 'Outlook' (+-6 points, scaled by proven skill).
    Guard: the outlook alone can never lift a setup over the 64 -> 65 (C -> B) boundary."""
    def conviction3(ex, long, status, regime, macro_h=None):
        score, p = base_fn(ex, long, status, regime, macro_h)
        o = ex.get("_out")
        if o is not None and np.isfinite(o) and o != 0:
            pts = 6.0 * float(o)
            p["Outlook"] = pts
            new = int(round(max(0, min(100, score + pts))))
            if score <= 64 < new:
                new = 64
            score = new
        return score, p
    return conviction3


# ═════════════════════════════════════════════════════════════════════════════
# 2. SENTIMENT v3
# ═════════════════════════════════════════════════════════════════════════════
_SRC_W = [  # (substring in lower-cased source, weight)
    (("reuters", "bloomberg", "wall street journal", "wsj", "financial times", "associated press",
      "cnbc", "barron", "sec.gov", "federal reserve"), 1.25),
    (("marketwatch", "coindesk", "the block", "theblock", "cointelegraph", "yahoo", "investopedia",
      "forbes", "benzinga", "investor's business", "decrypt"), 1.0),
    (("motley fool", "zacks", "insider monkey", "24/7 wall", "stocktwits", "tipranks"), 0.6),
]
_LISTICLE = re.compile(r"^\s*\d+\s+(best|top|stocks?|reasons|cryptos?)|should you buy|better buy|"
                       r"is it (a )?buy|here'?s why|what to know|things to know|\bprediction\b.*\b20\d\d\b", re.I)
_TOKEN = re.compile(r"[a-z0-9]+")

_EXTRA_LEX = {
    "dilution": -2.0, "offering": -1.0, "restatement": -2.5, "depeg": -3.0, "depegged": -3.0,
    "rekt": -2.0, "liquidations": -2.0, "unlock": -0.8, "unlocks": -0.8, "adoption": 1.2,
    "listing": 1.0, "listed": 0.6, "accumulate": 1.0, "accumulating": 1.0, "buyback": 1.2,
    "dividend": 0.8, "guidance": 0.0, "stablecoin": 0.0, "bailout": -1.0, "resigns": -1.5,
    "resignation": -1.5, "subpoena": -2.0, "spinoff": 0.3, "stake": 0.0,
}
_EXTRA_PHRASES = {
    ("short", "report"): -2.0, ("short", "seller"): -1.5, ("going", "concern"): -3.0,
    ("stock", "split"): 1.0, ("share", "buyback"): 1.2, ("token", "unlock"): -1.0,
    ("net", "inflows"): 1.5, ("net", "outflows"): -1.5, ("rate", "pause"): 0.8,
}


def extend_lexicon(news_w: dict, news_phrases: dict):
    """In-place: adds terms without overriding anything you already set."""
    for k, v in _EXTRA_LEX.items():
        news_w.setdefault(k, v)
    for k, v in _EXTRA_PHRASES.items():
        news_phrases.setdefault(k, v)


def _src_w(src):
    s = (src or "").lower()
    for keys, w in _SRC_W:
        if any(k in s for k in keys):
            return w
    return 0.85


def _toks(t):
    return {w for w in _TOKEN.findall((t or "").lower()) if len(w) > 2}


def sentiment_detail(sym, is_stocks, symbol_news, headline_sent, n=12):
    """dict(score, used, tops, trend, conf, buzz) or None. Cached 10 min per symbol."""
    def f():
        items = symbol_news(sym, is_stocks, n)
        if not items:
            return None
        now = time.time()
        clusters = []                                   # [(tokens, item, copies)]
        for it in sorted(items, key=lambda r: r.get("_ts") or 0, reverse=True):
            tk = _toks(it.get("Headline"))
            if not tk:
                continue
            for c in clusters:
                if len(tk & c[0]) / max(1, len(tk | c[0])) >= 0.7:
                    c[2] += 1
                    break
            else:
                clusters.append([tk, it, 1])
        rec = [0.0, 0.0]                                # [sum w*s, sum w]  last 12h
        old = [0.0, 0.0]
        tot = wsum = 0.0
        scored, buzz, tops, vals = 0, 0, [], []
        for _, it, copies in clusters:
            ts = it.get("_ts") or 0
            age_h = (now - ts) / 3600 if ts else None
            if age_h is not None and age_h > 240:
                continue
            if age_h is not None and age_h <= 24:
                buzz += copies
            title = it.get("Headline") or ""
            s, k = headline_sent(title)
            if not k:
                continue
            w = (0.3 if age_h is None else max(0.05, 0.5 ** (max(age_h, 0.0) / 24)))
            w *= _src_w(it.get("Source")) * (1 + 0.25 * min(copies - 1, 3))
            if _LISTICLE.search(title):
                w *= 0.3
            tot += s * w
            wsum += w
            scored += 1
            vals.append(s)
            bucket = rec if (age_h is not None and age_h <= 12) else old
            bucket[0] += s * w
            bucket[1] += w
            if len(tops) < 2 and abs(s) >= 1 / 3:
                tops.append(title[:90])
        if not wsum:
            return None
        conf = min(1.0, 0.4 + 0.12 * scored)
        score = conf * tot / wsum
        if len(vals) >= 3 and np.std(vals) > 0.6:       # headlines disagree: damp
            score *= 0.8
        trend = None
        if rec[1] > 0 and old[1] > 0:
            trend = rec[0] / rec[1] - old[0] / old[1]
        return {"score": round(float(np.clip(score, -1, 1)), 3), "used": len(clusters), "tops": tops,
                "trend": None if trend is None else round(float(np.clip(trend, -2, 2)), 2),
                "conf": round(conf, 2), "buzz": buzz}
    return _cached(("sd", sym, bool(is_stocks)), 600, f)


def make_news_sentiment(symbol_news, headline_sent):
    """news_sentiment = sp.make_news_sentiment(symbol_news, _headline_sent)  (same (score, n, tops) shape)."""
    def news_sentiment(sym, is_stocks, n=12):
        d = sentiment_detail(sym, is_stocks, symbol_news, headline_sent, n)
        return None if not d else (d["score"], d["used"], d["tops"])
    return news_sentiment


def sent_label(d):
    if not d:
        return "n/a"
    s, tr = d["score"], d.get("trend")
    ic = "🟢" if s > 0.15 else "🔴" if s < -0.15 else "⚪"
    arrow = "" if tr is None else (" ▲" if tr >= 0.15 else " ▼" if tr <= -0.15 else "")
    return f"{ic} {s:+.2f} ({d['used']}){arrow}"


def attach_sentiment(extra, is_stocks, symbol_news, headline_sent):
    """Adds extra[s]['News'] with the trend arrow and ['Buzz'] (headlines in last 24h, de-duplicated)."""
    for s in extra:
        d = sentiment_detail(s, is_stocks, symbol_news, headline_sent)
        if d:
            extra[s]["News"], extra[s]["_news"] = sent_label(d), d["score"]
            extra[s]["Buzz"] = d["buzz"]
            extra[s]["_newstop"] = " | ".join(d["tops"])
    return extra


def mood_from_feed(ndf, headline_sent):
    """(score -1..1, n) of the whole feed, newest headlines weigh most."""
    if ndf is None or ndf.empty:
        return None
    vals, ws = [], []
    for i, h in enumerate(ndf["Headline"].tolist()[:40]):
        s, k = headline_sent(h)
        if k:
            vals.append(s)
            ws.append(0.93 ** i)
    if not vals:
        return None
    return float(np.average(vals, weights=ws)), len(vals)


# ═════════════════════════════════════════════════════════════════════════════
# 3. FLOATING NEWS DOCK + TICKER   (HTML must stay on one line: Markdown breaks on blank lines)
# ═════════════════════════════════════════════════════════════════════════════
def _cls(s):
    return "pos" if s > 0.15 else "neg" if s < -0.15 else "neu"


def _rows(ndf, headline_sent, n):
    out = []
    if ndf is None or ndf.empty:
        return out
    for r in ndf.head(n).to_dict("records"):
        s, k = headline_sent(r.get("Headline"))
        out.append((r, s if k else 0.0, bool(k)))
    return out


def render_news_dock(st, ndf, headline_sent, side="right", n=14, open_=False, title="Live news"):
    rows = _rows(ndf, headline_sent, n)
    if not rows:
        return
    mood = mood_from_feed(ndf, headline_sent)
    badge = ""
    if mood:
        badge = f'<span class="np-mood {_cls(mood[0])}">{mood[0]:+.2f}</span>'
    items = []
    for r, s, scored in rows:
        url = _safe_url(r.get("Link"))
        tag = "a" if url else "div"
        href = f' href="{_esc(url)}" target="_blank" rel="noopener noreferrer"' if url else ""
        sym = r.get("Symbol") or ""
        items.append(
            f'<{tag} class="np-item"{href}><span class="np-dot {_cls(s) if scored else "none"}"></span>'
            f'<span class="np-txt"><b>{_esc(sym)}</b> {_esc(r.get("Headline"))}'
            f'<small>{_esc(r.get("Source"))} · {_esc(r.get("Age"))}</small></span></{tag}>')
    st.markdown(
        f'<div class="np-dock {"left" if side == "left" else "right"}"><details{" open" if open_ else ""}>'
        f'<summary>📰 {_esc(title)} {badge}<em>{len(rows)}</em></summary>'
        f'<div class="np-body">{"".join(items)}</div></details></div>', unsafe_allow_html=True)


def render_ticker(st, ndf, headline_sent, n=14):
    rows = _rows(ndf, headline_sent, n)
    if not rows:
        return
    seg = "".join(
        f'<span class="tk {_cls(s) if sc else "none"}"><b>{_esc(r.get("Symbol"))}</b> {_esc((r.get("Headline") or "")[:110])}</span>'
        for r, s, sc in rows)
    st.markdown(f'<div class="np-ticker"><div class="np-track">{seg}{seg}</div></div>', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# 4. DESIGN LAYER
# ═════════════════════════════════════════════════════════════════════════════
CSS = """
:root{--np-b:rgba(128,128,128,.28);--np-s:rgba(128,128,128,.10);--np-g:#22c55e;--np-r:#ef4444;--np-y:#f59e0b;--np-bl:#3b82f6}
.hero{background:linear-gradient(115deg,#0f766e 0%,#1d4ed8 55%,#6d28d9 100%);background-size:200% 200%;animation:npflow 18s ease infinite}
@keyframes npflow{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
.stTabs [data-baseweb="tab-list"]{background:var(--np-s);border-radius:12px;padding:4px;gap:4px}
.stTabs [data-baseweb="tab"]{border-radius:9px;padding:6px 12px;font-weight:600}
.stTabs [aria-selected="true"]{background:rgba(59,130,246,.22)}
.stTabs [data-baseweb="tab-highlight"]{display:none}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:6px 0 12px}
.kpi{border:1px solid var(--np-b);background:var(--np-s);border-radius:14px;padding:10px 14px;position:relative;overflow:hidden}
.kpi:before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--np-bl)}
.kpi.g:before{background:var(--np-g)}.kpi.r:before{background:var(--np-r)}.kpi.y:before{background:var(--np-y)}
.kpi small{display:block;opacity:.65;font-size:.74rem;text-transform:uppercase;letter-spacing:.06em}
.kpi b{font-size:1.45rem;font-variant-numeric:tabular-nums}.kpi i{display:block;opacity:.6;font-size:.78rem;font-style:normal}
.card{border:1px solid var(--np-b);background:var(--np-s);border-radius:14px;padding:12px 14px;margin:8px 0}
.card h4{margin:0 0 6px;font-size:1rem}
.bar{height:10px;border-radius:999px;background:linear-gradient(90deg,#ef4444,#f59e0b 50%,#22c55e);position:relative;margin:8px 0 4px}
.bar span{position:absolute;top:-4px;width:4px;height:18px;border-radius:2px;background:#fff;box-shadow:0 0 0 2px rgba(0,0,0,.45)}
.bar.pl{background:rgba(128,128,128,.25)}.bar.pl i{position:absolute;left:0;top:0;bottom:0;border-radius:999px;background:var(--np-bl)}
.row2{display:flex;justify-content:space-between;gap:10px;font-size:.84rem;padding:2px 0}.row2 span:first-child{opacity:.7}
.bd{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.78rem;font-weight:700;border:1px solid var(--np-b)}
.bd.pos{background:rgba(34,197,94,.16);border-color:rgba(34,197,94,.55)}.bd.neg{background:rgba(239,68,68,.16);border-color:rgba(239,68,68,.55)}
.bd.neu{background:rgba(245,158,11,.16);border-color:rgba(245,158,11,.55)}
.np-ticker{overflow:hidden;white-space:nowrap;border:1px solid var(--np-b);background:var(--np-s);border-radius:10px;margin:4px 0 10px;padding:6px 0}
.np-track{display:inline-block;padding-left:100%;animation:nptick 90s linear infinite}
.np-ticker:hover .np-track{animation-play-state:paused}
@keyframes nptick{to{transform:translateX(-50%)}}
.tk{display:inline-block;margin-right:34px;font-size:.84rem}.tk b{opacity:.9}
.tk.pos{color:#22c55e}.tk.neg{color:#ef4444}.tk.neu{color:#f59e0b}.tk.none{opacity:.75}
.np-dock{position:fixed;bottom:16px;z-index:999990;width:min(380px,calc(100vw - 24px))}
.np-dock.right{right:16px}.np-dock.left{left:16px}
.np-dock details{background:rgba(17,24,39,.94);color:#e5e7eb;border:1px solid rgba(148,163,184,.35);border-radius:14px;box-shadow:0 10px 36px rgba(0,0,0,.45);backdrop-filter:blur(8px)}
.np-dock summary{cursor:pointer;list-style:none;padding:10px 14px;font-weight:700;display:flex;align-items:center;gap:8px}
.np-dock summary::-webkit-details-marker{display:none}
.np-dock summary em{margin-left:auto;font-style:normal;font-size:.75rem;background:rgba(59,130,246,.3);border-radius:999px;padding:1px 8px}
.np-mood{font-size:.75rem;padding:1px 8px;border-radius:999px}
.np-mood.pos{background:rgba(34,197,94,.25);color:#86efac}.np-mood.neg{background:rgba(239,68,68,.25);color:#fca5a5}.np-mood.neu{background:rgba(245,158,11,.25);color:#fcd34d}
.np-body{max-height:min(55vh,460px);overflow-y:auto;border-top:1px solid rgba(148,163,184,.25);padding:4px 0}
.np-item{display:flex;gap:9px;padding:8px 14px;text-decoration:none;color:inherit;border-bottom:1px solid rgba(148,163,184,.12)}
a.np-item:hover{background:rgba(59,130,246,.16)}
.np-txt{font-size:.82rem;line-height:1.35}.np-txt small{display:block;opacity:.6;font-size:.72rem;margin-top:2px}
.np-dot{flex:0 0 9px;height:9px;border-radius:50%;margin-top:5px;background:#64748b}
.np-dot.pos{background:#22c55e}.np-dot.neg{background:#ef4444}.np-dot.neu{background:#f59e0b}
@media (max-width:768px){.np-dock{left:8px!important;right:8px!important;bottom:8px;width:auto}.kpi b{font-size:1.2rem}}
@media (prefers-reduced-motion:reduce){.np-track,.hero{animation:none}}
"""


def inject_css(st):
    st.markdown("<style>" + "\n".join(l for l in CSS.splitlines() if l.strip()) + "</style>",
                unsafe_allow_html=True)


def kpi_strip(st, items):
    """items = [(label, value, sub, kind)], kind in '', 'g', 'r', 'y'."""
    cells = "".join(f'<div class="kpi {_esc(k)}"><small>{_esc(a)}</small><b>{_esc(b)}</b><i>{_esc(c)}</i></div>'
                    for a, b, c, k in items)
    st.markdown(f'<div class="kpis">{cells}</div>', unsafe_allow_html=True)


def mood_card(st, mood, label="News mood"):
    if not mood:
        return
    s, n = mood
    pos = float(np.clip((s + 1) / 2, 0, 1)) * 100
    txt = "bullish" if s > 0.15 else "bearish" if s < -0.15 else "mixed"
    st.markdown(f'<div class="card"><h4>{_esc(label)}: <span class="bd {_cls(s)}">{txt} {s:+.2f}</span></h4>'
                f'<div class="bar"><span style="left:calc({pos:.0f}% - 2px)"></span></div>'
                f'<div class="row2"><span>bearish</span><span>{n} scored headlines</span><span>bullish</span></div></div>',
                unsafe_allow_html=True)


def outlook_panel(st, o, long):
    """Card for the trade planner: st.markdown, no widgets (safe inside columns)."""
    if not o:
        st.caption("Outlook needs >= 180 bars on this timeframe.")
        return
    side = "long" if long else "short"
    kind = "pos" if (o["conf"] >= .15 and o["edge"] >= .06) else "neg" if (o["conf"] >= .15 and o["edge"] <= -.06) else "neu"
    h = o["hurst"]
    hl = "n/a" if h is None else f"{h:.2f} ({'trending' if h > .55 else 'mean-reverting' if h < .45 else 'random-like'})"
    hit = "n/a" if o["hit"] is None else f"{o['hit'] * 100:.0f}% over {o['n_chk']} checks"
    sk = "n/a" if o["skill"] is None else f"{o['skill'] * 100:+.0f}% vs base rate"
    st.markdown(
        f'<div class="card"><h4>🔮 Outlook · next {o["horizon"]} bars <span class="bd {kind}">{o["long_p"] * 100:.0f}% {side}</span></h4>'
        f'<div class="bar pl"><i style="width:{o["long_p"] * 100:.0f}%"></i></div>'
        f'<div class="row2"><span>Base rate ({side})</span><span>{o["base_dir"] * 100:.0f}%</span></div>'
        f'<div class="row2"><span>Expected move</span><span>{o["exp_pct"]:+.2f}% (10–90%: {o["q10_pct"]:+.1f} / {o["q90_pct"]:+.1f}%)</span></div>'
        f'<div class="row2"><span>Analogs used</span><span>{o["n"]}</span></div>'
        f'<div class="row2"><span>Self-check hit rate</span><span>{hit}</span></div>'
        f'<div class="row2"><span>Brier skill</span><span>{sk}</span></div>'
        f'<div class="row2"><span>Persistence (Hurst)</span><span>{hl}</span></div>'
        f'<div class="row2"><span>Trust in score</span><span>{o["conf"] * 100:.0f}%</span></div>'
        f'<small style="opacity:.6">Analog forecast from this symbol\'s own history, shrunk to its base rate. '
        f'Trust 0% = the method has shown no skill here, so the conviction score ignores it.</small></div>',
        unsafe_allow_html=True)
