"""forecast_pro.py v2 - expected price + measured accuracy, from daily closes only (numpy/pandas).

POOLED mode (recommended): one ridge model trained on ALL scanned symbols (tens of thousands of samples
instead of ~500 per symbol). Time-split honestly: train on older bars, test on the last `hold` bars, refit on
everything afterwards. Its out-of-sample IC / hit rate / interval coverage / error-vs-baseline are what the app
shows. Shrinkage: forecast = market drift + w * (model - market drift), w = clip(3*IC, 0, 1). No proven edge
-> w = 0 -> every stock gets the market-wide drift (not its own past winners). Ranges come from the pooled
out-of-sample residuals, scaled by each symbol's current EWMA volatility.

SINGLE mode (fallback when too few symbols are cached): per-symbol walk-forward, same shrinkage."""
import numpy as np
import pandas as pd

_LB = (5, 20, 60, 120)
_W = 120                      # warm-up bars for the features


def _clean(closes):
    if closes is None:
        return None
    c = np.asarray([x for x in closes if x is not None], dtype=float)
    return c[np.isfinite(c) & (c > 0)]


def _features(c):
    n = len(c)
    lc = np.log(c)
    lr = np.r_[0.0, np.diff(lc)]
    sig = np.maximum(np.sqrt(pd.Series(lr ** 2).ewm(alpha=0.06, adjust=False).mean().values), 1e-6)
    X = np.zeros((n, 7))
    for j, k in enumerate(_LB):                                   # vol-normalised momentum / reversal
        X[k:, j] = (lc[k:] - lc[:-k]) / (sig[k:] * np.sqrt(k))
    ema = pd.Series(c).ewm(span=50, adjust=False).mean().values
    X[:, 4] = (lc - np.log(ema)) / (sig * np.sqrt(20))            # stretch from EMA50
    hi = pd.Series(lc).rolling(120, min_periods=20).max().values
    X[:, 5] = (lc - hi) / (sig * np.sqrt(20))                     # distance from 120-bar high
    med = pd.Series(sig).rolling(120, min_periods=20).median().values
    X[:, 6] = np.log(sig / np.maximum(med, 1e-6))                 # volatility regime
    return np.clip(np.nan_to_num(X), -4, 4), sig, lc


def _labels(lc, sig, H):
    n = len(lc)
    s_h = sig * np.sqrt(H)
    y = np.full(n, np.nan)
    y[:n - H] = (lc[H:] - lc[:n - H]) / s_h[:n - H]
    return np.clip(y, -4, 4), s_h


def _ridge(X, y, lam):
    xm, ym = X.mean(0), float(y.mean())
    Xc = X - xm
    b = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return b, xm, ym


def _pred(X, m):
    b, xm, ym = m
    return (X - xm) @ b + ym


def _metrics(p, y, ss, ym, ofs=None, half=None):
    """Out-of-sample accuracy of the shrunk forecast vs the 'market drift only' baseline."""
    ic = float(np.corrcoef(p, y)[0, 1]) if p.std() > 0 and y.std() > 0 else 0.0
    up = float((y > 0).mean())
    w = float(np.clip(3 * ic, 0, 1)) if len(y) >= 300 else 0.0
    pred = ym + w * (p - ym)
    resid = y - pred
    mae_m, mae_n = float(np.mean(np.abs(resid) * ss)), float(np.mean(np.abs(y - ym) * ss))
    cov = float("nan")
    if ofs is not None and half is not None:
        a, b = ofs <= half, ofs > half
        if a.sum() >= 40 and b.sum() >= 40:
            q10, q90 = np.percentile(resid[a] - resid[a].mean(), [10, 90])
            rb = resid[b] - resid[a].mean()
            cov = float(((rb >= q10) & (rb <= q90)).mean())
    return {"ic": ic, "dir_acc": float((np.sign(p) == np.sign(y)).mean()), "base_acc": max(up, 1 - up), "w": w,
            "skill": float(1 - mae_m / mae_n) if mae_n > 0 else 0.0, "cov": cov, "resid": resid}


def _verdict(ic, skill, n, pooled):
    lo_ic, hi_ic = (0.02, 0.05) if pooled else (0.03, 0.08)
    if n < (300 if pooled else 100):
        return "⚪ too little history"
    if ic >= hi_ic and skill > 0.01:
        return "🟢 useful edge"
    if ic >= lo_ic and skill > 0:
        return "🟡 weak edge"
    return "⚪ ≈ random walk"


def build_pool(closes_map, H=10, hold=120, step=3, lam=300.0, min_n=260):
    """closes_map: {symbol: [closes]} -> pooled model dict, or None if there is too little data."""
    Xtr, ytr, Xte, yte, ste, ofe = [], [], [], [], [], []
    n_sym = 0
    for s, cl in closes_map.items():
        c = _clean(cl)
        if c is None or len(c) < min_n:
            continue
        X, sig, lc = _features(c)
        y, s_h = _labels(lc, sig, H)
        last = len(c) - 1 - H
        cut = last - hold
        idx = np.arange(_W, last + 1, step)
        tr, te = idx[idx <= cut - H], idx[idx > cut]
        if len(tr) < 10 or len(te) < 10:
            continue
        n_sym += 1
        Xtr.append(X[tr]); ytr.append(y[tr])
        Xte.append(X[te]); yte.append(y[te]); ste.append(s_h[te]); ofe.append(te - cut)
    if n_sym < 30:
        return None
    Xtr, ytr, Xte, yte = np.vstack(Xtr), np.concatenate(ytr), np.vstack(Xte), np.concatenate(yte)
    ste, ofe = np.concatenate(ste), np.concatenate(ofe)
    if len(ytr) < 500 or len(yte) < 200:
        return None
    m = _ridge(Xtr, ytr, lam)
    p = _pred(Xte, m)
    mt = _metrics(p, yte, ste, m[2], ofe, hold / 2)
    m_full = _ridge(np.vstack([Xtr, Xte]), np.concatenate([ytr, yte]), lam)
    res = mt["resid"] - mt["resid"].mean()
    rng = np.random.default_rng(0)
    if len(res) > 4000:
        res = rng.choice(res, 4000, replace=False)
    return {"m": m_full, "ym": float(m_full[2]), "H": int(H), "n_oos": int(len(yte)), "n_sym": n_sym, "res": res,
            **{k: mt[k] for k in ("ic", "dir_acc", "base_acc", "w", "skill", "cov")}}


def _from_pool(c, H, pool):
    X, sig, lc = _features(c)
    z = float(_pred(X[-1:], pool["m"])[0])
    pred = pool["ym"] + pool["w"] * (z - pool["ym"])
    res, px, s_now = pool["res"], float(c[-1]), float(sig[-1] * np.sqrt(H))
    mu = pred * s_now
    q10, q50, q90 = np.percentile(res, [10, 50, 90])
    exp_price = px * float(np.mean(np.exp(mu + res * s_now)))
    return {"horizon": int(H), "price": px, "exp_price": exp_price, "exp_ret": (exp_price / px - 1) * 100,
            "median": px * float(np.exp(mu + q50 * s_now)),
            "lo": px * float(np.exp(mu + q10 * s_now)), "hi": px * float(np.exp(mu + q90 * s_now)),
            "p_up": float(np.mean(pred + res > 0)), "ic": pool["ic"], "dir_acc": pool["dir_acc"],
            "base_acc": pool["base_acc"], "cov": pool["cov"], "skill": pool["skill"], "w": pool["w"],
            "n_oos": pool["n_oos"], "n_sym": pool["n_sym"], "mode": "pooled",
            "verdict": _verdict(pool["ic"], pool["skill"], pool["n_oos"], True)}


def forecast(closes, H=10, step=5, lam=60.0, pool=None, sym=None):
    """Dict or None. Uses the pooled model when given (and built for the same H), else per-symbol walk-forward."""
    c = _clean(closes)
    if c is None:
        return None
    if pool is not None and pool.get("H") == H and len(c) >= _W + 5:
        return _from_pool(c, H, pool)
    n = len(c)
    if n < 200 + H:
        return None
    X, sig, lc = _features(c)
    y, s_h = _labels(lc, sig, H)
    t0 = min(250, max(170, n // 2))
    last = n - 1 - H
    P = np.full(n, np.nan)
    for t in range(t0, last + 1, step):
        tr = np.arange(_W, t - H + 1)
        if len(tr) < 60:
            continue
        m = _ridge(X[tr], y[tr], lam)
        hi = min(t + step, last + 1)
        P[t:hi] = _pred(X[t:hi], m)
    ok = np.isfinite(P) & np.isfinite(y)
    n_oos = int(ok.sum())
    if n_oos < 60:
        return None
    ofs = np.arange(n)[ok] - t0
    m_full = _ridge(X[_W:n - H], y[_W:n - H], lam)
    mt = _metrics(P[ok], y[ok], s_h[ok], m_full[2], ofs, ofs.max() / 2)
    res = mt["resid"] - mt["resid"].mean()
    z = float(_pred(X[-1:], m_full)[0])
    pred = m_full[2] + mt["w"] * (z - m_full[2])
    px, s_now = float(c[-1]), float(s_h[-1])
    mu = pred * s_now
    q10, q50, q90 = np.percentile(res, [10, 50, 90])
    exp_price = px * float(np.mean(np.exp(mu + res * s_now)))
    return {"horizon": int(H), "price": px, "exp_price": exp_price, "exp_ret": (exp_price / px - 1) * 100,
            "median": px * float(np.exp(mu + q50 * s_now)),
            "lo": px * float(np.exp(mu + q10 * s_now)), "hi": px * float(np.exp(mu + q90 * s_now)),
            "p_up": float(np.mean(pred + res > 0)), "ic": mt["ic"], "dir_acc": mt["dir_acc"],
            "base_acc": mt["base_acc"], "cov": mt["cov"], "skill": mt["skill"], "w": mt["w"],
            "n_oos": n_oos, "n_sym": 1, "mode": "single",
            "verdict": _verdict(mt["ic"], mt["skill"], n_oos, False)}
