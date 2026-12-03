"""forecast_pro.py - expected price + measured accuracy, from closes only (numpy/pandas).

Model: ridge regression of the H-day forward log-return (in units of EWMA vol * sqrt(H)) on
5/20/60-day momentum and distance from EMA50. Accuracy is MEASURED with an expanding-window
walk-forward test (labels only used after they are known). The forecast is then shrunk by its
own out-of-sample correlation (IC): no proven edge -> expected price = random walk."""
import numpy as np
import pandas as pd

_LB = (5, 20, 60)


def _features(c):
    lc = np.log(c)
    lr = np.r_[0.0, np.diff(lc)]
    sig = np.sqrt(pd.Series(lr ** 2).ewm(alpha=0.06, adjust=False).mean().values)
    sig = np.maximum(sig, 1e-6)
    X = np.zeros((len(c), 4))
    for j, k in enumerate(_LB):
        X[k:, j] = (lc[k:] - lc[:-k]) / (sig[k:] * np.sqrt(k))
    ema = pd.Series(c).ewm(span=50, adjust=False).mean().values
    X[:, 3] = (lc - np.log(ema)) / (sig * np.sqrt(20))
    return np.clip(X, -4, 4), sig, lc


def _ridge(X, y, lam):
    xm, ym = X.mean(0), y.mean()
    Xc = X - xm
    b = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return b, xm, ym


def _pred(X, m):
    b, xm, ym = m
    return (X - xm) @ b + ym


def forecast(closes, H=10, step=5, lam=60.0):
    """Returns a dict or None (not enough history)."""
    if closes is None:
        return None
    c = np.asarray([x for x in closes if x is not None], dtype=float)
    c = c[np.isfinite(c) & (c > 0)]
    n = len(c)
    if n < 200 + H:
        return None
    X, sig, lc = _features(c)
    s_h = sig * np.sqrt(H)
    y = np.full(n, np.nan)
    y[:n - H] = (lc[H:] - lc[:n - H]) / s_h[:n - H]
    t0 = min(250, max(150, n // 2))
    last = n - 1 - H                                   # last bar whose label is known today
    P = np.full(n, np.nan)
    for t in range(t0, last + 1, step):
        tr = np.arange(60, t - H + 1)                  # labels realised by bar t
        if len(tr) < 60:
            continue
        m = _ridge(X[tr], y[tr], lam)
        hi = min(t + step, last + 1)
        P[t:hi] = _pred(X[t:hi], m)
    ok = np.isfinite(P) & np.isfinite(y)
    n_oos = int(ok.sum())
    if n_oos < 60:
        return None
    p, yy, ss = P[ok], y[ok], s_h[ok]
    ic = float(np.corrcoef(p, yy)[0, 1]) if p.std() > 0 and yy.std() > 0 else 0.0
    up = float((yy > 0).mean())
    dir_acc = float((np.sign(p) == np.sign(yy)).mean())
    base = max(up, 1 - up)                             # accuracy of always guessing the majority side
    w = float(np.clip(3 * ic, 0, 1)) if n_oos >= 100 else 0.0
    resid = yy - w * p
    h = len(resid) // 2
    cov = float("nan")
    if len(resid) >= 80:
        q10, q90 = np.percentile(resid[:h], [10, 90])
        cov = float(((resid[h:] >= q10) & (resid[h:] <= q90)).mean())
    mae_m, mae_n = float(np.mean(np.abs(resid) * ss)), float(np.mean(np.abs(yy) * ss))
    skill = 1 - mae_m / mae_n if mae_n > 0 else 0.0

    m_full = _ridge(X[np.arange(60, n - H)], y[np.arange(60, n - H)], lam)
    z_now = float(_pred(X[-1:], m_full)[0])
    s_now = float(s_h[-1])
    mu = w * z_now * s_now
    px = float(c[-1])
    q10, q50, q90 = np.percentile(resid, [10, 50, 90])
    exp_price = px * float(np.mean(np.exp(mu + resid * s_now)))
    if n_oos < 100:
        verdict = "⚪ too little history"
    elif ic >= 0.08 and skill > 0.02:
        verdict = "🟢 useful edge"
    elif ic >= 0.03 and skill > 0:
        verdict = "🟡 weak edge"
    else:
        verdict = "⚪ ≈ random walk"
    return {"horizon": int(H), "price": px, "exp_price": exp_price, "exp_ret": (exp_price / px - 1) * 100,
            "median": px * float(np.exp(mu + q50 * s_now)),
            "lo": px * float(np.exp(mu + q10 * s_now)), "hi": px * float(np.exp(mu + q90 * s_now)),
            "p_up": float(np.mean(w * z_now + resid > 0)), "ic": ic, "dir_acc": dir_acc, "base_acc": base,
            "cov": cov, "skill": float(skill), "w": w, "n_oos": n_oos, "verdict": verdict}
