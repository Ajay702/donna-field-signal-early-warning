"""Weekly spike detection per (signal, region) series, after Noufaily et al. (2013).

For every series and every week t0:

1. Baseline data: all earlier weeks except the most recent ``guard`` weeks (so an outbreak that started a few
   weeks ago does not raise its own baseline).
2. Model: quasi-Poisson GLM  log E[y_t] = log(exposure_t) + a + b*t + c*sin(2 pi t/52) + d*cos(2 pi t/52).
   The trend is kept only if it is significant (Wald p < 0.05) and does not predict above the highest rate seen,
   as in Farrington/Noufaily.
3. Past outbreaks: weeks with standardised Anscombe residual above 2.58 are down-weighted by 1/residual^2 and the
   model is refitted, so last spring's surge does not become this spring's normal.
4. Sparse series (fewer than ``sparse_mean`` counts a week): the seasonal shape is fitted on the signal summed over
   regions, and the region's level is an empirical-Bayes (gamma-Poisson) estimate shrunk towards the other regions.
   Its posterior uncertainty widens the predictive distribution instead of firing on 0 -> 2.
5. Predictive distribution: negative binomial with mean mu and variance phi*mu + mu^2*Var(eta) (overdispersion
   plus estimation uncertainty). The p-value is P(Y >= y_t0).
6. Across all series in a week: Benjamini-Hochberg q-values. An alert is q <= alpha and y >= min_count.
"""
import math
from dataclasses import dataclass, asdict

from . import glm

YEAR = 52.18


@dataclass
class Config:
    guard: int = 4
    history: int = 104
    alpha: float = 0.10
    min_count: int = 3
    exposure: bool = True
    seasonal: bool = True
    trend: bool = True
    reweight: bool = True
    pool_sparse: bool = True
    sparse_mean: float = 1.0
    phi_conf: float = 0.8
    windows: int = 2
    season_window: int = 3

    def as_dict(self):
        return asdict(self)


def _x(t, cfg, with_trend, t0):
    row = [1.0]
    if with_trend:
        row.append(t / 52.0)
    if cfg.seasonal:
        a = 2 * math.pi * t / YEAR
        row += [math.sin(a), math.cos(a)]
        if cfg.season_window:
            # Noufaily-style seasonal factor: is week t in the same calendar window as t0 in an earlier year?
            # Catches sharp recurring peaks (a December product) that one sine/cosine pair smooths away.
            d = (t - t0) % YEAR
            row.append(1.0 if min(d, YEAR - d) <= cfg.season_window + 0.5 else 0.0)
    return row


def _chi2_quantile(q, df):
    """Wilson-Hilferty approximation to the chi-square quantile."""
    z = _norm_quantile(q)
    a = 2.0 / (9 * df)
    return max(1e-6, df * (1 - a + z * math.sqrt(a)) ** 3)


def _norm_quantile(q):
    """Inverse standard normal CDF (Acklam's rational approximation, |error| < 1.2e-9)."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    if q < 0.02425:
        r = math.sqrt(-2 * math.log(q))
        return (((((c[0] * r + c[1]) * r + c[2]) * r + c[3]) * r + c[4]) * r + c[5]) / \
               ((((d[0] * r + d[1]) * r + d[2]) * r + d[3]) * r + 1)
    if q > 1 - 0.02425:
        return -_norm_quantile(1 - q)
    r = q - 0.5
    t = r * r
    return (((((a[0] * t + a[1]) * t + a[2]) * t + a[3]) * t + a[4]) * t + a[5]) * r / \
           (((((b[0] * t + b[1]) * t + b[2]) * t + b[3]) * t + b[4]) * t + 1)


def _weights(fit, y):
    """Noufaily reweighting: residual s > 2.58 -> weight proportional to s^-2; weights sum to n."""
    s = glm.anscombe_residuals(fit, y)
    raw = [1.0 / (r * r) if r > 2.58 else 1.0 for r in s]
    g = len(raw) / sum(raw)
    return [g * w for w in raw]


def _fit_baseline(ts, y, off, cfg, t0):
    """Fit the reweighted quasi-Poisson baseline on training weeks ts. Returns (fit, with_trend)."""
    max_rate = max((yi / math.exp(o) for yi, o in zip(y, off)), default=0.0)
    for with_trend in ([True, False] if cfg.trend else [False]):
        X = [_x(t, cfg, with_trend, t0) for t in ts]
        if len(ts) <= len(X[0]) + 2:
            continue
        try:
            f = glm.poisson_irls(X, y, off)
            if cfg.reweight:
                w = _weights(f, y)
                phi0 = f.phi
                f = glm.poisson_irls(X, y, off, w=w, beta0=f.beta)
                # The weighted fit gives the mean. Its dispersion would be biased low, because down-weighting the
                # largest residuals also trims the heavy tail that overdispersion lives in; keep the unweighted one.
                f.phi = max(f.phi, phi0)
        except (ValueError, OverflowError, ZeroDivisionError):
            continue
        if cfg.phi_conf:
            # Use an upper confidence limit for the dispersion, not the point estimate: with ~100 baseline weeks the
            # estimate is noisy, and an underestimate makes the far tail (where alerts live) far too light.
            df = max(1, len(ts) - len(X[0]))
            f.phi = max(1.0, f.phi) * df / _chi2_quantile(1 - cfg.phi_conf, df)
        if with_trend:
            se = math.sqrt(max(f.phi * f.cov_unscaled[1][1], 1e-12))
            z = abs(f.beta[1]) / se
            pval = math.erfc(z / math.sqrt(2))
            last = ts[-1] + cfg.guard + 1
            pred_rate = math.exp(max(-30.0, min(30.0, f.predict_eta(_x(last, cfg, True, t0), 0.0))))
            if pval >= 0.05 or pred_rate > max_rate * 1.0:
                continue
        return f, with_trend
    return None, False


def _predict(f, with_trend, t0, off0, cfg):
    x0 = _x(t0, cfg, with_trend, t0)
    eta = f.predict_eta(x0, off0)
    mu = math.exp(min(eta, 30.0))
    var = f.phi * mu + mu * mu * f.var_eta(x0)
    return mu, var


def detect_signal(sid, counts, exposure, eval_weeks, cfg):
    """counts: {region: [weekly counts]}; exposure: {region: [weekly exposure]}.
    Returns {region: {t0: (y, mu, var, p, method)}} for each eval week."""
    regions = list(counts)
    out = {r: {} for r in regions}
    for t0 in eval_weeks:
        end = t0 - cfg.guard
        start = max(0, end - cfg.history)
        ts_all = list(range(start, end))
        per_region = {}
        for r in regions:
            ts = [t for t in ts_all if exposure[r][t] > 0]
            y = [counts[r][t] for t in ts]
            off = [math.log(exposure[r][t]) if cfg.exposure else 0.0 for t in ts]
            per_region[r] = (ts, y, off)
        dense = {r: (sum(v[1]) / max(1, len(v[1])) >= cfg.sparse_mean) or not cfg.pool_sparse
                 for r, v in per_region.items()}
        pooled = None
        if not all(dense.values()):
            ts = [t for t in ts_all if sum(exposure[r][t] for r in regions) > 0]
            y = [sum(counts[r][t] for r in regions) for t in ts]
            off = [math.log(sum(exposure[r][t] for r in regions)) if cfg.exposure else 0.0 for t in ts]
            pooled = _fit_baseline(ts, y, off, cfg, t0) if sum(y) > 0 else (None, False)
            pooled = (pooled, ts)
        # empirical-Bayes prior over region levels relative to the pooled shape
        eb = None
        if pooled and pooled[0][0] is not None:
            (pf, ptr), pts = pooled
            Ys, Es = {}, {}
            for r in regions:
                ts, y, off = per_region[r]
                E = sum(math.exp(max(-30.0, min(30.0, pf.predict_eta(_x(t, cfg, ptr, t0), o)))) for t, o in zip(ts, off))
                Ys[r], Es[r] = sum(y), max(E, 1e-6)
            mbar = sum(Ys.values()) / sum(Es.values())
            ms = [Ys[r] / Es[r] for r in regions]
            s2 = sum((m - mbar) ** 2 for m in ms) / max(1, len(ms) - 1)
            noise = mbar * sum(1 / Es[r] for r in regions) / len(regions)
            tau2 = max(0.05 * mbar * mbar, s2 - noise, 1e-6)
            a, b = mbar * mbar / tau2, mbar / tau2
            eb = (a, b, Ys, Es)
        for r in regions:
            y0, e0 = counts[r][t0], exposure[r][t0]
            if e0 <= 0:
                continue
            off0 = math.log(e0) if cfg.exposure else 0.0
            ts, y, off = per_region[r]
            pred = None  # week -> (mu, phi, rel) with variance phi*mu + mu^2*rel
            if dense[r] and sum(y) > 0:
                f, tr = _fit_baseline(ts, y, off, cfg, t0)
                if f is not None:
                    def pred(t, f=f, tr=tr, r=r):
                        x = _x(t, cfg, tr, t0)
                        o = math.log(exposure[r][t]) if cfg.exposure else 0.0
                        return math.exp(min(30.0, f.predict_eta(x, o))), f.phi, f.var_eta(x) / f.phi * f.phi
                    method = "glm"
            if pred is None and eb is not None:
                (pf, ptr), _ = pooled
                a, b, Ys, Es = eb
                ap, bp = a + Ys[r], b + Es[r]

                def pred(t, pf=pf, ptr=ptr, ap=ap, bp=bp, r=r):
                    o = math.log(exposure[r][t]) if cfg.exposure else 0.0
                    return math.exp(min(30.0, pf.predict_eta(_x(t, cfg, ptr, t0), o))) * ap / bp, pf.phi, 1.0 / ap
                method = "pooled"
            if pred is None:  # no data at all: a flat rate with a weak prior
                tot_e = sum(math.exp(o) for o in off) or 1.0
                rate, n0 = (sum(y) + 0.5) / (tot_e + 1.0), sum(y) + 0.5

                def pred(t, rate=rate, n0=n0, r=r):
                    return rate * (exposure[r][t] if cfg.exposure else 1.0), 1.0, 1.0 / n0
                method = "flat"
            mu, phi, rel = pred(t0)
            var = phi * mu + mu * mu * rel
            p = glm.upper_tail(y0, mu, var) if y0 > mu else 1.0
            # Multi-week windows: an outbreak spread over a few weeks is clearer in a sum. Bonferroni over the
            # window lengths keeps the combined p-value valid.
            ps = [p]
            Y, M, PH, RL = y0, mu, phi, rel
            for k in range(1, cfg.windows):
                tk = t0 - k
                if exposure[r][tk] <= 0:
                    break
                mk, phk, rlk = pred(tk)
                Y, M, PH, RL = Y + counts[r][tk], M + mk, max(PH, phk), max(RL, rlk)
                ps.append(glm.upper_tail(Y, M, PH * M + M * M * RL) if Y > M else 1.0)
            p = min(1.0, cfg.windows * min(ps)) if cfg.windows > 1 else p
            out[r][t0] = (y0, mu, var, p, method)
    return out


def _job(args):
    return args[0], detect_signal(*args)


def run(series, exposure, signal_ids, regions, eval_weeks, cfg, workers=None):
    """series: {(sid, region): counts}. Returns {(sid, region): {t0: (y, mu, var, p, method)}}."""
    jobs = [(s, {r: series[(s, r)] for r in regions}, exposure, list(eval_weeks), cfg) for s in signal_ids]
    if workers == 1:
        results = map(_job, jobs)
        pool = None
    else:
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(workers)
        results = pool.imap_unordered(_job, jobs)
    out = {}
    for sid, res in results:
        for r, weeks in res.items():
            out[(sid, r)] = weeks
    if pool:
        pool.close()
        pool.join()
    return out


def alerts_from(pred, eval_weeks, alpha, min_count):
    """BH across all series each week. Returns {(sid, region, t0): q} for alerting series-weeks, plus all q."""
    alerts, qvals = {}, {}
    keys = sorted(pred)
    for t0 in eval_weeks:
        ks = [k for k in keys if t0 in pred[k]]
        ps = [pred[k][t0][3] for k in ks]
        qs = glm.benjamini_hochberg(ps)
        for k, q in zip(ks, qs):
            qvals[(k[0], k[1], t0)] = q
            y, mu = pred[k][t0][0], pred[k][t0][1]
            if q <= alpha and y >= min_count and y > mu:
                alerts[(k[0], k[1], t0)] = q
    return alerts, qvals
