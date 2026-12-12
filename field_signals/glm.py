"""Small numerical core: weighted Poisson GLM with offset (IRLS), quasi-Poisson dispersion, Anscombe residuals and
negative-binomial upper-tail probabilities. Pure Python; designs have at most 4 columns."""
import math


def solve(A, b):
    """Solve A x = b for a small dense symmetric system (Gaussian elimination with partial pivoting)."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            raise ValueError("singular")
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                if f:
                    for k in range(c, n + 1):
                        M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] for i in range(n)]


def inverse(A):
    n = len(A)
    cols = [solve(A, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]


class Fit:
    __slots__ = ("beta", "cov_unscaled", "mu", "phi", "converged", "X", "offset")

    def predict_eta(self, x, offset):
        return sum(b * v for b, v in zip(self.beta, x)) + offset

    def var_eta(self, x):
        """Variance of the linear predictor at x (scaled by dispersion)."""
        C = self.cov_unscaled
        p = len(x)
        return self.phi * sum(x[i] * C[i][j] * x[j] for i in range(p) for j in range(p))


def poisson_irls(X, y, offset, w=None, beta0=None, max_iter=30, tol=1e-7):
    """Fit log E[y] = X beta + offset with prior weights w. Returns a Fit."""
    n, p = len(y), len(X[0])
    w = w or [1.0] * n
    if beta0 is None:
        rate = (sum(wi * yi for wi, yi in zip(w, y)) + 0.1) / sum(wi * math.exp(o) for wi, o in zip(w, offset))
        beta = [math.log(rate)] + [0.0] * (p - 1)
    else:
        beta = beta0[:]
    converged = False
    for _ in range(max_iter):
        XtWX = [[0.0] * p for _ in range(p)]
        XtWz = [0.0] * p
        for i in range(n):
            xi = X[i]
            eta = offset[i]
            for j in range(p):
                eta += beta[j] * xi[j]
            eta = max(-20.0, min(eta, 30.0))
            mu = math.exp(eta)
            wi = w[i] * mu
            z = eta - offset[i] + (y[i] - mu) / mu
            for a in range(p):
                wa = wi * xi[a]
                XtWz[a] += wa * z
                row = XtWX[a]
                for b in range(a + 1):
                    row[b] += wa * xi[b]
        for a in range(p):
            for b in range(a + 1, p):
                XtWX[a][b] = XtWX[b][a]
        for a in range(p):
            XtWX[a][a] += 1e-8
        new = solve(XtWX, XtWz)
        delta = max(abs(u - v) for u, v in zip(new, beta))
        beta = new
        if delta < tol:
            converged = True
            break
    f = Fit()
    f.beta, f.converged, f.X, f.offset = beta, converged, X, offset
    f.mu = [math.exp(max(-20.0, min(30.0, sum(beta[j] * X[i][j] for j in range(p)) + offset[i]))) for i in range(n)]
    # unscaled covariance (X'WX)^-1 at the solution
    XtWX = [[0.0] * p for _ in range(p)]
    for i in range(n):
        wi = w[i] * f.mu[i]
        for a in range(p):
            for b in range(p):
                XtWX[a][b] += wi * X[i][a] * X[i][b]
    for a in range(p):
        XtWX[a][a] += 1e-8
    f.cov_unscaled = inverse(XtWX)
    dof = max(1, sum(1 for wi in w if wi > 0) - p)
    pearson = sum(wi * (yi - mi) ** 2 / mi for wi, yi, mi in zip(w, y, f.mu) if mi > 0)
    f.phi = max(1.0, pearson / dof)
    return f


def anscombe_residuals(fit, y, w=None):
    """Standardised Anscombe residuals for a quasi-Poisson fit (as used by Farrington and Noufaily)."""
    n, p = len(y), len(fit.beta)
    w = w or [1.0] * n
    C = fit.cov_unscaled
    out = []
    for i in range(n):
        x, mu = fit.X[i], fit.mu[i]
        h = w[i] * mu * sum(x[a] * C[a][b] * x[b] for a in range(p) for b in range(p))
        h = min(h, 0.99)
        r = 1.5 * (y[i] ** (2 / 3) - mu ** (2 / 3)) / (mu ** (1 / 6) * math.sqrt(fit.phi * (1 - h)))
        out.append(r)
    return out


def nb_logpmf(k, mean, size):
    return (math.lgamma(k + size) - math.lgamma(size) - math.lgamma(k + 1)
            + size * math.log(size / (size + mean)) + k * math.log(mean / (size + mean)))


def poisson_logpmf(k, mean):
    return k * math.log(mean) - mean - math.lgamma(k + 1)


def upper_tail(y, mean, var):
    """P(Y >= y) for a count with the given mean and variance: Poisson if var <= mean, else negative binomial."""
    if y <= 0:
        return 1.0
    mean = max(mean, 1e-9)
    if var <= mean * 1.0001:
        logpmf = lambda k: poisson_logpmf(k, mean)
    else:
        size = mean * mean / (var - mean)
        logpmf = lambda k: nb_logpmf(k, mean, size)
    # P(Y >= y) = 1 - P(Y < y): a bounded sum of y terms. Double precision resolves tails down to ~1e-15;
    # below that the pmf at y is a tight enough lower bound for ranking alerts.
    lower = sum(math.exp(logpmf(k)) for k in range(y))
    return min(1.0, max(1.0 - lower, math.exp(logpmf(y))))


def nb_quantile(q, mean, var):
    """Smallest k with P(Y <= k) >= q (for the expected band in charts)."""
    mean = max(mean, 1e-9)
    if var <= mean * 1.0001:
        logpmf = lambda k: poisson_logpmf(k, mean)
    else:
        size = mean * mean / (var - mean)
        logpmf = lambda k: nb_logpmf(k, mean, size)
    c, k = 0.0, 0
    while k < 100000:
        c += math.exp(logpmf(k))
        if c >= q:
            return k
        k += 1
    return k


def benjamini_hochberg(pvals):
    """q-values (BH adjusted p-values) in the input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [1.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, pvals[i] * m / rank)
        q[i] = min(1.0, running)
    return q
