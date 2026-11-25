"""Memory-light Probit average marginal effects (same math as statsmodels get_margeff(at='overall', dummy=True)).
statsmodels' version needs more than 7 GB of RAM on the 312k-row pooled Probit in 03_models.py; this one needs ~1 GB.
Continuous x: mean(phi(xb)) * b_j.  0/1 x: mean(Phi(xb | x_j=1) - Phi(xb | x_j=0)).  SEs via the delta method."""
import numpy as np
import pandas as pd
from scipy.stats import norm

def ame_frame(res, exog, dummy=True):
    X = np.asarray(exog, dtype=float)
    names = list(exog.columns)
    b = np.asarray(res.params, dtype=float)
    V = np.asarray(res.cov_params(), dtype=float)
    n = len(X)
    xb = X @ b
    pdf = norm.pdf(xb)
    rows = {}
    for j, name in enumerate(names):
        if name == "const":
            continue
        col = X[:, j]
        if dummy and set(np.unique(col)) <= {0.0, 1.0}:
            xb1, xb0 = xb + (1 - col) * b[j], xb - col * b[j]
            me = (norm.cdf(xb1) - norm.cdf(xb0)).mean()
            p1, p0 = norm.pdf(xb1), norm.pdf(xb0)
            g = (p1[:, None] * X).mean(0) - (p0[:, None] * X).mean(0)
            g[j] = p1.mean()                # d/db_j of Phi(xb1) uses x_j = 1; of Phi(xb0) uses x_j = 0
        else:
            me = pdf.mean() * b[j]
            g = -b[j] * ((xb * pdf)[:, None] * X).mean(0)
            g[j] += pdf.mean()
        se = float(np.sqrt(g @ V @ g))
        z = me / se
        rows[name] = {"dy/dx": me, "Std. Err.": se, "z": z, "Pr(>|z|)": 2 * norm.sf(abs(z))}
    return pd.DataFrame(rows).T
