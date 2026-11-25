"""Shared helpers for the ext/ extension scripts.

Rebuilds the paper's design matrix from sba7a_clean.csv using the same steps as
03_models.py, then checks it against the frozen model_data.pkl. Everything in
ext/ goes through here so no phase can quietly drift from the paper's features.

Read-only with respect to output/ and scripts 01 to 16.
"""
from pathlib import Path
import json
import pickle
import platform
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "output"
SEED = 42

# ---------- feature definitions, copied from 03_models.py ----------
NUMERIC_ALL = ["log_loan_amt", "guar_share", "rate", "term", "jobs"]
NUMERIC = ["log_loan_amt", "guar_share", "rate", "jobs"]      # term drops out, it leaks
BINARY = ["variable_rate", "corporation", "collateral", "revolver", "franchise"]
CATEGORY = ["business_age", "industry", "division", "processing"]

AGE_MAP = {
    "Startup, Loan Funds will Open Business": "startup",
    "New, Less than 1 Year old":              "young",
    "New Business or 2 years or less":        "young",
    "Existing, 5 or more years":              "established",
    "Less than 5 years old but at least 4":   "established",
    "Less than 4 years old but at least 3":   "established",
    "Less than 3 years old but at least 2":   "established",
    "Existing or more than 2 years old":      "established",
    "Change of Ownership":                    "established",
}

DIVISIONS = {
    "New England":        "CT ME MA NH RI VT",
    "Middle Atlantic":    "NJ NY PA",
    "East North Central": "IL IN MI OH WI",
    "West North Central": "IA KS MN MO NE ND SD",
    "South Atlantic":     "DE DC FL GA MD NC SC VA WV",
    "East South Central": "AL KY MS TN",
    "West South Central": "AR LA OK TX",
    "Mountain":           "AZ CO ID MT NV NM UT WY",
    "Pacific":            "AK CA HI OR WA",
}
STATE_TO_DIV = {st: div for div, states in DIVISIONS.items() for st in states.split()}


def fix_high(X):
    """The paper's high-regime separation fix (05_optionB.py)."""
    X = X.copy()
    X["processing_other"] = X["processing_other"] + X["processing_Working Capital CAPLine"]
    return X.drop(columns=["processing_Working Capital CAPLine", "business_age_unanswered"])


def build_frame():
    """Replay 03_models.py chunks 2a to 2c. Returns (X_with_high_rate, y, meta)."""
    df = pd.read_csv(ROOT / "sba7a_clean.csv", low_memory=False)
    df = df[df["regime"].isin(["low", "high"])].copy()

    df["regime_robust"] = df["regime"]
    df.loc[df["approval_year"].isin([2009, 2020, 2021]), "regime_robust"] = "other"

    def num(col):
        return pd.to_numeric(df[col].astype(str).str.replace(r"[$,]", "", regex=True),
                             errors="coerce")

    df["log_loan_amt"] = np.log(num("grossapproval"))
    df["guar_share"] = num("sbaguaranteedapproval") / num("grossapproval")
    df["rate"] = num("initialinterestrate")
    df["term"] = num("terminmonths")
    df["jobs"] = num("jobssupported")

    def yes(col, value="Y"):
        return (df[col].astype(str).str.strip().str.upper() == value).astype(int)

    df["variable_rate"] = (df["rate_type"] == "variable").astype(int)
    df["corporation"] = yes("businesstype", "CORPORATION")
    df["collateral"] = yes("collateralind")
    df["revolver"] = yes("revolverstatus")
    df["franchise"] = df["franchisecode"].notna().astype(int)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=NUMERIC_ALL)
    bad = (df["rate"] < 3.25) | (df["term"] <= 0)
    df = df[~bad].copy()
    for col in ["jobs", "term"]:
        df[col] = df[col].clip(upper=df[col].quantile(0.99))

    df["business_age"] = df["businessage"].str.strip().map(AGE_MAP).fillna("unanswered")
    df["industry"] = df["naicscode"].astype(str).str[:2]
    df["division"] = df["projectstate"].map(STATE_TO_DIV).fillna("other")
    df["processing"] = df["processingmethod"].astype(str).str.strip()

    for col in ["industry", "processing"]:
        shares = df[col].value_counts(normalize=True)
        rare = shares[shares < 0.005].index
        df.loc[df[col].isin(rare), col] = "other"

    X = pd.get_dummies(df[NUMERIC + BINARY + CATEGORY], columns=CATEGORY,
                       drop_first=True, dtype=int)
    y = df["default_3yr"]
    X["high_rate"] = (df["regime"] == "high").astype(int)

    meta = df[["regime", "regime_robust", "approval_year", "approvaldate",
               "bankfdicnumber", "bankname", "projectstate",
               "grossapproval", "grosschargeoffamount", "chargeoffdate",
               "loanstatus", "term", "jobs", "naicscode", "processingmethod",
               "businessage", "full_window"]].copy()
    return X, y, meta


def split(X, y, meta, seed=SEED):
    """The paper's 70/30 stratified split, with seed swappable for phase 2."""
    strata = meta["regime"] + "_" + y.astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=strata)
    return X_train, X_test, y_train, y_test


def option_b_sets(X_train, y_train, X_test, y_test, meta, seed=SEED):
    """Per-regime size-matched train sets and full regime test sets (05_optionB.py)."""
    reg_tr = meta.loc[X_train.index, "regime"]
    reg_te = meta.loc[X_test.index, "regime"]
    hi, lo = (reg_tr == "high").values, (reg_tr == "low").values
    n_high = int(hi.sum())

    Xtr_hi = fix_high(X_train[hi].drop(columns="high_rate"))
    ytr_hi = y_train[hi]

    Xlo_all = X_train[lo].drop(columns="high_rate")
    ylo_all = y_train[lo]
    Xtr_lo, _, ytr_lo, _ = train_test_split(
        Xlo_all, ylo_all, train_size=n_high, stratify=ylo_all, random_state=seed)

    te_hi, te_lo = (reg_te == "high").values, (reg_te == "low").values
    return {
        "high": (Xtr_hi, ytr_hi,
                 fix_high(X_test[te_hi].drop(columns="high_rate")), y_test[te_hi]),
        "low": (Xtr_lo, ytr_lo,
                X_test[te_lo].drop(columns="high_rate"), y_test[te_lo]),
    }


def verify_against_frozen(X, y, meta, verbose=True):
    """Assert the rebuilt seed-42 split equals the frozen model_data.pkl."""
    with open(ROOT / "model_data.pkl", "rb") as f:
        d = pickle.load(f)
    X_train, X_test, y_train, y_test = split(X, y, meta, SEED)

    checks = []
    checks.append(("train index", X_train.index.equals(d["X_train"].index)))
    checks.append(("test index", X_test.index.equals(d["X_test"].index)))
    checks.append(("train columns", list(X_train.columns) == list(d["X_train"].columns)))
    checks.append(("test columns", list(X_test.columns) == list(d["X_test"].columns)))
    checks.append(("train values", np.array_equal(
        X_train.to_numpy(dtype="float32"), d["X_train"].to_numpy(dtype="float32"))))
    checks.append(("test values", np.array_equal(
        X_test.to_numpy(dtype="float32"), d["X_test"].to_numpy(dtype="float32"))))
    checks.append(("y train", np.array_equal(y_train.to_numpy(), d["y_train"].to_numpy())))
    checks.append(("y test", np.array_equal(y_test.to_numpy(), d["y_test"].to_numpy())))
    checks.append(("regime train", np.array_equal(
        meta.loc[X_train.index, "regime"].to_numpy(),
        d["regime_train"]["regime"].to_numpy())))

    if verbose:
        for name, ok in checks:
            print(f"  rebuild check {name:15s} {'OK' if ok else 'MISMATCH'}")
    bad = [n for n, ok in checks if not ok]
    if bad:
        raise AssertionError(f"rebuilt design matrix does not match model_data.pkl: {bad}")
    return X_train, X_test, y_train, y_test


# ---------- metrics ----------
def auc_rank(y, p):
    """AUC the Mann-Whitney way, as an independent check on roc_auc_score."""
    y = np.asarray(y)
    r = rankdata(np.asarray(p, dtype=float))
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_checked(y, p, tol=1e-10):
    """roc_auc_score, asserted against the rank formula."""
    from sklearn.metrics import roc_auc_score
    a = roc_auc_score(y, p)
    b = auc_rank(y, p)
    if abs(a - b) > tol:
        raise AssertionError(f"AUC disagreement: sklearn {a!r} vs rank {b!r}")
    return a


# ---------- bootstrap ----------
def boot_indices(n_by_regime, B=1000, seed=SEED, order=("high", "low")):
    """Bootstrap row indices drawn in the same order 07_tuned.py draws them.

    07_tuned.py loops draws on the outside and regimes (high then low) on the
    inside off one default_rng(seed). Replaying that order gives literally the
    paper's draws, so new edges are comparable to the frozen CIs.
    """
    rng = np.random.default_rng(seed)
    out = {k: [] for k in order}
    for _ in range(B):
        for k in order:
            n = n_by_regime[k]
            out[k].append(rng.integers(0, n, n))
    return {k: np.asarray(v) for k, v in out.items()}


def pct_ci(arr, lo=2.5, hi=97.5):
    a = np.asarray(arr, dtype=float)
    return float(np.percentile(a, lo)), float(np.percentile(a, hi))


# ---------- provenance ----------
def env_info():
    import sklearn, statsmodels, scipy, xgboost
    try:
        import shap
        shap_v = shap.__version__
    except Exception:
        shap_v = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "build": platform.architecture()[0],
        "processor": platform.processor(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "statsmodels": statsmodels.__version__,
        "scipy": scipy.__version__,
        "xgboost": xgboost.__version__,
        "shap": shap_v,
    }


def write_env(name="env.json"):
    OUT.mkdir(parents=True, exist_ok=True)
    info = env_info()
    with open(OUT / name, "w") as f:
        json.dump(info, f, indent=2)
    return info


def tuned_params():
    with open(ROOT / "output" / "tuned_params.json") as f:
        tp = json.load(f)
    rf_leaf = tp["rf_leaf"]
    xgb_par = {k: dict(max_depth=v["depth"], learning_rate=v["lr"], n_estimators=v["trees"])
               for k, v in tp["xgb"].items()}
    return rf_leaf, xgb_par


# ---------- fair matched sampling (PREREG addendum 2) ----------
HIGH_FIX_COLS = ["processing_Working Capital CAPLine", "business_age_unanswered"]


def common_spec(X):
    """One feature specification for both regimes.

    The paper applies fix_high only to the high regime, so high runs 47 columns
    and low runs 49. For a fair high-versus-low comparison both regimes must be
    the same specification, so the same merge/drop is applied to whichever
    regime still has those columns.
    """
    X = X.copy()
    if HIGH_FIX_COLS[0] in X.columns:
        X["processing_other"] = X["processing_other"] + X[HIGH_FIX_COLS[0]]
        X = X.drop(columns=[HIGH_FIX_COLS[0]])
    if HIGH_FIX_COLS[1] in X.columns:
        X = X.drop(columns=[HIGH_FIX_COLS[1]])
    return X


def matched_draw(y_pool, n_loans, n_defaults, seed):
    """Row positions for a draw with exactly n_loans rows and n_defaults events.

    Sampling is without replacement inside each class, so the draw has the
    requested loan count, event count and therefore base rate. Used to make the
    two regimes' train (and test) sets identical in size and in event count.
    """
    y = np.asarray(y_pool)
    pos1 = np.flatnonzero(y == 1)
    pos0 = np.flatnonzero(y == 0)
    n0 = n_loans - n_defaults
    if len(pos1) < n_defaults:
        raise ValueError(f"pool has {len(pos1)} defaults, need {n_defaults}")
    if len(pos0) < n0:
        raise ValueError(f"pool has {len(pos0)} non-defaults, need {n0}")
    rng = np.random.default_rng(seed)
    take1 = rng.choice(pos1, size=n_defaults, replace=False)
    take0 = rng.choice(pos0, size=n0, replace=False)
    out = np.concatenate([take1, take0])
    out.sort()
    return out


def matched_subset(X, y, n_loans, n_defaults, seed):
    pos = matched_draw(y, n_loans, n_defaults, seed)
    return X.iloc[pos], y.iloc[pos]
