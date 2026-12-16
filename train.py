"""Reproduce the reference notebook, audit it, and train the models the API serves.

    python train.py                      # uses data/e03_dataset.csv.gz
    python train.py --source full.csv    # rebuild the E-03 subset from the reference CSV first

Writes models/*.joblib and models/artifacts.json. Nothing in the app is hard-coded:
every metric shown on screen is read from artifacts.json.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, TimeSeriesSplit, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from core import thermal as th

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "e03_dataset.csv.gz"
OUT = ROOT / "models"

REPORTED = {  # printed outputs saved in the reference notebook
    "mlr": {"r2": 0.9995, "rmse": 0.0009, "mae": 0.0006},
    "svr_ref": {"r2": 0.9825, "rmse": 0.0055, "mae": 0.0040},
    "pcr": {"r2": 0.9547, "rmse": 0.0088, "mae": None},
}
GRID = {"svr__C": [0.3, 1, 3, 10], "svr__gamma": [0.001, 0.003, 0.01, 0.03], "svr__epsilon": [0.002, 0.005, 0.01]}


def build_subset(source: str) -> None:
    df = pd.read_csv(source)
    keep = ["Crude_API", "Crude_Chlorides", "Crude_TAN", "Time_hr"] + [c for c in df.columns if c.startswith("E03_")]
    df[keep].to_csv(DATA, index=False, compression={"method": "gzip", "mtime": 0})


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    df.columns = df.columns.str.strip().str.lower()
    df = th.add_features(df)
    df["hepr"] = th.hepr_heat_balance(df)
    return df


def make(name: str) -> object:
    if name == "mlr":
        return LinearRegression()
    if name == "svr_ref":
        return Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf", C=10.0, epsilon=0.01))])
    if name == "pcr":  # keeps enough components for 95 % variance, chosen on the training fold only
        return Pipeline([("scaler", StandardScaler()), ("pca", PCA(n_components=0.95, svd_solver="full")),
                         ("linreg", LinearRegression())])
    raise ValueError(name)


def metrics(y, p) -> dict:
    return {"r2": float(r2_score(y, p)), "rmse": float(mean_squared_error(y, p) ** 0.5),
            "mae": float(mean_absolute_error(y, p)), "bias": float(np.mean(p - y)),
            "max_error": float(np.max(np.abs(p - y))), "n": int(len(y))}


def block_bootstrap_r2(y, p, block=25, n=1000, seed=0):
    """95 % interval for R2, resampling 250-hour blocks because neighbouring records are correlated."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    starts = np.arange(0, len(y) - block + 1)
    k = int(np.ceil(len(y) / block))
    vals = []
    for _ in range(n):
        idx = (rng.choice(starts, k)[:, None] + np.arange(block)).ravel()[:len(y)]
        vals.append(r2_score(y[idx], p[idx]))
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def permutation(model, feats, raw: pd.DataFrame, y, repeats=10, seed=0) -> list[dict]:
    """Shuffle one *measurement* at a time, then rebuild the derived features.

    Shuffling delta_t on its own would create records where the temperature rise
    disagrees with the two temperatures it is computed from.
    """
    rng = np.random.default_rng(seed)
    base = mean_squared_error(y, model.predict(th.add_features(raw)[feats])) ** 0.5
    rows = []
    for col in th.RAW_INPUTS:
        used = col in feats or (col == T_OUT_ and "delta_t" in feats)
        if not used:
            continue
        inc = []
        for _ in range(repeats):
            shuffled = raw.copy()
            shuffled[col] = rng.permutation(shuffled[col].to_numpy())
            inc.append(mean_squared_error(y, model.predict(th.add_features(shuffled)[feats])) ** 0.5 - base)
        rows.append({"feature": col, "increase_rmse": float(np.mean(inc)), "std": float(np.std(inc))})
    return sorted(rows, key=lambda r: -r["increase_rmse"])


T_OUT_ = th.T_OUT


def trend_stats(full: pd.DataFrame) -> dict:
    res = {}
    ua = full["hepr"] * th.DESIGN_DUTY_W / th.lmtd_counter(full)
    for key, series in {"hepr": full["hepr"], "ua": ua, "resistance": 1 / ua}.items():
        g = series.groupby(full["time_hr"] // 720)
        m = g.mean()[g.count() >= 360]
        yrs = m.index.to_numpy() * 720 / 8760
        fit = stats.linregress(yrs, m.to_numpy())
        ci = stats.t.ppf(0.975, len(m) - 2) * fit.stderr
        res[key] = {"slope_per_year": float(fit.slope), "ci95": float(ci), "p_value": float(fit.pvalue),
                    "intercept": float(fit.intercept), "mean": float(series.mean()), "months": int(len(m)),
                    "month_min": float(m.min()), "month_max": float(m.max()),
                    "lag1_monthly": float(np.corrcoef(m[:-1], m[1:])[0, 1]), "std_hourly": float(series.std())}
    h = full["hepr"].to_numpy()
    res["autocorrelation"] = [{"lag_hr": lag, "r": float(np.corrcoef(h[:-lag], h[lag:])[0, 1])}
                              for lag in (1, 5, 10, 24, 48, 100)]
    below = (full["hepr"] < 0.95).astype(int)
    res["share_below_095"] = float(below.mean())
    res["longest_run_below_095_hr"] = int(below.groupby((below != below.shift()).cumsum()).sum().max())
    res["years"] = float(full["time_hr"].max() / 8760)
    res["cross_share"] = float((full[th.T_OUT] > full[th.S_OUT]).mean())
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source")
    args = ap.parse_args()
    if args.source:
        build_subset(args.source)
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    full = load()
    df = full.iloc[::10].reset_index(drop=True)  # every 10 h, as in the reference project
    y = df["hepr"]
    n, cut = len(df), int(0.8 * len(df))
    print(f"{len(full)} hourly records, {n} used for modelling")

    # 1. Reproduce the notebook: random 80/20 split, seed 42, plus 5-fold CV
    tr, te = train_test_split(np.arange(n), test_size=0.2, random_state=42)
    Xr = df[th.REFERENCE_FEATURES]
    repro = {}
    for m in ("mlr", "svr_ref", "pcr"):
        mod = make(m).fit(Xr.iloc[tr], y.iloc[tr])
        cv = cross_validate(make(m), Xr, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")["test_score"]
        repro[m] = {"reported": REPORTED[m], "reproduced": metrics(y.iloc[te], mod.predict(Xr.iloc[te])),
                    "cv_r2_mean": float(cv.mean()), "cv_r2_std": float(cv.std())}
        print("reproduced", m, round(repro[m]["reproduced"]["r2"], 4))

    # 2. Honest protocol: train on the first 80 % of the run, test on the last 20 %
    train, test = df.iloc[:cut], df.iloc[cut:]
    ytr, yte = y.iloc[:cut], y.iloc[cut:]
    tscv = TimeSeriesSplit(n_splits=5, gap=24)  # 240 h gap, beyond the autocorrelation length
    evaluation, importance, diagnostics, tuning = {}, {}, {}, {}
    for basis, spec in th.BASES.items():
        feats = spec["features"]
        Xtr, Xte = train[feats], test[feats]
        grid = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf"))]), GRID,
                            cv=tscv, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(Xtr, ytr)
        best = {k.split("__")[1]: v for k, v in grid.best_params_.items()}
        tuning[basis] = {"best": best, "cv_rmse": float(-grid.best_score_), "candidates": len(grid.cv_results_["params"])}
        evaluation[basis], importance[basis], diagnostics[basis] = {}, {}, {}
        for m in ("mlr", "svr", "pcr", "svr_ref"):
            proto = clone(grid.best_estimator_) if m == "svr" else make(m)
            cv = cross_validate(proto, Xtr, ytr, cv=tscv, scoring=("r2", "neg_root_mean_squared_error"))
            mod = clone(proto).fit(Xtr, ytr)
            ptr, pte = mod.predict(Xtr), mod.predict(Xte)
            rnd = clone(proto).fit(df[feats].iloc[tr], y.iloc[tr])
            resid = pte - yte.to_numpy()
            e = {"train": metrics(ytr, ptr), "test": metrics(yte, pte),
                 "random_split": metrics(y.iloc[te], rnd.predict(df[feats].iloc[te])),
                 "cv_r2_mean": float(cv["test_r2"].mean()), "cv_r2_std": float(cv["test_r2"].std()),
                 "cv_rmse_mean": float(-cv["test_neg_root_mean_squared_error"].mean()),
                 "r2_ci95": block_bootstrap_r2(yte, pte),
                 "band90": float(np.quantile(np.abs(resid), 0.90)),
                 "resid_std": float(resid.std(ddof=1)),
                 "resid_skew": float(stats.skew(resid)),
                 "slope_resid_vs_actual": float(stats.linregress(yte, resid).slope)}
            if m == "pcr":
                e["n_components"] = int(mod.named_steps["pca"].n_components_)
            if m.startswith("svr"):
                sv = mod.named_steps["svr"]
                e["params"] = {"C": sv.C, "epsilon": sv.epsilon, "gamma": float(sv._gamma)}
                e["n_support"] = int(sv.n_support_[0])
            evaluation[basis][m] = e
            importance[basis][m] = permutation(mod, feats, test[th.RAW_INPUTS].reset_index(drop=True), yte.to_numpy())
            joblib.dump(mod, OUT / f"{basis}__{m}.joblib", compress=3)
            print(f"{basis:11s}{m:8s} test R2 {e['test']['r2']:.4f} RMSE {e['test']['rmse']:.5f} | cv {e['cv_r2_mean']:.4f}"
                  f" | random {e['random_split']['r2']:.4f}  [{time.time() - t0:.0f}s]", flush=True)

    # 3. Mechanistic benchmark: one fitted constant (UA), counter-current e-NTU
    ua = minimize_scalar(lambda u: np.mean((th.entu_hepr(train, u) - ytr) ** 2), bounds=(1e5, 4e5), method="bounded").x
    physics = {"ua_w_per_k": float(ua), "test": metrics(yte, th.entu_hepr(test, ua)),
               "shell_balance": metrics(yte, th.shell_duty_w(test) / th.DESIGN_DUTY_W)}

    # 4. Applicability domain (Mahalanobis distance on the training period)
    domain = {}
    for basis, spec in th.BASES.items():
        feats = [f for f in spec["features"] if f not in ("time_hr", "time_days", "delta_t", "shell_delta_t", th.CP_TUBE)]
        X = train[feats].to_numpy()
        mu, ic = X.mean(0), np.linalg.inv(np.cov(X.T))
        d = np.sqrt(np.einsum("ij,jk,ik->i", X - mu, ic, X - mu))
        domain[basis] = {"features": feats, "mean": mu.tolist(), "inv_cov": ic.tolist(), "p99": float(np.quantile(d, 0.99))}

    # Model choice is made on training-period cross-validation, never on the test score
    default_basis = "controlled"
    chosen = max(("mlr", "svr", "pcr"), key=lambda m: evaluation[default_basis][m]["cv_r2_mean"])
    art = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "numpy": np.__version__},
        "records": {"hourly": len(full), "modelling": n, "train": cut, "test": n - cut,
                    "test_start_hr": int(test["time_hr"].iloc[0])},
        "selected": {"basis": default_basis, "model": chosen},
        "hepr_train": {"mean": float(ytr.mean()), "std": float(ytr.std())},
        "reproduction": repro, "evaluation": evaluation, "tuning": tuning, "importance": importance,
        "physics": physics, "domain": domain, "trend": trend_stats(full),
    }
    (OUT / "artifacts.json").write_text(json.dumps(art, indent=1))
    print("selected", art["selected"], "| physics R2", round(physics["test"]["r2"], 4), f"| {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
