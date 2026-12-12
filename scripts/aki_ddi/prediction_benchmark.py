"""Prediction benchmark: the Part 1 transformer against classical models, same patients and split.

    python scripts/aki_ddi/prediction_benchmark.py                    # kidney failure
    python scripts/aki_ddi/prediction_benchmark.py --outcome nonrecovery

The transformer's predictions are those encode_phi.py stored for every patient (phi.npz,
p_full: the full, unmasked model), and its 70/10/20 train/validation/test split is reused
from train_transformer.py (split.npy), so every model is trained on the same patients and
scored on the same test set. The baselines use the engineered covariates of the AIPW analyses
(run_ddi_analysis.build_covariates, every drug class included): logistic regression, a
linear SVM and gradient boosting.

As in the AMIA paper, each model's decision threshold is the F1-maximizing point on the
validation precision-recall curve; on the test set this reports AUROC, PR-AUC, precision,
recall, F1, the threshold, and the Brier score (probabilistic models only: an SVM's scores
are not probabilities). Writes paper_outputs/tables/prediction_benchmark_<outcome>.csv.

Calibration. The transformer is trained with a focal loss, which pushes its probabilities up, so
its raw Brier score is not comparable with the baselines'. Each model is therefore also
recalibrated by Platt scaling fitted on the validation set (a logistic regression of the outcome
on the logit of the score; on the raw score for the SVM) and scored on the test set:
brier_platt, the no-skill reference brier_noskill = prevalence x (1 - prevalence), the scaled
Brier 1 - brier_platt / brier_noskill, and the calibration intercept and slope (0 and 1 when
calibrated) before and after recalibration. Platt scaling is monotone, so AUROC, PR-AUC and the
threshold metrics are unchanged by it. prediction_calibration_<outcome>.csv holds the
reliability-diagram points (deciles of predicted risk: patients, events, mean predicted risk,
observed rate), with any bin of fewer than --min_cell events or non-events suppressed.

Uncertainty. AUROC and PR-AUC get percentile bootstrap intervals over the test patients
(--n_boot resamples, the same resamples for every model), and each baseline's AUROC difference
from the transformer gets a paired interval from them.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

TRANSFORMER = "Transformer (Part 1)"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ddi_analysis import _log, build_covariates  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))


def threshold_on(y, s) -> float:
    prec, rec, thr = precision_recall_curve(y, s)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)[:-1]
    return float(thr[int(np.argmax(f1))])


def score(name, y_va, s_va, y_te, s_te, probabilistic: bool) -> dict:
    thr = threshold_on(y_va, s_va)
    pred = s_te >= thr
    tp = int((pred & (y_te == 1)).sum())
    prec = tp / max(int(pred.sum()), 1)
    rec = tp / max(int(y_te.sum()), 1)
    return {"model": name, "n_test": int(len(y_te)), "events_test": int(y_te.sum()),
            "auroc": float(roc_auc_score(y_te, s_te)), "pr_auc": float(average_precision_score(y_te, s_te)),
            "precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "threshold": thr, "brier": float(np.mean((s_te - y_te) ** 2)) if probabilistic else np.nan}


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _fit_logistic(x: np.ndarray, y: np.ndarray) -> LogisticRegression:
    # C large = effectively unpenalized, on every scikit-learn version
    return LogisticRegression(C=1e6, max_iter=2000).fit(x.reshape(-1, 1), y)


def platt(y_va, s_va, s_te, probabilistic: bool) -> np.ndarray:
    """Platt scaling fitted on the validation set, applied to the test scores."""
    f = _logit if probabilistic else (lambda s: np.asarray(s, float))
    return _fit_logistic(f(s_va), y_va).predict_proba(f(s_te).reshape(-1, 1))[:, 1]


def calibration(y, p) -> tuple[float, float]:
    """Calibration intercept (calibration-in-the-large: the logistic intercept with logit(p) as an
    offset) and slope (the coefficient of logit(p) in a logistic regression of the outcome)."""
    lp, a = _logit(p), 0.0
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(a + lp)))
        step = float((y - mu).sum() / max((mu * (1 - mu)).sum(), 1e-12))
        a += step
        if abs(step) < 1e-10:
            break
    return a, float(_fit_logistic(lp, y).coef_[0, 0])


def reliability(name: str, scores: str, y, p, bins: int, min_cell: int) -> list[dict]:
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for k in range(len(edges) - 1):
        m = b == k
        n, ev = int(m.sum()), int(y[m].sum())
        small = min(ev, n - ev) < min_cell
        rows.append({"model": name, "scores": scores, "bin": k + 1, "n": n,
                     "events": np.nan if small else ev, "mean_predicted": float(p[m].mean()),
                     "observed_rate": np.nan if small else ev / n})
    return rows


def bootstrap(y, scores: dict[str, np.ndarray], n_boot: int, seed: int) -> dict[str, dict[str, np.ndarray]]:
    """AUROC and PR-AUC of every model on the same bootstrap resamples of the test patients."""
    rng = np.random.default_rng(seed)
    out = {k: {"auroc": np.empty(n_boot), "pr_auc": np.empty(n_boot)} for k in scores}
    for b in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        yb = y[i]
        if yb.min() == yb.max():   # a resample without events: draw again
            i = rng.integers(0, len(y), len(y))
            yb = y[i]
        for k, s in scores.items():
            out[k]["auroc"][b] = roc_auc_score(yb, s[i])
            out[k]["pr_auc"][b] = average_precision_score(yb, s[i])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outcome", default="kidney_failure")
    ap.add_argument("--cohort", type=Path, default=OUT_DIR / "aki_ddi_cohort.parquet")
    ap.add_argument("--groups", type=Path, default=OUT_DIR / "aki_ddi_ingredient_groups.json")
    ap.add_argument("--transformer", type=Path, default=OUT_DIR / "transformer")
    ap.add_argument("--tables", type=Path, default=OUT_DIR / "paper_outputs/tables")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip", nargs="*", default=[], choices=["logistic", "svm", "gbm"])
    ap.add_argument("--n_boot", type=int, default=1000, help="Bootstrap resamples for the AUROC/PR-AUC intervals")
    ap.add_argument("--bins", type=int, default=10, help="Reliability-diagram bins (quantiles of predicted risk)")
    ap.add_argument("--min_cell", type=int, default=11, help="Suppress reliability bins with fewer events or non-events")
    ap.add_argument("--with_severity", action="store_true",
                    help="Also adjust for the index AKI's KDIGO stage and creatinine ratio (days 0-7); "
                         "off by default since 2026-11-26, as they come after the exposure")
    args = ap.parse_args()
    if args.with_severity:
        import run_ddi_analysis
        run_ddi_analysis.ADJUST_FOR_SEVERITY = True

    run = args.transformer / args.outcome
    cohort = pd.read_parquet(args.cohort)
    split = np.load(run / "split.npy")
    # encode_phi.py stores patient_id as an object array; this is the pipeline's own file.
    phi = np.load(run / "phi.npz", allow_pickle=True)
    if len(split) != len(cohort) or not (phi["patient_id"] == cohort["patient_id"].astype(str).to_numpy()).all():
        raise SystemExit("split.npy / phi.npz do not match this cohort — re-run 06_train_transformer.slurm")
    y = cohort[f"y_{args.outcome}"].to_numpy().astype(int)
    tr, va, te = (np.flatnonzero(split == k) for k in (0, 1, 2))
    _log(f"{args.outcome}: train {len(tr):,}, validation {len(va):,}, test {len(te):,} "
         f"({100 * y[te].mean():.2f}% events in test)")

    rows = [score(TRANSFORMER, y[va], phi["p_full"][va], y[te], phi["p_full"][te], True)]
    raw = {TRANSFORMER: (phi["p_full"][va], phi["p_full"][te], True)}

    groups = sorted(g for g in json.loads(args.groups.read_text()) if f"exp_{g}" in cohort.columns)
    keep = np.sort(np.concatenate([tr, va, te]))
    x_all, names = build_covariates(cohort.iloc[keep].reset_index(drop=True), groups, exclude=set(), outcome=args.outcome)
    pos = {i: j for j, i in enumerate(keep)}
    xs = {k: x_all[[pos[i] for i in idx]] for k, idx in (("tr", tr), ("va", va), ("te", te))}
    _log(f"baselines on {len(names)} engineered covariates")
    models = {
        "logistic": ("Logistic regression", True, make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))),
        "svm": ("Linear SVM", False, make_pipeline(StandardScaler(), LinearSVC(C=1.0, class_weight="balanced",
                                                                               dual=False, max_iter=5000))),
        "gbm": ("Gradient boosting", True, HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                                                          random_state=args.seed)),
    }
    for key, (label, probabilistic, model) in models.items():
        if key in args.skip:
            continue
        t0 = time.time()
        model.fit(xs["tr"], y[tr])
        f = (lambda m, x: m.predict_proba(x)[:, 1]) if probabilistic else (lambda m, x: m.decision_function(x))
        s_va, s_te = f(model, xs["va"]), f(model, xs["te"])
        rows.append(score(label, y[va], s_va, y[te], s_te, probabilistic))
        raw[label] = (s_va, s_te, probabilistic)
        _log(f"  {label}: test AUROC {rows[-1]['auroc']:.3f}, PR-AUC {rows[-1]['pr_auc']:.3f}, "
             f"F1 {rows[-1]['f1']:.3f} ({(time.time() - t0) / 60:.1f} min)")

    y_te, prev = y[te], float(y[te].mean())
    _log(f"calibration and {args.n_boot} bootstrap resamples ...")
    boot = bootstrap(y_te, {k: v[1] for k, v in raw.items()}, args.n_boot, args.seed)
    rel: list[dict] = []
    for row in rows:
        s_va, s_te, probabilistic = raw[row["model"]]
        cal = platt(y[va], s_va, s_te, probabilistic)
        row["brier_platt"] = float(np.mean((cal - y_te) ** 2))
        row["brier_noskill"] = prev * (1 - prev)
        row["scaled_brier_platt"] = 1 - row["brier_platt"] / row["brier_noskill"]
        if probabilistic:
            row["cal_intercept"], row["cal_slope"] = calibration(y_te, s_te)
            rel += reliability(row["model"], "raw", y_te, np.asarray(s_te, float), args.bins, args.min_cell)
        row["cal_intercept_platt"], row["cal_slope_platt"] = calibration(y_te, cal)
        rel += reliability(row["model"], "platt", y_te, cal, args.bins, args.min_cell)
        for m in ("auroc", "pr_auc"):
            row[f"{m}_lo"], row[f"{m}_hi"] = (float(v) for v in np.percentile(boot[row["model"]][m], [2.5, 97.5]))
        d = boot[row["model"]]["auroc"] - boot[TRANSFORMER]["auroc"]
        row["auroc_diff_vs_transformer"] = row["auroc"] - rows[0]["auroc"]
        row["auroc_diff_lo"], row["auroc_diff_hi"] = (float(v) for v in np.percentile(d, [2.5, 97.5]))
        row["n_boot"] = args.n_boot

    df = pd.DataFrame(rows)
    out = args.tables / f"prediction_benchmark_{args.outcome}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    rel_out = args.tables / f"prediction_calibration_{args.outcome}.csv"
    pd.DataFrame(rel).to_csv(rel_out, index=False)
    print(f"\nPREDICTION — {args.outcome} (test set; threshold = F1-maximizing point on validation)")
    with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
        print(df[["model", "n_test", "events_test", "auroc", "pr_auc", "precision", "recall", "f1",
                  "threshold", "brier"]].to_string(index=False))
        print(f"\nINTERVALS ({args.n_boot} bootstrap resamples of the test set) AND CALIBRATION "
              "(Platt scaling fitted on validation)")
        print(df[["model", "auroc", "auroc_lo", "auroc_hi", "pr_auc", "pr_auc_lo", "pr_auc_hi",
                  "auroc_diff_vs_transformer", "auroc_diff_lo", "auroc_diff_hi"]].to_string(index=False))
        print()
        print(df[["model", "brier", "brier_platt", "brier_noskill", "scaled_brier_platt", "cal_intercept",
                  "cal_slope", "cal_intercept_platt", "cal_slope_platt"]].to_string(index=False))
    print(f"\nwrote {out}\nwrote {rel_out}")


if __name__ == "__main__":
    main()
