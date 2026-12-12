"""How well each treatment-effect method's two models predict: the outcome model and the
propensity (treatment) model, from cross-fitted predictions.

A doubly robust estimate is only as good as these two models, so their held-out quality is
the treatment-effect analogue of a prediction benchmark:

  outcome model     factual prediction q[i, arm_i] against the observed outcome (measured
                    patients only, for renal recovery): AUROC, PR-AUC, Brier, and precision,
                    recall and F1 at the F1-maximizing threshold
  propensity model  e[i, :] against the arm received: AUROC (macro one-vs-rest for the four
                    arms of a pair) and Brier (summed over arms)
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def outcome_metrics(y, arm, q, r=None) -> dict:
    y, arm, q = np.asarray(y, float), np.asarray(arm, int), np.asarray(q, float)
    obs = np.ones(len(y), bool) if r is None else np.asarray(r, bool)
    p, t = q[np.arange(len(y)), arm][obs], y[obs]
    out = {"outcome_n": int(obs.sum()), "outcome_events": int(t.sum())}
    if t.min() == t.max():
        return out
    prec, rec, _ = precision_recall_curve(t, p)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    k = int(np.argmax(f1))
    out.update(outcome_auroc=float(roc_auc_score(t, p)), outcome_pr_auc=float(average_precision_score(t, p)),
               outcome_brier=float(np.mean((p - t) ** 2)), outcome_f1=float(f1[k]),
               outcome_precision=float(prec[k]), outcome_recall=float(rec[k]))
    return out


def propensity_metrics(arm, e) -> dict:
    arm, e = np.asarray(arm, int), np.asarray(e, float)
    k = e.shape[1]
    onehot = np.eye(k)[arm]
    out = {"propensity_brier": float(np.mean(np.sum((e - onehot) ** 2, axis=1)))}
    if len(np.unique(arm)) < k:
        return out
    if k == 2:
        out["propensity_auroc"] = float(roc_auc_score(arm, e[:, 1]))
    else:
        probs = e / e.sum(axis=1, keepdims=True)
        out["propensity_auroc"] = float(roc_auc_score(arm, probs, multi_class="ovr", average="macro"))
    return out


def nuisance_metrics(y, arm, e, q, r=None, prefix: str = "") -> dict:
    out = {**outcome_metrics(y, arm, q, r), **propensity_metrics(arm, e)}
    return {f"{prefix}{k}": v for k, v in out.items()}
