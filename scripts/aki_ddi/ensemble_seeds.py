"""The transformer estimator averaged over training seeds.

    python scripts/aki_ddi/ensemble_seeds.py --target NSAID
    python scripts/aki_ddi/ensemble_seeds.py --target STATIN@dose      # dose-response targets too
    python scripts/aki_ddi/ensemble_seeds.py --target NSAID@dose:RAAS  # and dose x drug interactions
    python scripts/aki_ddi/ensemble_seeds.py --collect          # once every target is done

Re-running the same target with another seed changes both the cross-fitting folds and the
training randomness, and on this cohort that alone moved some estimates by more than their
confidence interval (NSAID on renal non-recovery: +0.75 pp, p < 0.001, then +0.14 pp). One
run's influence-function interval does not see that variation.

This reads the cross-fitted heads saved by each seed's run (run_transformer_causal.py --seed S
--save_heads --heads_dir <cache>/tx_heads_seedS; the default seed's are in <cache>/tx_heads),
averages them patient by patient (a deep ensemble), and estimates from the averaged heads
exactly as a single run does. Each seed's own estimate is computed too: their spread is the
training-randomness uncertainty, and the reported interval adds it as the variance of a
K-seed mean, se_total^2 = se_IF^2 + seed_sd^2 / K. ate/ddi_ate _se/_lo/_hi/_p hold the total
interval; the influence-function-only ones are kept with an _if suffix.

Writes tables/by_target_ensemble/tx_<kind>__<target>.csv, the averaged heads to
<cache>/tx_heads_ensemble/ (for compare_same_population.py --heads_dir ... --tag ens), and with
--collect by_outcome/aki_{single,ddi,dose,ddi_dose}_ate_txens__all.csv, which merge_results.py
turns into the tables compare_methods.py and effect_scores.py read; the dose-response and dose x
drug tables are also printed.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ddi_estimator import result_to_row  # noqa: E402
from run_ddi_analysis import _log, attach_outcomes, outcome_arrays  # noqa: E402
from run_single_drug import bh  # noqa: E402
from run_transformer_causal import (analysis_arms, cohort_fingerprint, parse_target,  # noqa: E402
                                    target_kind, target_name)
from tx_causal import estimate as tx_estimate  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))
CACHE = Path(os.environ.get("AKI_DDI_CACHE", OUT_DIR))
EST = {1: "ate", 2: "ddi_ate"}


def seed_dirs(explicit: list[Path] | None) -> list[Path]:
    if explicit:
        return explicit
    return [d for d in [CACHE / "tx_heads", *sorted(CACHE.glob("tx_heads_seed*"))] if d.is_dir()]


def load_seeds(dirs: list[Path], fname: str, fingerprint: str) -> list:
    missing = [str(d) for d in dirs if not (d / fname).exists()]
    if missing:
        raise SystemExit(f"{fname} is missing from {missing}: every seed must have estimated it")
    hs = [np.load(d / fname) for d in dirs]
    for d, h in zip(dirs, hs):
        if str(h["fingerprint"]) != fingerprint:
            raise SystemExit(f"{d / fname} was saved against a different cohort")
    ref = hs[0]
    for h in hs[1:]:
        if not (np.array_equal(h["rows"], ref["rows"]) and list(h["outcomes"]) == list(ref["outcomes"])):
            raise SystemExit(f"{fname}: seeds disagree on patients or outcomes — were they run on the same cohort?")
    return hs


def averaged(hs: list) -> dict:
    """Mean of every head over seeds; the bookkeeping arrays come from the first seed."""
    ref = hs[0]
    out = {k: ref[k] for k in ("target", "group", "fingerprint", "calibrated", "rows", "arm", "outcomes")}
    out["n_seeds"] = np.array(len(hs))
    for k in ref.files:
        if k in ("e", "e_cal") or k.startswith(("q__", "p__")):
            out[k] = np.mean([h[k].astype(np.float64) for h in hs], axis=0).astype(np.float32)
        elif k.startswith("rows__"):
            out[k] = ref[k]
    return out


def estimate_from(h, cohort, target, o, arm_full, args):
    e_full = np.full((len(cohort), h["e"].shape[1]), np.nan)
    e_full[h["rows"]] = h["e_cal"] if bool(h["calibrated"]) else h["e"]
    idx = h[f"rows__{o}"]
    y, r = outcome_arrays(cohort.iloc[idx], o)
    e = e_full[idx]
    q = np.asarray(h[f"q__{o}"], float)
    p = np.asarray(h[f"p__{o}"], float) if f"p__{o}" in h else None
    return tx_estimate(target, o, y, arm_full[idx], e, q, r, p, e.min(axis=1) >= args.trim, args)


def ensemble_target(args, cohort) -> list[dict]:
    target = parse_target(args.target)
    name, k = target_name(target), len(target)
    est = EST[k]
    dirs = seed_dirs(args.heads_dirs)
    files = sorted({f.name for d in dirs for f in d.glob(f"{name}__*.npz")})
    if not files:
        # Every outcome of this target failed the support check in every seed (deterministic, so
        # no seed saved heads): nothing to ensemble. Not an error, so the jobs that wait on this
        # one (afterok) still run for the other targets.
        _log(f"no saved heads for {args.target} in {[str(d) for d in dirs]}: nothing estimable")
        return []
    fingerprint = cohort_fingerprint(cohort)
    population, _, arm_full, _, dose_info = analysis_arms(cohort, target)
    rows = []
    for fname in files:
        hs = load_seeds(dirs, fname, fingerprint)
        if not all(np.array_equal(h["arm"], arm_full[h["rows"]]) for h in hs):
            raise SystemExit(f"{fname}: the saved arms differ from this cohort's — was it rebuilt after the runs?")
        avg = averaged(hs)
        args.ens_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.ens_dir / fname, **avg)
        _log(f"  {fname}: {len(hs)} seeds -> {args.ens_dir / fname}")
        for o in map(str, avg["outcomes"]):
            per_seed = [getattr(estimate_from(h, cohort, target, o, arm_full, args), est) for h in hs]
            res = estimate_from(avg, cohort, target, o, arm_full, args)
            row = {**result_to_row(res), "population": population,
                   "adjustment": "transformer_ensemble",
                   "propensity": "calibrated" if bool(avg["calibrated"]) else "raw", "n_seeds": len(hs),
                   "seed_estimates": ";".join("nan" if not np.isfinite(v) else f"{v:.6f}" for v in per_seed),
                   **dose_info}
            ok = np.array([v for v in per_seed if np.isfinite(v)])
            seed_sd = float(ok.std(ddof=1)) if len(ok) > 1 else np.nan
            row["seed_sd"] = seed_sd
            if np.isfinite(row.get(est, np.nan)):
                for f in ("se", "lo", "hi", "p"):
                    row[f"{est}_{f}_if"] = row[f"{est}_{f}"]
                se = float(np.sqrt(row[f"{est}_se"] ** 2 + (seed_sd ** 2 / len(ok) if np.isfinite(seed_sd) else 0.0)))
                row.update({f"{est}_se": se, f"{est}_lo": row[est] - 1.96 * se, f"{est}_hi": row[est] + 1.96 * se,
                            f"{est}_p": float(2 * norm.sf(abs(row[est] / se))) if se > 0 else np.nan})
                _log(f"    {o}: {est} {row[est]:+.5f} [{row[f'{est}_lo']:+.5f}, {row[f'{est}_hi']:+.5f}] "
                     f"(seed SD {seed_sd:.5f} over {len(ok)} seeds)")
            else:
                _log(f"    {o}: not estimated — {row.get('note', '')}")
            rows.append(row)
    return rows


def collect(tables: Path) -> None:
    src = tables / "by_target_ensemble"
    for kind, est, out in (("single", "ate", "aki_single_ate_txens__all.csv"),
                           ("pairs", "ddi_ate", "aki_ddi_ate_txens__all.csv"),
                           ("dose", "ate", "aki_dose_ate_txens__all.csv"),
                           ("pair_dose", "ddi_ate", "aki_ddi_dose_ate_txens__all.csv")):
        parts = sorted(src.glob(f"tx_{kind}__*.csv"))
        if not parts:
            print(f"  no tx_{kind}__*.csv in {src}")
            continue
        df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        df[f"{est}_q"] = np.nan
        for _, grp in df.groupby("outcome"):
            df.loc[grp.index, f"{est}_q"] = bh(grp[f"{est}_p"])
        (tables / "by_outcome").mkdir(parents=True, exist_ok=True)
        df.to_csv(tables / "by_outcome" / out, index=False)
        print(f"  {len(parts)} targets -> {tables / 'by_outcome' / out} ({len(df)} rows)")
        if kind == "dose":
            show_dose(df)
        elif kind == "pair_dose":
            show_pair_dose(df)


def show_dose(df: pd.DataFrame) -> None:
    """High versus low use among users, in percentage points (aggregate rows only)."""
    pp = lambda v: f"{100 * v:+.2f}" if np.isfinite(v) else ""  # noqa: E731
    t = pd.DataFrame({
        "target": df["group"], "outcome": df["outcome"], "split": df["dose_split"].round(3),
        "n_low": df["n_control"], "n_high": df["n_treated"],
        "rate_low_%": (100 * df["y_rate_control"]).round(2), "rate_high_%": (100 * df["y_rate_treated"]).round(2),
        "high_vs_low_pp": df["ate"].map(pp),
        "95%_CI_pp": [f"[{pp(lo)}, {pp(hi)}]" if np.isfinite(lo) else "" for lo, hi in zip(df["ate_lo"], df["ate_hi"])],
        "p": df["ate_p"].map(lambda v: f"{v:.3g}" if np.isfinite(v) else ""),
        "q": df["ate_q"].map(lambda v: f"{v:.3g}" if np.isfinite(v) else ""),
        "trimmed_%": (100 * df["frac_trimmed"]).round(1), "note": df["note"].fillna("")})
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
        print(t.to_string(index=False))


def show_pair_dose(df: pd.DataFrame) -> None:
    """The other drug's effect at low and at high dose of the dosed one, and their difference
    (ddi_ate), in percentage points (aggregate rows only)."""
    pp = lambda v: f"{100 * v:+.2f}" if np.isfinite(v) else ""  # noqa: E731
    dosed_first = df["pair"].str.split(" + ", regex=False).str[0].str.contains("@", regex=False)
    # Arms are 00, 10, 01, 11 with the first drug's bit first: the other drug's effect is
    # mu01 - mu00 and mu11 - mu10 when the first drug is dosed, mu10 - mu00 and mu11 - mu01 otherwise.
    low = np.where(dosed_first, df["mu01"] - df["mu00"], df["mu10"] - df["mu00"])
    high = np.where(dosed_first, df["mu11"] - df["mu10"], df["mu11"] - df["mu01"])
    t = pd.DataFrame({
        "target": df["pair"], "outcome": df["outcome"], "split": df["dose_split"].round(3),
        "n_00": df["n_00"], "n_10": df["n_10"], "n_01": df["n_01"], "n_11": df["n_11"],
        "effect_at_low_dose_pp": [pp(v) for v in low], "effect_at_high_dose_pp": [pp(v) for v in high],
        "ddi_ate_pp": df["ddi_ate"].map(pp),
        "95%_CI_pp": [f"[{pp(lo)}, {pp(hi)}]" if np.isfinite(lo) else ""
                      for lo, hi in zip(df["ddi_ate_lo"], df["ddi_ate_hi"])],
        "q": df["ddi_ate_q"].map(lambda v: f"{v:.3g}" if np.isfinite(v) else ""),
        "trimmed_%": (100 * df["frac_trimmed"]).round(1), "note": df["note"].fillna("")})
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
        print(t.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--cohort", type=Path, default=OUT_DIR / "aki_ddi_cohort.parquet")
    ap.add_argument("--extra_outcomes", type=Path, nargs="+", default=None)
    ap.add_argument("--heads_dirs", type=Path, nargs="*", default=None,
                    help="Seed head directories (default: <cache>/tx_heads and <cache>/tx_heads_seed*)")
    ap.add_argument("--ens_dir", type=Path, default=CACHE / "tx_heads_ensemble")
    ap.add_argument("--tables", type=Path, default=OUT_DIR / "paper_outputs/tables")
    # run_transformer_causal.py's defaults
    ap.add_argument("--trim", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=0.01)
    ap.add_argument("--clip_r", type=float, default=0.05)
    ap.add_argument("--max_frac_trimmed", type=float, default=0.40)
    ap.add_argument("--min_cell", type=int, default=25)
    args = ap.parse_args()
    if args.collect:
        collect(args.tables)
        return
    if not args.target:
        raise SystemExit("--target is required (or use --collect)")
    cohort = pd.read_parquet(args.cohort)
    for extra in args.extra_outcomes or []:
        cohort = attach_outcomes(cohort, extra)
    _log(f"target {args.target}: seed ensemble from {[str(d) for d in seed_dirs(args.heads_dirs)]}")
    rows = ensemble_target(args, cohort)
    if not rows:
        return                      # nothing estimable; no empty CSV for --collect to trip over
    kind = target_kind(parse_target(args.target))
    out = args.tables / "by_target_ensemble" / f"tx_{kind}__{target_name(parse_target(args.target))}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    _log(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
