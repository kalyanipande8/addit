"""Main estimator: transformer causal effects (tx_causal.py), one target per run.

    python scripts/aki_ddi/run_transformer_causal.py --target NSAID
    python scripts/aki_ddi/run_transformer_causal.py --target NSAID:RAAS
    python scripts/aki_ddi/run_transformer_causal.py --target STATIN@dose     # dose-response
    python scripts/aki_ddi/run_transformer_causal.py --target NSAID@dose:RAAS # dose x drug interaction
    python scripts/aki_ddi/run_transformer_causal.py --collect          # once every target is done
    python scripts/aki_ddi/run_transformer_causal.py --token_edit transformer/kidney_failure/model.pt \\
        --target NSAID:RAAS                                             # ablation (AMIA/BIBM method)

Outcome groups, one model per cross-fitting fold each: kidney failure in its three competing-
risk views (trained jointly, one set of heads per view), and renal non-recovery in routinely
tested patients (with measurement heads, since recovery is observed only in the re-tested). A
target containing a single-indication drug (INDICATED in run_ddi_analysis.py) is analysed in
that drug's population, as the AIPW --indicated runs are; the target's medication tokens, and
those of any class overlapping it, are removed from the model's input.

A dose-response target, GROUP@dose or GROUP@fills (DOSE_MODES), compares high with low use
among the class's users in its population: arm 1 is above the users' median, arm 0 at or below
it. "dose" is the recorded strength (dose_z: the within-ingredient z-score of log mg, averaged
over the patient's oral fills in the exposure window), so users without a parseable strength
are left out and it is a restricted analysis; "fills" is the number of distinct start-days in
the exposure window (nstarts), known for every user. "intensity" is a clinical category
instead of a median split: STATIN@intensity compares high- with moderate-intensity statin users
(ACC/AHA, from the tablet strength of the last fill before index; dose_categories.py writes the
column, joined with --extra_outcomes), and low-intensity users are left out. Users versus
non-users is the plain GROUP target. A low-versus-high split among users keeps every patient in
the analysis plausibly on the drug; a none/low/high split would trim most non-users for want of
overlap.

--dose_tokens weights each medication token by its recorded dose (build_sequences.py --dose:
2 * sigmoid of the within-ingredient z-score of log mg, 1 for a typical or unknown dose), through
the encoder's ingredient dose weights. The target's own tokens are masked with their weights, so
only the doses of the other drugs reach the model, as markers of severity.

A pair with one dose element, A@dose:B (kind pair_dose), asks whether an interaction depends on
A's dose. The population is A's users with a value, split at their median exactly as A@dose
splits them; A's bit of the pair arm is "above the median" and B's is "takes B". So ddi_ate is
B's effect at high A dose minus B's effect at low A dose, ate_a is high versus low A dose
without B, and ate_b is B at low A dose. Everyone analysed takes A, and B needs no recorded
strength. Only one drug of a pair can be split by dose.

Each run writes <tables>/by_target/tx_<single|pairs|dose|pair_dose>__<target>.csv. --collect
concatenates them, adds Benjamini-Hochberg q-values within each outcome across targets, and
writes by_outcome/aki_single_ate_tx__all.csv, aki_ddi_ate_tx__all.csv, aki_dose_ate_tx__all.csv
and aki_ddi_dose_ate_tx__all.csv, which merge_results.py and summarize_results.py (--adjust
transformer) then show beside the AIPW results.

--pretrained starts every model's encoder from the encoder pretrain_transformer.py trained once on
the whole cohort (masked codes, no outcomes) instead of from random weights, with its vocabulary
and size; the heads are new for each model and the cross-fitting is unchanged. --encoder_lr sets
the pretrained encoder's learning rate apart from the heads', and --patience stops a model once
its validation loss stops improving.

--save_heads also writes each outcome group's cross-fitted heads (propensities, outcome and
measurement predictions, by cohort row) to <heads_dir>/<target>__<group>.npz on the cluster, so
compare_same_population.py can evaluate this estimator and AIPW on the same patients. The file
holds row indices and model outputs, plus a fingerprint of the cohort's patient order; it is
patient-level, so it stays in the cluster cache like the cohort itself.

--token_edit runs the counterfactual token-editing estimator on the Part 1 prediction model's
held-out test patients: predicted kidney-failure risk with the target's tokens inserted versus
removed. It is a plug-in without an interval, kept to show what the doubly-robust heads add.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tx_data as D  # noqa: E402
from run_ddi_analysis import (POPULATIONS, attach_outcomes, indicated_population,  # noqa: E402
                              outcome_arrays, outcome_mask, overlap_closure)
import codes as C  # noqa: E402
from run_single_drug import bh  # noqa: E402
from tx_causal import (Targets, _log, estimate, fit_fold, predict_fold,  # noqa: E402
                       propensity_diagnostics, support_note, token_edit_predictions)
from tx_model import CausalDDITransformer  # noqa: E402
from ddi_estimator import result_to_row  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))
OUTCOME_GROUPS = {"kidney_failure": ["kidney_failure", "kidney_failure_cs", "kidney_failure_or_death"],
                  "recovery": ["nonrecovery_routine"],
                  # opt-in, needs --extra_outcomes aki_ddi_negative_controls.parquet
                  "negative_controls": list(C.NEGATIVE_CONTROL_PREFIXES),
                  # opt-in, needs --extra_outcomes aki_ddi_hf_outcomes.parquet (build_hf_outcome.py)
                  "heart_failure": ["hf", "hf_cs", "hf_or_death"],
                  # opt-in, needs --extra_outcomes aki_ddi_negative_controls_common.parquet
                  # (build_negative_controls.py --set common)
                  "negative_controls_common": list(C.NEGATIVE_CONTROL_COMMON_NORM)}
# Dose-response targets GROUP@mode: the cohort column (prefix + "_" + GROUP) that ranks users.
# "intensity" is categorical (0 low, 1 moderate, 2 high): high versus moderate, low left out.
DOSE_MODES = {"dose": "dose_z", "fills": "nstarts", "intensity": "intensity"}


def parse_target(s: str) -> tuple[str, ...]:
    return tuple(s.split(":"))


def target_name(t: tuple[str, ...]) -> str:
    return "_x_".join(t)


def split_mode(element: str) -> tuple[str, str]:
    """'STATIN@dose' -> ('STATIN', 'dose')."""
    group, mode = element.split("@", 1)
    if mode not in DOSE_MODES:
        raise SystemExit(f"{element}: the dose mode must be one of {sorted(DOSE_MODES)}")
    return group, mode


def dose_spec(target: tuple[str, ...]) -> tuple[str, str] | None:
    """('STATIN@dose',) -> ('STATIN', 'dose'); None for a drug or a pair."""
    if len(target) != 1 or "@" not in target[0]:
        return None
    return split_mode(target[0])


def pair_dose_spec(target: tuple[str, ...]) -> tuple[int, str, str] | None:
    """('NSAID@dose', 'RAAS') -> (0, 'NSAID', 'dose'): the position of the pair's drug that is
    split by dose, the drug and the mode; None for a drug, a plain pair or a dose target."""
    dosed = [i for i, t in enumerate(target) if "@" in t]
    if len(target) != 2 or not dosed:
        return None
    if len(dosed) > 1:
        raise SystemExit(f"{':'.join(target)}: only one drug of a pair can be split by dose")
    return (dosed[0], *split_mode(target[dosed[0]]))


def drugs(target: tuple[str, ...]) -> tuple[str, ...]:
    """The drug classes a target is about: ('STATIN@dose',) -> ('STATIN',),
    ('NSAID@dose', 'RAAS') -> ('NSAID', 'RAAS')."""
    return tuple(t.split("@", 1)[0] for t in target)


def target_kind(target: tuple[str, ...]) -> str:
    if dose_spec(target):
        return "dose"
    if pair_dose_spec(target):
        return "pair_dose"
    return "single" if len(target) == 1 else "pairs"


def dose_split(cohort: pd.DataFrame, pop: np.ndarray, group: str, mode: str, population: str):
    """The group's users in pop who have a value, whether each row is above their median, and
    how they were split."""
    col = f"{DOSE_MODES[mode]}_{group}"
    if col not in cohort.columns:
        raise SystemExit(f"no {col} column in the cohort — it is built only from an extract with strength")
    v = cohort[col].to_numpy(dtype=float)
    users = pop & (cohort[f"exp_{group}"].to_numpy() == 1)
    if mode == "intensity":
        ranked = users & np.isin(v, [1.0, 2.0])
        if not ranked.any():
            raise SystemExit(f"{group}@{mode}: no {group} user in the {population} population has a "
                             "moderate or high intensity")
        info = {"dose_mode": mode, "dose_split": 1.5, "n_users": int(users.sum()),
                "n_users_without_value": int((users & ~np.isfinite(v)).sum()),
                "n_users_low_intensity": int((users & (v == 0)).sum())}
        return ranked, (v == 2.0).astype(np.int64), info
    ranked = users & np.isfinite(v)
    if not ranked.any():
        raise SystemExit(f"{group}@{mode}: no {group} user in the {population} population has a {col} value")
    split = float(np.median(v[ranked]))
    info = {"dose_mode": mode, "dose_split": split, "n_users": int(users.sum()),
            "n_users_without_value": int((users & ~ranked).sum())}
    return ranked, (v > split).astype(np.int64), info


def analysis_arms(cohort: pd.DataFrame, target: tuple[str, ...]):
    """Population name, its row mask, every cohort row's arm and the number of arms, and for a
    dose target how the users were split. Drug: 0/1. Pair: 0-3, bit i = drug i. Dose target:
    1 above the users' median, 0 at or below it, the population narrowed to the users who have
    a value. Pair with a dose element (A@dose:B): 0-3, A's bit = above A's users' median, B's
    bit = B, the population narrowed to A's users who have a value."""
    population = indicated_population(drugs(target)) or "all"
    pop = (POPULATIONS[population][1](cohort).to_numpy() if population != "all"
           else np.ones(len(cohort), dtype=bool))
    spec, pair_spec = dose_spec(target), pair_dose_spec(target)
    if spec:
        ranked, high, info = dose_split(cohort, pop, *spec, population)
        return population, ranked, high, 2, info
    if pair_spec:
        i, group, mode = pair_spec
        ranked, high, info = dose_split(cohort, pop, group, mode, population)
        other = cohort[f"exp_{drugs(target)[1 - i]}"].to_numpy().astype(np.int64)
        return population, ranked, (2 ** i) * high + (2 ** (1 - i)) * other, 4, {"dose_group": group, **info}
    arm = sum((2 ** i) * cohort[f"exp_{g}"].to_numpy().astype(np.int64) for i, g in enumerate(target))
    return population, pop, arm, 2 if len(target) == 1 else 4, {}


def drop_codes_for(groups_spec: dict, target: tuple[str, ...]) -> set[str]:
    """Codes hidden from the sequences for this target: the target classes' own ingredients (a
    composite's are its components') and the ingredients given with them (``hide_codes``).

    Until 2026-11-27 this hid every class in overlap_closure, i.e. whole composites that share
    an ingredient with a target: for MRA that hid all loop diuretics and thiazides (through
    DIURETIC), for ACEI all ARBs (through RAAS), while AIPW still adjusted for them. Tokens are
    per ingredient, so hiding the targets' own codes is enough; overlap_closure still decides
    which class flags AIPW leaves out."""
    return {str(c) for g in target
            for key in ("codes", "hide_codes") for c in groups_spec.get(g, {}).get(key, [])}


def cohort_fingerprint(cohort: pd.DataFrame) -> str:
    """Hash of the cohort's patient order: heads saved by row index are only valid against the
    cohort they were computed on."""
    return hashlib.sha1("\n".join(cohort["patient_id"].astype(str)).encode()).hexdigest()


def save_heads(path: Path, cohort, target, group, rows, arm, e, e_cal, outs, q, p, calibrated) -> None:
    data = {"target": np.array(":".join(target)), "group": np.array(group),
            "fingerprint": np.array(cohort_fingerprint(cohort)), "calibrated": np.array(calibrated),
            "rows": rows.astype(np.int64), "arm": arm[rows].astype(np.int8),
            "e": e[rows].astype(np.float32), "e_cal": e_cal[rows].astype(np.float32),
            "outcomes": np.array([o["name"] for o in outs])}
    for j, o in enumerate(outs):
        data[f"rows__{o['name']}"] = o["rows"].astype(np.int64)
        data[f"q__{o['name']}"] = q[j][o["rows"]].astype(np.float32)
        if p[j] is not None:
            data[f"p__{o['name']}"] = p[j][o["rows"]].astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    _log(f"  saved heads -> {path}")


def assign_folds(arm: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Fold per row, stratified on arm so every fold sees every arm."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(arm), dtype=np.int64)
    for a in np.unique(arm):
        idx = rng.permutation(np.flatnonzero(arm == a))
        fold[idx] = np.arange(len(idx)) % k
    return fold


def run_target(args, cohort, seqs, groups_spec, device) -> list[dict]:
    target = parse_target(args.target)
    missing = [g for g in drugs(target) if f"exp_{g}" not in cohort.columns]
    if missing:
        raise SystemExit(f"no exposure column for {missing}")
    population, pop, arm_full, n_arms, dose_info = analysis_arms(cohort, target)
    drop = drop_codes_for(groups_spec, drugs(target))
    _log(f"target {' + '.join(target)} | population {population} ({pop.sum():,}) | "
         f"{len(drop)} medication codes hidden from the model")
    kind = target_kind(target)
    if dose_info:
        pair_spec = pair_dose_spec(target)
        high = (arm_full[pop] >> (pair_spec[0] if pair_spec else 0)) & 1
        _log(f"  {pair_spec[1] + ' ' if pair_spec else ''}users split at the median "
             f"{dose_info['dose_mode']} {dose_info['dose_split']:.4g}: "
             f"{int(high.sum()):,} above, {int((high == 0).sum()):,} at or below; "
             f"{dose_info['n_users_without_value']:,} of {dose_info['n_users']:,} users have no value and are left out")

    rows_out, diag_frames = [], []
    for group in args.outcome_groups:
        outs, union = [], np.zeros(len(cohort), dtype=bool)
        for o in OUTCOME_GROUPS[group]:
            m = outcome_mask(cohort, o)
            if m is None:
                continue
            m = m & pop
            rows = np.flatnonzero(m)
            y, r = outcome_arrays(cohort.iloc[rows], o)
            outs.append({"name": o, "rows": rows, "y": y, "r": r})
            union |= m
        if not outs:
            continue
        rows = np.flatnonzero(union)
        notes = {o["name"]: support_note(o["y"], arm_full[o["rows"]], o["r"], n_arms, args.min_cell)
                 for o in outs}
        _log(f"  {group}: {len(rows):,} patients; " + "; ".join(
            f"{o['name']} {len(o['rows']):,}" + (f" [{notes[o['name']]}]" if notes[o["name"]] else "")
            for o in outs))
        if all(notes.values()):
            for o in outs:
                res = estimate(target, o["name"], o["y"], arm_full[o["rows"]], None, None, o["r"],
                               None, np.ones(len(o["rows"]), bool), args)
                rows_out.append(result_to_row(res))
            continue

        tg = Targets(len(cohort), arm_full[rows], rows, outs)
        fold = assign_folds(arm_full[rows], args.folds, args.seed)
        e = np.full((len(cohort), n_arms), np.nan)
        e_cal = np.full((len(cohort), n_arms), np.nan)
        q = [np.full((len(cohort), n_arms), np.nan) for _ in outs]
        p = [np.full((len(cohort), n_arms), np.nan) if o["r"] is not None else None for o in outs]
        for k in range(args.folds):
            _log(f"  fold {k + 1}/{args.folds}: train {int((fold != k).sum()):,}, predict {int((fold == k).sum()):,}")
            model, collate = fit_fold(cohort, seqs, rows[fold != k], tg, n_arms, drop, args,
                                      device, seed=args.seed * 1000 + k)
            ids, ek, eck, qk, pk = predict_fold(model, collate, rows[fold == k], len(outs), args, device)
            e[ids], e_cal[ids] = ek, eck
            for j in range(len(outs)):
                q[j][ids] = qk[j]
                if p[j] is not None:
                    p[j][ids] = pk[j]
            del model
        diag = pd.concat([propensity_diagnostics(e[rows], arm_full[rows], args.trim, "raw"),
                          propensity_diagnostics(e_cal[rows], arm_full[rows], args.trim, "calibrated")])
        diag.insert(0, "group", group)
        diag_frames.append(diag)
        for v in ("raw", "calibrated"):
            s = diag[(diag["version"] == v) & diag["summary"].notna()]["summary"].tolist()
            _log(f"  propensity ({v}): " + "; ".join(s))
        if args.save_heads:
            save_heads(args.heads_dir / f"{target_name(target)}__{group}.npz", cohort, target, group,
                       rows, arm_full, e, e_cal, outs, q, p, args.calibrate_propensity)
        if args.calibrate_propensity:
            e = e_cal
        keep = e.min(axis=1) >= args.trim
        for j, o in enumerate(outs):
            idx = o["rows"]
            res = estimate(target, o["name"], o["y"], arm_full[idx], e[idx], q[j][idx], o["r"],
                           None if p[j] is None else p[j][idx], keep[idx], args)
            rows_out.append(result_to_row(res))
            est = res.ate if len(target) == 1 else res.ddi_ate
            if np.isnan(est):
                _log(f"    {o['name']}: not estimated — {res.note}")
            else:
                lo, hi, pv = ((res.ate_lo, res.ate_hi, res.ate_p) if len(target) == 1
                              else (res.ddi_ate_lo, res.ddi_ate_hi, res.ddi_ate_p))
                label = {"single": "ATE", "pairs": "DDI ATE", "dose": "high vs low",
                         "pair_dose": "DDI ATE, high vs low dose"}[kind]
                _log(f"    {o['name']}: {label} {est:+.5f} "
                     f"[{lo:+.5f}, {hi:+.5f}] p={pv:.3g}" + (f"  [{res.note}]" if res.note else ""))
    for r in rows_out:
        r.update(population=population, adjustment="transformer",
                 propensity="calibrated" if args.calibrate_propensity else "raw",
                 dose_tokens=bool(args.dose_tokens), encoder="pretrained" if args.pretrained else "scratch",
                 **dose_info)
    return rows_out, (pd.concat(diag_frames, ignore_index=True) if diag_frames else None)


def collect(tables: Path) -> None:
    src = tables / "by_target"
    for kind, est, out in (("single", "ate", "aki_single_ate_tx__all.csv"),
                           ("pairs", "ddi_ate", "aki_ddi_ate_tx__all.csv"),
                           ("dose", "ate", "aki_dose_ate_tx__all.csv"),
                           ("pair_dose", "ddi_ate", "aki_ddi_dose_ate_tx__all.csv")):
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
    edits = sorted(src.glob("txedit__*.csv"))
    if edits:
        pd.concat([pd.read_csv(p) for p in edits], ignore_index=True) \
            .to_csv(tables / "transformer_token_edit.csv", index=False)
        print(f"  {len(edits)} token-edit targets -> {tables / 'transformer_token_edit.csv'}")


def run_token_edit(args, cohort, seqs, groups_spec, device) -> pd.DataFrame:
    target = parse_target(args.target)
    ck = torch.load(args.token_edit, map_location=device, weights_only=False)
    model = CausalDDITransformer(**ck["config"]).to(device)
    model.load_state_dict(ck["state_dict"])
    luts = ck["luts"]
    static, _ = D.build_static(cohort, ck["static_cols"], np.zeros(len(cohort), bool), ck["static_stats"])
    split = np.load(Path(args.token_edit).parent / "split.npy")
    population = indicated_population(target) or "all"
    pop = (POPULATIONS[population][1](cohort).to_numpy() if population != "all"
           else np.ones(len(cohort), dtype=bool))
    rows = np.flatnonzero((split == 2) & pop)           # the model never trained on these

    off, codes, _, vocab = seqs.arr["med"]
    vocab = np.asarray(vocab).astype(str)
    lengths = np.diff(off)
    train_pos = np.repeat(split == 0, lengths)
    counts = np.bincount(luts["med"][codes[train_pos]], minlength=int(luts["med"].max()) + 1)
    group_ids, reps = [], []
    for g in target:
        ids = luts["med"][np.isin(vocab, [str(c) for c in groups_spec[g]["codes"]])]
        ids = {int(i) for i in ids if i > 0}
        if not ids:
            raise SystemExit(f"{g}: none of its codes is in the model's vocabulary")
        group_ids.append(ids)
        reps.append(max(ids, key=lambda i: counts[i]))
    _log(f"token editing {' + '.join(target)} on {len(rows):,} held-out patients ({population})")
    pr = token_edit_predictions(model, seqs, luts, static, rows, group_ids, reps,
                                args.batch_size, device)
    row = {"target": " + ".join(target), "outcome": ck["outcome"], "population": population,
           "n": len(rows), "method": "token_edit", "note": "plug-in on the Part 1 model; no interval"}
    if len(target) == 1:
        row["ate"] = float((pr[:, 1] - pr[:, 0]).mean())
    else:
        row.update(ate_a=float((pr[:, 1] - pr[:, 0]).mean()), ate_b=float((pr[:, 2] - pr[:, 0]).mean()),
                   ddi_ate=float((pr[:, 3] - pr[:, 1] - pr[:, 2] + pr[:, 0]).mean()))
    _log("  " + ", ".join(f"{k} {v:+.5f}" for k, v in row.items() if k.startswith(("ate", "ddi"))))
    return pd.DataFrame([row])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", type=Path, default=OUT_DIR / "aki_ddi_cohort.parquet")
    ap.add_argument("--seq_dir", type=Path, default=OUT_DIR / "sequences")
    ap.add_argument("--groups", type=Path, default=OUT_DIR / "aki_ddi_ingredient_groups.json")
    ap.add_argument("--tables", type=Path, default=OUT_DIR / "paper_outputs/tables")
    ap.add_argument("--target", help="Drug class (NSAID) or pair (NSAID:RAAS)")
    ap.add_argument("--outcome_groups", nargs="*", default=["kidney_failure", "recovery"],
                    choices=list(OUTCOME_GROUPS))
    ap.add_argument("--extra_outcomes", type=Path, nargs="+", default=None,
                    help="Parquets of further columns to join on patient_id: outcomes (build_negative_controls.py) "
                         "and dose categories (dose_categories.py)")
    ap.add_argument("--dose_tokens", action="store_true",
                    help="Weight medication tokens by recorded dose (sequences built with build_sequences.py --dose)")
    ap.add_argument("--pretrained", type=Path, default=None,
                    help="Start every model's encoder from pretrain_transformer.py's encoder.pt (its size, "
                         "vocabulary and weights) instead of random weights")
    ap.add_argument("--encoder_lr", type=float, default=None,
                    help="Learning rate of the pretrained encoder (default --lr); the heads keep --lr")
    ap.add_argument("--patience", type=int, default=0,
                    help="Stop a model after this many epochs without a better validation loss (0: run --epochs)")
    ap.add_argument("--calibrate_propensity", action="store_true",
                    help="Estimate with temperature-scaled propensities (calibration is reported either way)")
    ap.add_argument("--out_dir", type=Path, default=None,
                    help="Per-target output directory (default <tables>/by_target); use a separate one "
                         "for diagnostic runs so the main results are not overwritten")
    ap.add_argument("--save_heads", action="store_true",
                    help="Also save the cross-fitted heads for compare_same_population.py")
    ap.add_argument("--heads_dir", type=Path,
                    default=Path(os.environ.get("AKI_DDI_CACHE", OUT_DIR)) / "tx_heads",
                    help="Where --save_heads writes (cluster cache; patient-level)")
    ap.add_argument("--collect", action="store_true", help="Combine per-target files and add q-values")
    ap.add_argument("--token_edit", type=Path, default=None, help="Part 1 model.pt: run the ablation")
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--min_freq", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=1.0, help="Weight of the propensity loss (Dragonnet: 1)")
    ap.add_argument("--trim", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=0.01)
    ap.add_argument("--clip_r", type=float, default=0.05)
    ap.add_argument("--max_frac_trimmed", type=float, default=0.40)
    ap.add_argument("--min_cell", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.collect:
        collect(args.tables)
        return
    if not args.target:
        raise SystemExit("--target is required (or use --collect)")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    cohort = pd.read_parquet(args.cohort)
    for extra in args.extra_outcomes or []:
        cohort = attach_outcomes(cohort, extra)
    seqs = D.Sequences(args.seq_dir)
    if args.dose_tokens and "med" not in seqs.dose:
        raise SystemExit(f"{args.seq_dir} has no dose weights — build it with build_sequences.py --dose")
    if len(seqs.patient_id) != len(cohort) or not (seqs.patient_id == cohort["patient_id"].astype(str).to_numpy()).all():
        raise SystemExit("sequences and cohort are not aligned — rebuild sequences from this cohort")
    groups_spec = json.loads(args.groups.read_text())
    out_dir = args.out_dir or args.tables / "by_target"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = target_name(parse_target(args.target))

    if args.token_edit:
        if any("@" in t for t in parse_target(args.target)):
            raise SystemExit("token editing has no dose version")
        df = run_token_edit(args, cohort, seqs, groups_spec, device)
        df.to_csv(out_dir / f"txedit__{name}.csv", index=False)
        _log(f"wrote {out_dir / f'txedit__{name}.csv'}")
        return

    rows, diag = run_target(args, cohort, seqs, groups_spec, device)
    kind = target_kind(parse_target(args.target))
    path = out_dir / f"tx_{kind}__{name}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    _log(f"wrote {path} ({len(rows)} rows)")
    if diag is not None:
        diag.to_csv(out_dir / f"txdiag__{name}.csv", index=False)
        _log(f"wrote {out_dir / f'txdiag__{name}.csv'} (propensity calibration)")


if __name__ == "__main__":
    main()
