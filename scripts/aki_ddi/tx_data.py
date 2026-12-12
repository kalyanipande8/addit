"""Data layer for the bibm_new transformer on the AKI cohort: static features, vocabulary,
and batching. Shared by train_transformer.py and encode_phi.py so both see identical inputs.

Static features are an explicit allow-list — demographics, comorbidities, baseline labs (with
missing-value indicators), index year and prior utilization — all measured up to the index
day. Three groups are deliberately excluded:

  * drug exposure flags (``exp_*``) and dose features: the medication history already reaches
    the model as ingredient tokens, and those tokens are masked when the representation Phi
    is used as a causal adjustment set. A drug flag left in the static vector would leak the
    treatment straight back into Phi.
  * KDIGO stage and renal recovery: both are measured after the index day, i.e. after
    exposure, so they can lie on the causal path and must not enter the adjustment set.
  * outcomes, at-risk flags and dates.

Model slots: the bibm_new model has separate "drug" (medication_drug) and "ingredient"
(medication_ingredient) inputs. This extract has only ingredients, so medications go in the
ingredient slot and the drug slot is left empty — which is also exactly how the bibm_new
causal encoding masks treatment (empty drug sequence, no ingredient branch).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

MODS = ("dx", "px", "med")
BASE_STATIC = ["age", "is_male", "index_year", "n_baseline_dx_days"]


def static_columns(cohort_cols) -> list[str]:
    cols = [c for c in BASE_STATIC if c in cohort_cols]
    cols += sorted(c for c in cohort_cols if c.startswith("cm_"))
    cols += sorted(c for c in cohort_cols if c.startswith("lab_"))
    return cols


def build_static(cohort: pd.DataFrame, cols: list[str], train_mask: np.ndarray,
                 stats: dict | None = None) -> tuple[np.ndarray, dict]:
    """Impute (train median), add missing indicators for labs, standardize (train mean/sd).

    ``stats`` from training is reused verbatim at encoding time so the features match.
    """
    x = cohort[cols].astype("float64")
    lab_cols = [c for c in cols if c.startswith("lab_")]
    miss = x[lab_cols].isna().astype("float64").add_suffix("_missing")
    if stats is None:
        med = x[train_mask].median()
        filled = x.fillna(med).fillna(0.0)
        full = pd.concat([filled, miss], axis=1)
        mu = full[train_mask].mean()
        sd = full[train_mask].std().replace(0, 1.0).fillna(1.0)
        stats = {"columns": list(full.columns), "median": med.to_dict(),
                 "mean": mu.to_dict(), "std": sd.to_dict()}
    else:
        filled = x.fillna(pd.Series(stats["median"])).fillna(0.0)
        full = pd.concat([filled, miss], axis=1)[stats["columns"]]
    z = (full - pd.Series(stats["mean"])) / pd.Series(stats["std"])
    return np.nan_to_num(z.to_numpy(np.float32)), stats


class Sequences:
    """Flat per-modality token arrays from build_sequences.py, in cohort row order. A modality
    built with --dose also carries one weight per token (``dose``, aligned with ``codes``)."""

    def __init__(self, seq_dir: Path):
        self.patient_id = np.load(seq_dir / "patient_id.npy", allow_pickle=True)
        self.arr, self.dose = {}, {}
        for m in MODS:
            z = np.load(seq_dir / f"{m}.npz", allow_pickle=True)
            self.arr[m] = (z["offsets"], z["codes"], z["rel"], z["vocab"])
            if "dose_w" in z.files:
                self.dose[m] = z["dose_w"]

    def lookup_tables(self, train_idx: np.ndarray, min_freq: int) -> dict:
        """Global code id -> model id (1..V); rare codes -> 0 (dropped).

        Frequency = number of TRAINING patients carrying the code, so the vocabulary never
        sees validation or test patients.
        """
        luts = {}
        for m in MODS:
            off, codes, _, vocab = self.arr[m]
            seen = np.zeros(len(vocab), dtype=np.int64)
            for i in train_idx:
                seen[np.unique(codes[off[i]:off[i + 1]])] += 1
            keep = np.flatnonzero(seen >= min_freq)
            lut = np.zeros(len(vocab), dtype=np.int64)
            lut[keep] = np.arange(1, len(keep) + 1)
            luts[m] = lut
        return luts


# The model sees each patient's most recent MODEL_CAPS tokens per modality, counted AFTER masked
# and rare codes are dropped. build_sequences.py stores whole histories (since 2026-11-27): capping
# there, before a target's codes were masked, left a drug user with fewer visible tokens than a
# non-user, so sequence length gave the treatment away (propensity AUC 0.71-0.90 for a random
# treatment in simulation; 0.50 with the cap here).
MODEL_CAPS = {"dx": 256, "px": 128, "med": 128}


class Collate:
    """Turn a list of patient row indices into padded model inputs. With ``dose`` the medication
    tokens' dose weights come too (``med_w``), dropped together with any token the lookup table
    masks, so a masked target's dose never reaches the model either. Each modality keeps its
    last ``caps[m]`` visible tokens (MODEL_CAPS)."""

    def __init__(self, seqs: Sequences, luts: dict, static: np.ndarray, y: np.ndarray | None,
                 dose: bool = False, caps: dict | None = None):
        self.seqs, self.luts, self.static, self.y = seqs, luts, static, y
        self.caps = dict(MODEL_CAPS if caps is None else caps)
        if dose and "med" not in seqs.dose:
            raise ValueError("these sequences carry no medication dose weights (build_sequences.py --dose)")
        self.dose = dose

    def _pad(self, m: str, idx, weights: np.ndarray | None = None):
        off, codes, rel, _ = self.seqs.arr[m]
        lut = self.luts[m]
        cap = self.caps[m]
        toks, days, ws = [], [], []
        for i in idx:
            t = lut[codes[off[i]:off[i + 1]]]
            d = rel[off[i]:off[i + 1]].astype(np.int64)
            k = t > 0
            toks.append(t[k][-cap:])
            days.append(d[k][-cap:])
            if weights is not None:
                ws.append(weights[off[i]:off[i + 1]][k][-cap:])
        L = max(1, max(len(t) for t in toks))
        T = np.zeros((len(idx), L), dtype=np.int64)
        D = np.zeros((len(idx), L), dtype=np.int64)
        W = np.ones((len(idx), L), dtype=np.float32)
        for j, (t, d) in enumerate(zip(toks, days)):
            T[j, :len(t)] = t
            D[j, :len(d)] = d
            if weights is not None:
                W[j, :len(t)] = ws[j]
        if weights is None:
            return torch.from_numpy(T), torch.from_numpy(D)
        return torch.from_numpy(T), torch.from_numpy(D), torch.from_numpy(W)

    def __call__(self, idx):
        idx = np.asarray(idx)
        dx, dx_d = self._pad("dx", idx)
        px, px_d = self._pad("px", idx)
        if self.dose:
            med, med_d, med_w = self._pad("med", idx, self.seqs.dose["med"])
        else:
            (med, med_d), med_w = self._pad("med", idx), None
        out = {"idx": torch.from_numpy(idx), "dx": dx, "dx_days": dx_d, "px": px,
               "px_days": px_d, "med": med, "med_days": med_d,
               "static": torch.from_numpy(self.static[idx])}
        if med_w is not None:
            out["med_w"] = med_w
        if self.y is not None:
            out["y"] = torch.from_numpy(self.y[idx].astype(np.float32))
        return out


def forward(model, batch: dict, device, mask_treatment: bool, return_repr: bool = False):
    """Run the model; ``mask_treatment`` drops all medication tokens (the causal encoding)."""
    dx = batch["dx"].to(device)
    px = batch["px"].to(device)
    empty_drug = torch.zeros(dx.size(0), 0, dtype=torch.long, device=device)
    med = None if mask_treatment else batch["med"].to(device)
    med_days = None if mask_treatment else batch["med_days"].to(device)
    med_w = batch["med_w"].to(device) if (not mask_treatment and "med_w" in batch) else None
    return model(dx, empty_drug, px,
                 diag_days=batch["dx_days"].to(device), proc_days=batch["px_days"].to(device),
                 static_feats=batch["static"].to(device),
                 ingr_seq=med, ingr_days=med_days, ingr_dose_weights=med_w, return_repr=return_repr)
