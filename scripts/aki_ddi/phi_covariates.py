"""Use the transformer's treatment-masked representation Phi_c as the causal adjustment set.

This is the causal half of the bibm_new design: the representation learned for prediction,
re-encoded with medications masked, stands in for the hand-built covariate matrix inside the
same cross-fitted AIPW estimators. The estimators are unchanged; only what they adjust for
differs.

The design matrix is Phi_c plus the exposure flags of the OTHER drug classes (excluding those
that overlap the drugs under study, as in the engineered analysis). Phi_c alone omits all
co-medication, because every medication token was masked to keep the treatment out of it; the
flags restore co-medication as an ordinary covariate, so the Phi and engineered analyses adjust
for the same kinds of information and differ only in how the clinical history is summarised.

``heldout=True`` restricts estimation to patients the representation was not trained on
(split != 0). Phi_c was fitted to predict an outcome on the training patients, so estimating
on those same patients reuses outcome information; the held-out estimate avoids that at the
cost of ~70% of the sample. It is offered as a sensitivity analysis.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


class Phi:
    def __init__(self, path: Path):
        z = np.load(path, allow_pickle=True)
        self.index = pd.Index(z["patient_id"].astype(str))
        self.phi = z["phi"].astype(np.float64)
        self.split = z["split"]

    def rows(self, df: pd.DataFrame) -> np.ndarray:
        r = self.index.get_indexer(df["patient_id"].astype(str))
        if (r < 0).any():
            raise SystemExit(f"{int((r < 0).sum())} patients have no Phi — re-encode with this cohort")
        return r

    def heldout_mask(self, df: pd.DataFrame) -> np.ndarray:
        return self.split[self.rows(df)] != 0

    def design(self, df: pd.DataFrame, groups: list[str], exclude) -> tuple[np.ndarray, list[str]]:
        x_phi = self.phi[self.rows(df)]
        other = [g for g in groups if g not in exclude and f"exp_{g}" in df.columns]
        flags = df[[f"exp_{g}" for g in other]].astype(float).to_numpy()
        names = [f"phi_{i}" for i in range(x_phi.shape[1])] + [f"exp_{g}" for g in other]
        return np.hstack([x_phi, flags]), names
