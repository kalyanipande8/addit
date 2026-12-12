"""Bridge from prediction to causal: encode the treatment-masked representation Phi_c.

    python scripts/aki_ddi/encode_phi.py                          # kidney_failure model
    python scripts/aki_ddi/encode_phi.py --outcome nonrecovery

Phi_c is the transformer's pooled patient representation computed with every medication token
removed from the input — the same masking as bibm_new's transformer_phi_encode.py (empty drug
sequence, no ingredient branch). Because the representation never sees what the patient was
taking, it summarises confounders (diagnoses, procedures, demographics, baseline labs, all up
to the index day) without encoding the treatment, so it is a valid adjustment set for every
drug and every pair at once. The causal runners take it via ``--phi``.

Encodes ALL cohort patients, including those not at risk for the training outcome, since the
causal outcomes have different at-risk sets. Inputs are rebuilt with the training run's own
vocabulary and static standardization, read from model.pt, so they match training exactly.

Writes <out>/transformer/<outcome>/phi.npz: patient_id, phi (N x d_model, float32), split
(0 train / 1 val / 2 test / -1 not at risk for the training outcome), and p_full — the
unmasked predicted risk, kept for reference.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tx_data as D  # noqa: E402
from tx_model import CausalDDITransformer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT_DIR / "transformer")
    ap.add_argument("--outcome", default="kidney_failure", help="which trained model to encode with")
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    run_dir = args.out / args.outcome
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(run_dir / "model.pt", map_location=device, weights_only=False)
    a = ck["args"]
    cohort = pd.read_parquet(a["cohort"])
    seqs = D.Sequences(Path(a["seq_dir"]))
    if a.get("limit"):
        cohort = cohort.iloc[:a["limit"]].reset_index(drop=True)
    _log(f"encoding {len(cohort):,} patients with the {ck['outcome']} model (epoch {ck['epoch']}), "
         f"medications MASKED, on {device}")

    split = np.load(run_dir / "split.npy")
    static, _ = D.build_static(cohort, ck["static_cols"], split == 0, stats=ck["static_stats"])
    model = CausalDDITransformer(**ck["config"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    loader = DataLoader(np.arange(len(cohort)), batch_size=args.batch_size, shuffle=False,
                        collate_fn=D.Collate(seqs, ck["luts"], static, None),
                        num_workers=args.workers)
    phi = np.zeros((len(cohort), ck["config"]["d_model"]), dtype=np.float32)
    p_full = np.zeros(len(cohort), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for bi, b in enumerate(loader):
            idx = b["idx"].numpy()
            phi[idx] = D.forward(model, b, device, mask_treatment=True, return_repr=True).float().cpu().numpy()
            p_full[idx] = torch.sigmoid(D.forward(model, b, device, mask_treatment=False)
                                        .squeeze(-1).float()).cpu().numpy()
            if bi % 200 == 0:
                _log(f"  {min((bi + 1) * args.batch_size, len(cohort)):,}/{len(cohort):,}")

    if not np.isfinite(phi).all():
        raise SystemExit("non-finite values in Phi — check for patients with empty sequences")
    np.savez(run_dir / "phi.npz", patient_id=cohort["patient_id"].astype(str).to_numpy(),
             phi=phi, split=split, p_full=p_full)
    _log(f"wrote {run_dir / 'phi.npz'}  ({phi.shape[0]:,} x {phi.shape[1]}, "
         f"{(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
