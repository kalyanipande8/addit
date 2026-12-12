"""Part 1 — prediction: train the bibm_new transformer on the AKI cohort.

    python scripts/aki_ddi/train_transformer.py                       # kidney failure
    python scripts/aki_ddi/train_transformer.py --outcome nonrecovery

Same model and training recipe as bibm_new (CausalDDITransformer, 128-d, 4 heads, 2 layers,
focal loss alpha 0.75 / gamma 2, AdamW lr 1e-3), retrained from scratch because the
vocabulary, static features and outcome all differ from the dialysis cohort. The bibm_new
target was dialysis within two years after the blanking window; its analogue here is
``kidney_failure`` (dialysis/ESRD in days 90-820), trained among patients at risk for it.

Split: 70/10/20 train/validation/test, stratified on the outcome, fixed seed. The vocabulary
and static-feature standardization use the training split only. Validation PR-AUC picks the
best epoch — PR-AUC rather than AUROC because, as in the BIBM paper, the positive class is
rare enough that AUROC flatters a model that misses most cases.

Writes to <out>/transformer/<outcome>/: model.pt (weights + everything encode_phi.py needs to
rebuild identical inputs), metrics.json, split.npy (per cohort row: 0 train, 1 val, 2 test,
-1 not at risk) and test_predictions.csv.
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
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tx_data as D  # noqa: E402
from tx_model import CausalDDITransformer, FocalLoss  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_split(y: np.ndarray, at_risk: np.ndarray, seed: int) -> np.ndarray:
    split = np.full(len(y), -1, dtype=np.int8)
    rng = np.random.default_rng(seed)
    for cls in (0, 1):
        idx = np.flatnonzero(at_risk & (y == cls))
        rng.shuffle(idx)
        n_tr, n_va = int(0.7 * len(idx)), int(0.1 * len(idx))
        split[idx[:n_tr]] = 0
        split[idx[n_tr:n_tr + n_va]] = 1
        split[idx[n_tr + n_va:]] = 2
    return split


@torch.no_grad()
def predict(model, loader, device, mask_treatment=False):
    model.eval()
    ps, ys, ids = [], [], []
    for b in loader:
        logit = D.forward(model, b, device, mask_treatment=mask_treatment).squeeze(-1)
        ps.append(torch.sigmoid(logit.float()).cpu().numpy())
        ys.append(b["y"].numpy())
        ids.append(b["idx"].numpy())
    return np.concatenate(ids), np.concatenate(ys), np.concatenate(ps)


def metrics(y, p) -> dict:
    return {"n": int(len(y)), "prevalence": float(y.mean()),
            "auroc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", type=Path, default=OUT_DIR / "aki_ddi_cohort.parquet")
    ap.add_argument("--seq_dir", type=Path, default=OUT_DIR / "sequences")
    ap.add_argument("--out", type=Path, default=OUT_DIR / "transformer")
    ap.add_argument("--outcome", default="kidney_failure")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--focal_alpha", type=float, default=0.75)
    ap.add_argument("--focal_gamma", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--min_freq", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N cohort rows (smoke test)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    cohort = pd.read_parquet(args.cohort)
    seqs = D.Sequences(args.seq_dir)
    if len(seqs.patient_id) != len(cohort) or not (seqs.patient_id == cohort["patient_id"].astype(str).to_numpy()).all():
        raise SystemExit("sequences and cohort are not aligned — rebuild sequences from this cohort")
    if args.limit:
        cohort = cohort.iloc[:args.limit].reset_index(drop=True)

    y = cohort[f"y_{args.outcome}"].to_numpy().astype(np.int64)
    at_risk = cohort[f"atrisk_{args.outcome}"].astype(bool).to_numpy()
    split = make_split(y, at_risk, args.seed)
    tr, va, te = (np.flatnonzero(split == k) for k in (0, 1, 2))
    _log(f"{args.outcome}: {at_risk.sum():,} at risk, {y[at_risk].sum():,} events "
         f"({100 * y[at_risk].mean():.2f}%) | train {len(tr):,} val {len(va):,} test {len(te):,}")

    cols = D.static_columns(cohort.columns)
    static, stats = D.build_static(cohort, cols, split == 0)
    luts = seqs.lookup_tables(tr, args.min_freq)
    # A modality can be empty (no procedures recorded, or none above min_freq); the model
    # then sees only padding there, which its attention mask ignores.
    sizes = {m: int(luts[m].max()) if luts[m].size else 0 for m in D.MODS}
    _log(f"static features: {static.shape[1]} | vocab (min_freq {args.min_freq}, train only): "
         + ", ".join(f"{m} {sizes[m]:,}" for m in D.MODS))

    collate = D.Collate(seqs, luts, static, y)
    mk = lambda idx, shuffle: DataLoader(idx, batch_size=args.batch_size, shuffle=shuffle,
                                         collate_fn=collate, num_workers=args.workers)
    train_loader, val_loader, test_loader = mk(tr, True), mk(va, False), mk(te, False)

    model = CausalDDITransformer(
        num_drugs=1, num_diag=sizes["dx"], num_proc=sizes["px"], d_model=args.hidden,
        num_heads=args.heads, num_layers=args.layers, dropout=args.dropout,
        static_dim=static.shape[1], num_ingr=sizes["med"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = FocalLoss(alpha=args.focal_alpha, gamma=args.focal_gamma)

    run_dir = args.out / args.outcome
    run_dir.mkdir(parents=True, exist_ok=True)
    best, history = -1.0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for b in train_loader:
            logit = D.forward(model, b, device, mask_treatment=False).squeeze(-1)
            loss = loss_fn(logit, b["y"].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + float(loss), nb + 1
            if nb % 500 == 0:
                _log(f"  epoch {ep} step {nb}/{len(train_loader)} loss {tot / nb:.4f}")
        _, yv, pv = predict(model, val_loader, device)
        m = metrics(yv, pv)
        history.append({"epoch": ep, "train_loss": tot / max(nb, 1), **{f"val_{k}": v for k, v in m.items()}})
        _log(f"epoch {ep}: loss {tot / max(nb, 1):.4f} | val AUROC {m['auroc']:.4f} "
             f"PR-AUC {m['pr_auc']:.4f} ({(time.time() - t0) / 60:.1f} min)")
        if m["pr_auc"] > best:
            best = m["pr_auc"]
            torch.save({"state_dict": model.state_dict(),
                        "config": {"num_drugs": 1, "num_diag": sizes["dx"], "num_proc": sizes["px"],
                                   "d_model": args.hidden, "num_heads": args.heads,
                                   "num_layers": args.layers, "dropout": args.dropout,
                                   "static_dim": int(static.shape[1]), "num_ingr": sizes["med"]},
                        "luts": luts, "static_cols": cols, "static_stats": stats,
                        "outcome": args.outcome, "epoch": ep, "args": vars(args) | {
                            "cohort": str(args.cohort), "seq_dir": str(args.seq_dir), "out": str(args.out)}},
                       run_dir / "model.pt")

    ck = torch.load(run_dir / "model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    ids, yt, pt = predict(model, test_loader, device)
    test = metrics(yt, pt)
    _log(f"TEST (best epoch {ck['epoch']}): AUROC {test['auroc']:.4f}  PR-AUC {test['pr_auc']:.4f}  "
         f"Brier {test['brier']:.4f}  prevalence {test['prevalence']:.4f}")

    np.save(run_dir / "split.npy", split)
    pd.DataFrame({"patient_id": cohort["patient_id"].to_numpy()[ids], "y": yt, "p": pt}) \
        .to_csv(run_dir / "test_predictions.csv", index=False)
    (run_dir / "metrics.json").write_text(json.dumps(
        {"outcome": args.outcome, "best_epoch": ck["epoch"], "test": test, "history": history}, indent=2))
    _log(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
