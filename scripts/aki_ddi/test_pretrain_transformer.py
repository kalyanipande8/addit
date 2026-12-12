"""Check the pretrained encoder, and the causal estimator started from it, on synthetic data.

    python scripts/aki_ddi/test_pretrain_transformer.py [--work <dir>]

  1. token_states, the per-position states the masked-code objective reads, is the vendored
     encoder's own computation: mean-pooled, plus the static projection, it equals the
     encoder's pooled representation.
  2. On hand-made sequences where each patient's diagnoses come from one of four clusters of ten
     codes, pretraining learns the clusters: held-out accuracy on masked diagnoses well above
     the 1 in 40 a frequency-only guess gets. The saved encoder holds the vocabulary, the
     held-out rows and only encoder weights; a modality without codes (procedures) is handled.
  3. A run stopped by its time budget resumes from its checkpoint rather than starting over, and
     a finished run is not redone.
  4. On the synthetic cohort (planted NSAID x RAAS interaction +0.05), the causal estimator with
     --pretrained builds its encoder from the pretrained weights, runs end to end, and its
     interval covers the planted interaction; an encoder pretrained on other sequences is refused.
  5. Dose-weighted pretraining (--dose): a masked medication position loses its dose weight (1),
     the others keep theirs; --dose refuses sequences without weights; the encoder records the
     setting; fine-tuning refuses a dose encoder with plain tokens and a plain encoder with
     --dose_tokens, and runs end to end when both use dose weights.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tx_data as D  # noqa: E402
from pretrain_transformer import ENCODER_KEYS, masked_batch, token_states  # noqa: E402
from test_transformer_pipeline import make_seq_cache  # noqa: E402
from tx_causal import load_pretrained, pretrained_encoder  # noqa: E402
from tx_model import CausalDDITransformer  # noqa: E402

PY = sys.executable
PLANTED = 0.05


def run(cmd) -> str:
    print("+", " ".join(str(c) for c in cmd[1:4]), "...", flush=True)
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-4000:], r.stderr[-4000:])
        raise SystemExit(f"command failed: {cmd[1]}")
    return r.stdout


def is_refused(cmd, needle: str) -> bool:
    """True when the command fails and says ``needle``."""
    print("+", " ".join(str(c) for c in cmd[1:4]), "... (expected to be refused)", flush=True)
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    return r.returncode != 0 and needle in (r.stdout + r.stderr)


def with_dose_weights(src: Path, dst: Path, seed: int = 5) -> None:
    """A copy of build_sequences.py output whose medication tokens carry dose weights, as
    build_sequences.py --dose writes them (here random, 0.5-1.5)."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file():
            (dst / f.name).write_bytes(f.read_bytes())
    z = dict(np.load(dst / "med.npz", allow_pickle=True))
    z["dose_w"] = np.random.default_rng(seed).uniform(0.5, 1.5, size=len(z["codes"])).astype(np.float32)
    np.savez(dst / "med.npz", **z)


def check(cond: bool, msg: str, failures: list[str]) -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        failures.append(msg)


def write_cluster_sequences(seq_dir: Path, n: int, seed: int = 3) -> None:
    """Sequences in build_sequences.py's format: diagnoses are 5 of the 10 codes of the patient's
    cluster (4 clusters, 40 codes), medications 1-3 of 6 codes at random, no procedures."""
    rng = np.random.default_rng(seed)
    seq_dir.mkdir(parents=True, exist_ok=True)
    np.save(seq_dir / "patient_id.npy", np.array([f"P{i}" for i in range(n)], dtype=object), allow_pickle=True)

    def save(name, per_patient, vocab):
        off = np.concatenate([[0], np.cumsum([len(c) for c in per_patient])]).astype(np.int64)
        codes = np.concatenate(per_patient).astype(np.int64) if off[-1] else np.zeros(0, np.int64)
        rel = -rng.integers(0, 365, size=len(codes)).astype(np.int16)
        np.savez(seq_dir / f"{name}.npz", offsets=off, codes=codes, rel=rel, vocab=np.array(vocab, dtype=object))

    cluster = rng.integers(0, 4, size=n)
    save("dx", [10 * k + rng.choice(10, size=5, replace=False) for k in cluster], [f"D{i}" for i in range(40)])
    save("px", [np.zeros(0, np.int64) for _ in range(n)], [])
    save("med", [rng.choice(6, size=rng.integers(1, 4), replace=False) for _ in range(n)], [f"M{i}" for i in range(6)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=None)
    args = ap.parse_args()
    w = args.work or Path(tempfile.mkdtemp(prefix="aki_pretrain_test_"))
    w.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    print("1. token states are the encoder's own")
    pairs = w / "cluster_sequences"
    write_cluster_sequences(pairs, 6000)
    seqs = D.Sequences(pairs)
    luts = seqs.lookup_tables(np.arange(6000), 1)
    static = np.random.default_rng(0).normal(size=(6000, 3)).astype(np.float32)
    batch = D.Collate(seqs, luts, static, None)(np.arange(32))
    enc = CausalDDITransformer(num_drugs=1, num_diag=41, num_proc=1, d_model=16, num_heads=2, num_layers=2,
                               dropout=0.1, static_dim=3, num_ingr=7).eval()
    cpu = torch.device("cpu")
    with torch.no_grad():
        z = D.forward(enc, batch, cpu, mask_treatment=False, return_repr=True)
        st = token_states(enc, batch, cpu)
        x = torch.cat([st[m] for m in D.MODS], 1)
        keep = torch.cat([batch[m] != 0 for m in D.MODS], 1).float().unsqueeze(2)
        pooled = (x * keep).sum(1) / (keep.sum(1) + 1e-9) + enc.static_proj(batch["static"])
    check(torch.allclose(z, pooled, atol=1e-5), f"mean-pooled token states equal the pooled representation "
          f"(max difference {float((z - pooled).abs().max()):.2e})", failures)

    print("2. pretraining learns the structure")
    small = ["--hidden", "32", "--heads", "2", "--layers", "2", "--min_freq", "1", "--workers", "0",
             "--batch_size", "64", "--warmup_steps", "20", "--lr", "3e-3", "--val_frac", "0.1"]
    run([PY, HERE / "pretrain_transformer.py", "--seq_dir", pairs, "--out", w / "pre_clusters",
         "--max_epochs", "30", "--patience", "30", *small])
    hist = pd.read_csv(w / "pre_clusters" / "history.csv")
    best = hist.loc[hist["val_loss"].idxmin()]
    check(best["val_acc_dx"] > 0.08 and best["val_loss_dx"] < np.log(40) - 0.7,
          f"masked diagnoses: held-out accuracy {best['val_acc_dx']:.3f} (frequency-only 0.025), loss "
          f"{best['val_loss_dx']:.2f} (frequency-only {np.log(40):.2f})", failures)
    pre = torch.load(w / "pre_clusters" / "encoder.pt", weights_only=False)
    check(all(k.startswith(ENCODER_KEYS) for k in pre["state"]) and "static_proj.weight" not in pre["state"]
          and len(pre["val_rows"]) == 600 and pre["n_codes"] == {"dx": 40, "px": 0, "med": 6}
          and pre["sizes"]["dx"] == 41 and int(pre["epoch"]) == int(best["epoch"]),
          "the saved encoder: encoder weights only, the best epoch, 40 + 0 + 6 codes plus mask ids, 600 held out",
          failures)

    print("3. resuming")
    out = run([PY, HERE / "pretrain_transformer.py", "--seq_dir", pairs, "--out", w / "pre_resume",
               "--max_epochs", "3", "--patience", "3", "--time_budget_min", "1e-6", *small])
    first = pd.read_csv(w / "pre_resume" / "history.csv")
    check(len(first) == 1 and "time budget" in out and not (w / "pre_resume" / "done.json").exists(),
          "a run out of time stops after its first epoch, unfinished", failures)
    out = run([PY, HERE / "pretrain_transformer.py", "--seq_dir", pairs, "--out", w / "pre_resume",
               "--max_epochs", "3", "--patience", "3", *small])
    hist = pd.read_csv(w / "pre_resume" / "history.csv")
    check("resumed after epoch 1" in out and list(hist["epoch"]) == [1, 2, 3]
          and np.isclose(hist.loc[0, "val_loss"], first.loc[0, "val_loss"])
          and (w / "pre_resume" / "done.json").exists(),
          "the rerun resumes at epoch 2, keeps epoch 1 as it was, and finishes", failures)
    out = run([PY, HERE / "pretrain_transformer.py", "--seq_dir", pairs, "--out", w / "pre_resume",
               "--max_epochs", "3", "--patience", "3", *small])
    check("already finished" in out, "a finished run is not redone", failures)

    print("4. the causal estimator from the pretrained encoder")
    run([PY, HERE / "make_synthetic_cache.py", "--cache", w / "e2e", "--n", "20000"])
    run([PY, HERE / "build_aki_cohort.py", "--cache", w / "e2e", "--out", w / "e2e" / "cohort.parquet"])
    cohort = pd.read_parquet(w / "e2e" / "cohort.parquet")
    make_seq_cache(cohort, w / "e2e", w / "tx")
    run([PY, HERE / "build_sequences.py", "--cache", w / "tx" / "cache", "--cohort", w / "e2e" / "cohort.parquet",
         "--out_dir", w / "tx" / "sequences"])
    run([PY, HERE / "pretrain_transformer.py", "--seq_dir", w / "tx" / "sequences", "--out", w / "pre_cohort",
         "--hidden", "32", "--heads", "2", "--layers", "1", "--min_freq", "1", "--workers", "0",
         "--max_epochs", "2", "--warmup_steps", "20"])
    cohort_seqs = D.Sequences(w / "tx" / "sequences")
    pre = load_pretrained(w / "pre_cohort" / "encoder.pt", cohort_seqs)
    enc = pretrained_encoder(pre, static_dim=5, dropout=0.1)
    check(torch.equal(enc.diag_emb.weight.detach(), pre["state"]["diag_emb.weight"])
          and torch.equal(enc.layers[0].W_q.weight.detach(), pre["state"]["layers.0.W_q.weight"])
          and enc.static_proj.in_features == 5,
          "a causal model's encoder starts from the pretrained weights, with its own static projection", failures)
    try:
        load_pretrained(w / "pre_clusters" / "encoder.pt", cohort_seqs)
        refused = False
    except SystemExit:
        refused = True
    check(refused, "an encoder pretrained on other sequences is refused", failures)

    tables = w / "tables"
    out = run([PY, HERE / "run_transformer_causal.py", "--target", "NSAID:RAAS", "--outcome_groups", "kidney_failure",
               "--cohort", w / "e2e" / "cohort.parquet", "--seq_dir", w / "tx" / "sequences",
               "--groups", HERE.parents[1] / "aki_ddi_ingredient_groups.json", "--tables", tables,
               "--pretrained", w / "pre_cohort" / "encoder.pt", "--encoder_lr", "1e-3", "--epochs", "4",
               "--patience", "1", "--workers", "0"])
    r = pd.read_csv(tables / "by_target" / "tx_pairs__NSAID_x_RAAS.csv").set_index("outcome").loc["kidney_failure"]
    check("pretrained encoder" in out and r["encoder"] == "pretrained" and bool(r["ddi_ate_lo"] <= PLANTED <= r["ddi_ate_hi"]),
          f"NSAID x RAAS from the pretrained encoder: {r['ddi_ate']:+.4f} [{r['ddi_ate_lo']:+.4f}, "
          f"{r['ddi_ate_hi']:+.4f}] covers the planted {PLANTED:+.2f}", failures)

    print("5. dose-weighted pretraining")
    with_dose_weights(pairs, w / "cluster_sequences_dose")
    dseqs = D.Sequences(w / "cluster_sequences_dose")
    dbatch = D.Collate(dseqs, luts, static, None, dose=True)(np.arange(64))
    gen = torch.Generator().manual_seed(1)
    b, labels = masked_batch(dbatch, {"dx": 40, "px": 0, "med": 6}, gen, cpu)
    chosen, real = labels["med"] > 0, dbatch["med"] > 0
    check(bool(chosen.any()) and bool((b["med_w"][chosen] == 1).all())
          and torch.equal(b["med_w"][real & ~chosen], dbatch["med_w"][real & ~chosen])
          and not bool((dbatch["med_w"][chosen] == 1).all()),
          f"masked medication positions get weight 1 ({int(chosen.sum())} of {int(real.sum())}), the others keep theirs",
          failures)
    check(is_refused([PY, HERE / "pretrain_transformer.py", "--seq_dir", pairs, "--out", w / "pre_nodose",
                   "--max_epochs", "1", "--dose", *small], "no medication dose weights"),
          "--dose on sequences without dose weights is refused", failures)
    run([PY, HERE / "pretrain_transformer.py", "--seq_dir", w / "cluster_sequences_dose", "--out", w / "pre_dose_clusters",
         "--max_epochs", "2", "--patience", "2", "--dose", *small])
    pre_d = torch.load(w / "pre_dose_clusters" / "encoder.pt", weights_only=False)
    check(pre_d["config"].get("dose") is True and pre["config"].get("dose") is False
          and (w / "pre_dose_clusters" / "done.json").exists(),
          "the dose encoder records dose=True and the plain one dose=False", failures)

    with_dose_weights(w / "tx" / "sequences", w / "tx" / "sequences_dose")
    run([PY, HERE / "pretrain_transformer.py", "--seq_dir", w / "tx" / "sequences_dose", "--out", w / "pre_cohort_dose",
         "--hidden", "32", "--heads", "2", "--layers", "1", "--min_freq", "1", "--workers", "0",
         "--max_epochs", "2", "--warmup_steps", "20", "--dose"])
    causal = [PY, HERE / "run_transformer_causal.py", "--target", "NSAID:RAAS", "--outcome_groups", "kidney_failure",
              "--cohort", w / "e2e" / "cohort.parquet", "--groups", HERE.parents[1] / "aki_ddi_ingredient_groups.json",
              "--encoder_lr", "1e-3", "--epochs", "2", "--patience", "1", "--workers", "0"]
    check(is_refused([*causal, "--seq_dir", w / "tx" / "sequences", "--tables", w / "t_mix1",
                   "--pretrained", w / "pre_cohort_dose" / "encoder.pt"], "pretrained with dose-weighted"),
          "a dose-pretrained encoder fine-tuned without --dose_tokens is refused", failures)
    check(is_refused([*causal, "--seq_dir", w / "tx" / "sequences_dose", "--tables", w / "t_mix2", "--dose_tokens",
                   "--pretrained", w / "pre_cohort" / "encoder.pt"], "pretrained without dose-weighted"),
          "a plain encoder fine-tuned with --dose_tokens is refused", failures)
    out = run([*causal, "--seq_dir", w / "tx" / "sequences_dose", "--tables", w / "t_dose", "--dose_tokens",
               "--pretrained", w / "pre_cohort_dose" / "encoder.pt"])
    r = pd.read_csv(w / "t_dose" / "by_target" / "tx_pairs__NSAID_x_RAAS.csv").set_index("outcome").loc["kidney_failure"]
    check("pretrained encoder" in out and r["encoder"] == "pretrained" and bool(r["dose_tokens"])
          and np.isfinite(r["ddi_ate"]),
          f"dose encoder + --dose_tokens runs end to end: NSAID x RAAS {r['ddi_ate']:+.4f} "
          f"[{r['ddi_ate_lo']:+.4f}, {r['ddi_ate_hi']:+.4f}] (planted {PLANTED:+.2f})", failures)

    print()
    if failures:
        print(f"FAIL — {len(failures)} check(s)")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
