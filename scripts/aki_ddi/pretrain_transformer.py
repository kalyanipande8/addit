"""Pretrain the transformer encoder once, on every cohort patient's history (self-supervised).

    python scripts/aki_ddi/pretrain_transformer.py                     # resumes from its checkpoint
    python scripts/aki_ddi/pretrain_transformer.py --limit 20000 --max_epochs 1    # smoke test

The causal estimator (tx_causal.py) trains one small transformer per target, seed and
cross-fitting fold, from random weights, for a few epochs. This trains the encoder once, on the
whole cohort, until it stops improving; run_transformer_causal.py --pretrained then starts every
causal model from it and fine-tunes it together with that model's heads, cross-fitted as before.

Objective: masked code modeling, as in BERT (Devlin et al., 2019) and its EHR versions (BEHRT,
Med-BERT). In each patient's diagnosis, procedure and medication sequences 15% of the codes are
chosen; 80% of those become a mask token, 10% a random code and 10% stay as they are, and the
encoder predicts the original codes at the chosen positions through an output layer tied to its
code embeddings.

What it learns from: the sequences build_sequences.py writes (codes on or before the index day
only), with the medication-status codes masked exactly as the causal models mask them. No
outcome, at-risk flag, exposure flag or static feature enters, so no patient's outcome informs
the encoder that the cross-fitted causal heads are later evaluated with. A random --val_frac of
patients is held out to decide when to stop and is never trained on; their row indices are saved
with the encoder.

Vocabulary: the codes carried by at least --min_freq patients, fixed here for every causal model
that starts from this encoder, plus one mask id per modality. The architecture is the causal
models' own (CausalDDITransformer, by default their size), so fine-tuning costs what training
from scratch costs now.

Training: AdamW, linear warm-up then cosine decay over --max_epochs, bfloat16 autocast where the
GPU supports it. After every epoch the held-out loss is computed under a fixed masking, a
checkpoint is written and the best encoder so far is saved; training stops when the held-out
loss has not improved for --patience epochs, or at --max_epochs. A rerun resumes from the
checkpoint, and --time_budget_min stops cleanly before a Slurm time limit
(21_pretrain_transformer.slurm resubmits itself until done.json appears).

--dose pretrains on dose-weighted medication tokens, as run_transformer_causal.py --dose_tokens
fine-tunes (sequences from build_sequences.py --dose, e.g. --seq_dir <out>/sequences_dose): each
medication embedding is scaled by its token's dose weight. A chosen (masked) position keeps weight
1, so its dose cannot hint at the code to be predicted. The encoder records the setting, and
fine-tuning refuses to mix a dose-pretrained encoder with plain tokens or the reverse.

Writes to --out (default <out>/transformer/pretrained/): encoder.pt (the best encoder's weights,
vocabulary, settings and held-out rows; what --pretrained reads), checkpoint.pt (resume state),
history.csv (per epoch: training and held-out loss, held-out accuracy by modality), done.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tx_data as D  # noqa: E402
from tx_causal import mask_status_codes  # noqa: E402
from tx_model import CausalDDITransformer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AKI_DDI_OUT", ROOT))
MASK_P, MASK_TOKEN, RANDOM_TOKEN = 0.15, 0.8, 0.1
EMB = {"dx": "diag_emb", "px": "proc_emb", "med": "ingr_emb"}
TYPE = {"dx": 0, "px": 1, "med": 3}            # CausalDDITransformer's type ids (2 is the unused drug slot)
# The encoder parameters handed to the causal models. Their static projection, the unused drug
# slot, the pair projection and the S-learner head stay theirs to train.
ENCODER_KEYS = ("diag_emb.", "proc_emb.", "ingr_emb.", "type_emb.", "pos_encoder", "layers.", "norms.", "ffns.")
CONFIG_KEYS = ("hidden", "heads", "layers", "dropout", "min_freq", "val_frac", "seed", "dose")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def vocab_hash(vocab) -> str:
    """Fingerprint of a modality's global code list, so an encoder is only used on the sequences
    whose code ids it was trained with."""
    return hashlib.sha1("\n".join(np.asarray(vocab).astype(str)).encode()).hexdigest()


def token_states(enc: CausalDDITransformer, batch: dict, device) -> dict:
    """Per-token states, computed exactly as CausalDDITransformer.forward computes them before it
    pools (the vendored class returns only the pooled representation; the masked-code objective
    needs every position). Split by modality: {"dx": [B, Ld, H], "px": [B, Lp, H], "med": [B, Lm, H]}."""
    seqs = {m: batch[m].to(device) for m in D.MODS}
    parts = []
    for m in D.MODS:
        s = seqs[m]
        e = getattr(enc, EMB[m])(s)
        if m == "med" and batch.get("med_w") is not None:
            e = e * batch["med_w"].to(device).unsqueeze(-1)
        e = enc.input_dropout(e + enc.type_emb(torch.full_like(s, TYPE[m])))
        parts.append(e + enc.pos_encoder[:, :s.size(1), :])
    x = torch.cat(parts, dim=1)
    mask = torch.cat([seqs[m] != 0 for m in D.MODS], dim=1)
    for attn, norm, ffn in zip(enc.layers, enc.norms, enc.ffns):
        x = norm(attn(x, mask=mask) + x)
        x = norm(ffn(x) + x)
    out, start = {}, 0
    for m in D.MODS:
        out[m] = x[:, start:start + seqs[m].size(1)]
        start += seqs[m].size(1)
    return out


def corrupt(tok: torch.Tensor, n_codes: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """BERT masking of one modality's padded ids [B, L] (0 padding, 1..n_codes codes, n_codes + 1
    the mask id): the corrupted ids, and the labels (the original id where chosen, else -1)."""
    chosen = (tok > 0) & (torch.rand(tok.shape, generator=gen, device=tok.device) < MASK_P)
    v = torch.rand(tok.shape, generator=gen, device=tok.device)
    out = tok.clone()
    out[chosen & (v < MASK_TOKEN)] = n_codes + 1
    rnd = chosen & (v >= MASK_TOKEN) & (v < MASK_TOKEN + RANDOM_TOKEN)
    if bool(rnd.any()):
        out[rnd] = torch.randint(1, n_codes + 1, (int(rnd.sum()),), generator=gen, device=tok.device)
    return out, torch.where(chosen, tok, torch.full_like(tok, -1))


class MaskedCodeModel(nn.Module):
    """The encoder, and per modality an output transform and a decoder tied to its code
    embeddings (rows 1..n_codes + 1: the codes and the mask id; never the padding row)."""

    def __init__(self, enc: CausalDDITransformer, hidden: int, n_codes: dict):
        super().__init__()
        self.enc = enc
        self.transform = nn.ModuleDict({m: nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden))
                                        for m in D.MODS})
        self.bias = nn.ParameterDict({m: nn.Parameter(torch.zeros(n_codes[m] + 1)) for m in D.MODS})

    def forward(self, batch: dict, labels: dict, device) -> dict:
        """Per modality: summed cross-entropy over the chosen positions, their number, and how many
        the top prediction got right."""
        states = token_states(self.enc, batch, device)
        out = {}
        for m in D.MODS:
            pick = labels[m] > 0
            if not bool(pick.any()):
                out[m] = (states[m].sum() * 0.0, 0, 0)
                continue
            h = self.transform[m](states[m][pick])
            logits = (h @ getattr(self.enc, EMB[m]).weight[1:].t() + self.bias[m]).float()
            target = labels[m][pick] - 1
            out[m] = (F.cross_entropy(logits, target, reduction="sum"), int(pick.sum()),
                      int((logits.argmax(1) == target).sum()))
        return out


def masked_batch(batch: dict, n_codes: dict, gen: torch.Generator, device) -> tuple[dict, dict]:
    b, labels = dict(batch), {}
    for m in D.MODS:
        b[m], labels[m] = corrupt(batch[m].to(device), n_codes[m], gen)
    if batch.get("med_w") is not None:
        # A chosen medication position keeps weight 1: its dose must not hint at the code to predict.
        w = batch["med_w"].to(device).clone()
        w[labels["med"] > 0] = 1.0
        b["med_w"] = w
    return b, labels


def evaluate(model, loader, n_codes, device, amp, seed: int) -> dict:
    """Held-out loss and accuracy under the same masking every epoch (a fixed generator seed)."""
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    tot = {m: [0.0, 0, 0] for m in D.MODS}
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        for batch in loader:
            b, labels = masked_batch(batch, n_codes, gen, device)
            for m, (loss, n, hit) in model(b, labels, device).items():
                tot[m][0] += float(loss)
                tot[m][1] += n
                tot[m][2] += hit
    n_all = sum(t[1] for t in tot.values())
    res = {"val_loss": sum(t[0] for t in tot.values()) / max(n_all, 1)}
    for m, (loss, n, hit) in tot.items():
        res[f"val_loss_{m}"] = loss / max(n, 1)
        res[f"val_acc_{m}"] = hit / max(n, 1)
    return res


def lr_lambda(warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        frac = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac))      # cosine down to 10%
    return f


def save_encoder(path: Path, model: MaskedCodeModel, args, luts: dict, n_codes: dict, vocab: dict,
                 val_rows: np.ndarray, n_train: int, epoch: int, metrics: dict) -> None:
    state = {k: v.detach().cpu() for k, v in model.enc.state_dict().items() if k.startswith(ENCODER_KEYS)}
    torch.save({"state": state, "config": {k: getattr(args, k) for k in CONFIG_KEYS},
                "n_codes": n_codes, "sizes": {m: n_codes[m] + 1 for m in D.MODS},   # +1: the mask id
                "luts": {m: torch.from_numpy(luts[m]) for m in D.MODS},
                "vocab_len": {m: len(vocab[m]) for m in D.MODS}, "vocab_hash": {m: vocab_hash(vocab[m]) for m in D.MODS},
                "status_codes_masked": True, "val_rows": torch.from_numpy(val_rows), "n_train": n_train,
                "epoch": epoch, "metrics": metrics}, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq_dir", type=Path, default=OUT_DIR / "sequences")
    ap.add_argument("--out", type=Path, default=OUT_DIR / "transformer" / "pretrained")
    ap.add_argument("--hidden", type=int, default=128, help="Model width (the causal models' default)")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--max_epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=3, help="Stop after this many epochs without a better held-out loss")
    ap.add_argument("--min_freq", type=int, default=5, help="Keep codes carried by at least this many patients")
    ap.add_argument("--val_frac", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dose", action="store_true",
                    help="Weight medication tokens by recorded dose (sequences from build_sequences.py --dose)")
    ap.add_argument("--time_budget_min", type=float, default=0,
                    help="Stop (resumably) before starting an epoch that would end after this many minutes")
    ap.add_argument("--limit", type=int, default=0, help="Use only the first N cohort rows (smoke test)")
    ap.add_argument("--restart", action="store_true", help="Ignore an existing checkpoint and start over")
    args = ap.parse_args()
    t_start = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    ckpt_path, enc_path, done_path = args.out / "checkpoint.pt", args.out / "encoder.pt", args.out / "done.json"
    if done_path.exists() and not args.restart:
        _log(f"already finished ({done_path}); --restart to train again")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    _log(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)}), bfloat16 {'on' if amp else 'off'}"
                                if device.type == "cuda" else ""))
    torch.manual_seed(args.seed)

    seqs = D.Sequences(args.seq_dir)
    if args.dose and "med" not in seqs.dose:
        raise SystemExit(f"{args.seq_dir} has no medication dose weights — build it with build_sequences.py --dose")
    n = len(seqs.patient_id) if not args.limit else min(args.limit, len(seqs.patient_id))
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    n_val = max(1, int(round(args.val_frac * n)))
    val_rows, train_rows = np.sort(perm[:n_val]), np.sort(perm[n_val:])
    vocab = {m: seqs.arr[m][3] for m in D.MODS}
    _log(f"{n:,} patients: {len(train_rows):,} to train on, {len(val_rows):,} held out")
    base = seqs.lookup_tables(np.arange(n), args.min_freq)
    n_codes = {m: int(base[m].max()) if base[m].size else 0 for m in D.MODS}
    luts = mask_status_codes(base, seqs)
    _log("vocabulary: " + ", ".join(f"{m} {n_codes[m]:,} codes ({int((luts[m] > 0).sum()):,} after the "
                                    f"medication-status codes)" for m in D.MODS))

    enc = CausalDDITransformer(num_drugs=1, num_diag=n_codes["dx"] + 1, num_proc=n_codes["px"] + 1,
                               d_model=args.hidden, num_heads=args.heads, num_layers=args.layers,
                               dropout=args.dropout, static_dim=0, num_ingr=n_codes["med"] + 1)
    model = MaskedCodeModel(enc, args.hidden, n_codes).to(device)
    _log(f"encoder: {args.hidden}-d, {args.heads} heads, {args.layers} layers; "
         f"{sum(p.numel() for p in model.parameters()):,} parameters with the decoders"
         + ("; medication tokens weighted by dose" if args.dose else ""))
    collate = D.Collate(seqs, luts, np.zeros((len(seqs.patient_id), 0), np.float32), None, dose=args.dose)
    loader = lambda rows, shuffle, g=None: DataLoader(  # noqa: E731
        rows, batch_size=args.batch_size, shuffle=shuffle, generator=g, collate_fn=collate,
        num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=False)
    steps = math.ceil(len(train_rows) / args.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(args.warmup_steps, steps * args.max_epochs))

    epoch, best, bad, history = 0, np.inf, 0, []
    if ckpt_path.exists() and not args.restart:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        # .get: checkpoints from before --dose existed carry no "dose" key (they were plain).
        changed = {k: (ck["config"].get(k, False), getattr(args, k)) for k in CONFIG_KEYS
                   if ck["config"].get(k, False) != getattr(args, k)}
        if changed or ck["n"] != n:
            raise SystemExit(f"the checkpoint was trained with other settings {changed or {'n': (ck['n'], n)}}; "
                             "rerun with --restart to start over")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        epoch, best, bad, history = ck["epoch"], ck["best"], ck["bad"], ck["history"]
        torch.set_rng_state(ck["torch_rng"])
        _log(f"resumed after epoch {epoch} (best held-out loss {best:.4f}, {bad} epoch(s) without improvement)")

    val_loader = loader(val_rows, False)
    epoch_min = np.mean([h["minutes"] for h in history]) if history else 0.0
    finished, ran = False, 0
    while not finished:
        if epoch >= args.max_epochs or bad >= args.patience:
            finished = True
            break
        used = (time.time() - t_start) / 60
        # At least one epoch per run, so a resubmitted chain always makes progress.
        if args.time_budget_min and ran and used + 1.1 * epoch_min > args.time_budget_min:
            _log(f"time budget: {used:.0f} of {args.time_budget_min:.0f} min used and an epoch takes about "
                 f"{epoch_min:.0f}; stopping here, rerun to continue")
            break
        epoch, ran = epoch + 1, ran + 1
        model.train()
        t0, tot, n_tok = time.time(), 0.0, 0
        gen = torch.Generator(device=device).manual_seed(args.seed * 1000 + epoch)
        for batch in loader(train_rows, True, torch.Generator().manual_seed(args.seed * 1000 + epoch)):
            b, labels = masked_batch(batch, n_codes, gen, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                parts = model(b, labels, device)
            k = sum(p[1] for p in parts.values())
            if k == 0:
                continue
            loss = sum(p[0] for p in parts.values()) / k
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, n_tok = tot + float(loss) * k, n_tok + k
        ev = evaluate(model, val_loader, n_codes, device, amp, seed=args.seed)
        minutes = (time.time() - t0) / 60
        epoch_min = minutes if not history else 0.5 * (epoch_min + minutes)
        improved = ev["val_loss"] < best - 1e-4
        if improved:
            best, bad = ev["val_loss"], 0
        else:
            bad += 1
        row = {"epoch": epoch, "train_loss": tot / max(n_tok, 1), **ev, "lr": sched.get_last_lr()[0],
               "minutes": minutes, "best": improved}
        history.append(row)
        _log(f"epoch {epoch}: train {row['train_loss']:.4f}, held-out {ev['val_loss']:.4f} (accuracy dx "
             f"{ev['val_acc_dx']:.3f}, px {ev['val_acc_px']:.3f}, med {ev['val_acc_med']:.3f}), "
             f"{minutes:.1f} min" + (" — best so far" if improved else f" — {bad} without improvement"))
        if improved:
            save_encoder(enc_path, model, args, luts, n_codes, vocab, val_rows, len(train_rows), epoch, ev)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best": best, "bad": bad, "history": history, "n": n,
                    "config": {k: getattr(args, k) for k in CONFIG_KEYS}, "torch_rng": torch.get_rng_state()},
                   ckpt_path)
        pd.DataFrame(history).to_csv(args.out / "history.csv", index=False)

    if finished:
        why = "held-out loss stopped improving" if bad >= args.patience else f"reached {args.max_epochs} epochs"
        best_row = min(history, key=lambda h: h["val_loss"])
        done_path.write_text(json.dumps({"why": why, "epochs": epoch, "best_epoch": best_row["epoch"],
                                         "val_loss": best_row["val_loss"], "patients": n,
                                         "trained_on": len(train_rows), "held_out": len(val_rows)}, indent=1))
        _log(f"done: {why}; best epoch {best_row['epoch']} (held-out loss {best_row['val_loss']:.4f}) -> {enc_path}")


if __name__ == "__main__":
    main()
