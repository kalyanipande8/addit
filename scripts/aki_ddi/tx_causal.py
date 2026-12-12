"""Transformer causal estimator — the main estimator for single-drug and drug-pair effects.

Dragonnet-style (Shi, Blei & Veitch, NeurIPS 2019) on the vendored bibm_new encoder. A target
is one drug class (arms: unexposed / exposed) or a pair (arms: 00 / 10 / 01 / 11). For each
cross-fitting fold one model is trained:

    encoder  CausalDDITransformer with the target's medication tokens removed from its input;
             every other medication stays, as co-medication that can confound the target
    heads    a propensity head P(arm | history), and for each outcome one outcome head per arm
             -- plus one measurement head per arm when the outcome is observed only in
             re-tested patients (renal recovery)

Training the shared representation to predict treatment as well as outcome is what makes this
Dragonnet rather than a multi-arm T-learner: the representation is pushed to keep exactly the
information that confounds the treatment. The effect is then computed from the heads'
cross-fitted predictions with the same doubly-robust (AIPW) correction, positivity trimming,
bounds guard and influence-function intervals as the classical estimators
(ddi_estimator.py, single_estimator.py), and returned in their result dataclasses so the two
sit side by side. The heads' plug-in estimates are reported as the gcomp_* columns.

Also here: ``token_edit_predictions``, the counterfactual token-editing estimator of the AMIA
and BIBM papers (predict with the drug's tokens inserted and removed), kept as an ablation.
"""
from __future__ import annotations

import copy
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm
from torch.utils.data import DataLoader

import tx_data as D
from ddi_estimator import PairResult
from single_estimator import SingleResult
from tx_model import CausalDDITransformer


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class ArmHeads(nn.Module):
    """One small network per arm (Dragonnet gives each treatment arm its own outcome head)."""

    def __init__(self, d_model: int, n_arms: int, hidden: int = 64):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(),
                          nn.Linear(hidden, 1))
            for _ in range(n_arms)])

    def forward(self, z):
        return torch.cat([h(z) for h in self.heads], dim=1)          # [B, n_arms] logits


class DragonTransformer(nn.Module):
    def __init__(self, encoder: CausalDDITransformer, d_model: int, n_arms: int,
                 measured: list[bool], hidden: int = 64):
        super().__init__()
        self.encoder = encoder
        self.prop = nn.Linear(d_model, n_arms)                        # Dragonnet's propensity head
        self.out = nn.ModuleList([ArmHeads(d_model, n_arms, hidden) for _ in measured])
        self.meas = nn.ModuleList([ArmHeads(d_model, n_arms, hidden) if m else nn.Identity()
                                   for m in measured])
        self.measured = measured

    def forward(self, batch, device):
        z = D.forward(self.encoder, batch, device, mask_treatment=False, return_repr=True)
        out = [h(z) for h in self.out]
        meas = [h(z) if m else None for h, m in zip(self.meas, self.measured)]
        return self.prop(z), out, meas


# Codes that record medication use itself rather than the patient's condition: ICD-10 Z79.x /
# ICD-9 V58.6x ("long-term (current) use of" NSAIDs, oral hypoglycemics, insulin, ...) among
# diagnoses, and HCPCS J-codes (administered drugs: J3370 vancomycin, J9060 cisplatin, J1940
# furosemide, ...) among procedures. They restate exposure through another channel, so with a
# target's medication tokens hidden the model still read its treatment from them: the
# propensity head became near-certain and trimmed 25-35% of patients for kidney failure, versus
# about 5% for AIPW, which never sees them. Medication information reaches the model through
# the medication tokens, where the target is masked and every other drug stays.
STATUS_CODES = {
    # Z79 long-term drug use, V58.6 (ICD-9) the same; T36-T50 poisoning, adverse effect or
    # underdosing of a drug and ICD-9 E930-E949 adverse effects in therapeutic use; N14.0/N14.1
    # analgesic- and drug-induced nephropathy; Z51.1x chemotherapy encounter, Z92.21 and ICD-9
    # V58.1x / V87.41 chemotherapy history. All but Z79/V58.6 added 2026-11-27.
    "dx": re.compile(r"^(Z79|V586|T3[6-9]|T4\d|T50|E9[34]\d|N14[01]|Z511|Z9221|V581|V8741)"),
    # HCPCS Level II (a letter and 4 digits: J/Q/C/S drugs, G quality measures, ...), CPT
    # Category II (####F) and PLA (####U) codes, therapeutic drug assays 80140-80299,
    # chemotherapy administration 96401-96549, ICD-10-PCS introduction of an antineoplastic
    # (3E0..0.) and ICD-9 99.25. Until 2026-11-27 only J-codes.
    "px": re.compile(r"^([A-V]\d{4}|\d{4}[FU]|80(1[4-9]|2\d)\d|96(4\d|5[0-4])\d|3E0\w\w0\w|9925)$"),
}


def mask_status_codes(luts: dict, seqs: D.Sequences) -> dict:
    """Copy of the lookup tables with medication-status codes (STATUS_CODES) mapped to padding."""
    out = {m: lut.copy() for m, lut in luts.items()}
    for m, pattern in STATUS_CODES.items():
        vocab = np.asarray(seqs.arr[m][3]).astype(str)
        hit = np.array([bool(pattern.match(v.replace(".", "").strip().upper())) for v in vocab], dtype=bool)
        if hit.any():
            out[m][hit] = 0
    return out


def masked_luts(luts: dict, seqs: D.Sequences, drop_codes: set[str]) -> dict:
    """Copy of the lookup tables with the given medication codes mapped to padding (0), which
    the encoder excludes from attention and pooling — the target never reaches the model."""
    out = {m: lut.copy() for m, lut in luts.items()}
    vocab = seqs.arr["med"][3]
    hit = np.isin(np.asarray(vocab).astype(str), np.asarray(sorted(drop_codes), dtype=str))
    out["med"][hit] = 0
    return out


class Targets:
    """Per-cohort-row training targets for one model: arm, and per outcome y, r, at-risk mask."""

    def __init__(self, n: int, arm: np.ndarray, rows: np.ndarray, outcomes: list[dict]):
        self.arm = np.full(n, -1, dtype=np.int64)
        self.arm[rows] = arm
        self.outcomes = []
        for o in outcomes:
            m = np.zeros(n, dtype=bool)
            m[o["rows"]] = True
            y = np.zeros(n, dtype=np.float32)
            y[o["rows"]] = o["y"]
            r = np.ones(n, dtype=bool)
            if o["r"] is not None:
                r[o["rows"]] = o["r"]
            self.outcomes.append({"name": o["name"], "mask": m, "y": y, "r": r,
                                  "measured": o["r"] is not None})


def _batch_loss(model, batch, device, tg: Targets, alpha: float):
    idx = batch["idx"].numpy()
    arm = torch.from_numpy(tg.arm[idx]).to(device)
    prop, outs, meas = model(batch, device)
    loss = alpha * F.cross_entropy(prop, arm)
    pick = arm.unsqueeze(1)
    for o, logit, mlogit in zip(tg.outcomes, outs, meas):
        at = o["mask"][idx]
        obs = torch.from_numpy(at & o["r"][idx]).to(device)
        if obs.any():
            y = torch.from_numpy(o["y"][idx]).to(device)
            loss = loss + F.binary_cross_entropy_with_logits(
                logit.gather(1, pick).squeeze(1)[obs], y[obs])
        if mlogit is not None and at.any():
            atd = torch.from_numpy(at).to(device)
            r = torch.from_numpy(o["r"][idx].astype(np.float32)).to(device)
            loss = loss + F.binary_cross_entropy_with_logits(
                mlogit.gather(1, pick).squeeze(1)[atd], r[atd])
    return loss


_PRETRAINED: dict = {}


def load_pretrained(path, seqs: D.Sequences) -> dict:
    """The encoder pretrain_transformer.py wrote (loaded once per process), checked against the
    sequences: its code ids must be these sequences' ids."""
    key = str(path)
    if key not in _PRETRAINED:
        from pretrain_transformer import vocab_hash
        pre = torch.load(path, map_location="cpu", weights_only=False)
        bad = [m for m in D.MODS if pre["vocab_hash"][m] != vocab_hash(seqs.arr[m][3])]
        if bad:
            raise SystemExit(f"{path} was pretrained on sequences with other code lists ({bad}); "
                             "pretrain on these sequences or point --seq_dir at the ones it used")
        pre["luts"] = {m: np.asarray(pre["luts"][m]) for m in D.MODS}
        _PRETRAINED[key] = pre
        _log(f"    pretrained encoder {path} (epoch {pre['epoch']}, held-out loss "
             f"{pre['metrics']['val_loss']:.4f}, {pre['config']['hidden']}-d, {pre['config']['layers']} layers)")
    return _PRETRAINED[key]


def pretrained_encoder(pre: dict, static_dim: int, dropout: float) -> CausalDDITransformer:
    """A fresh encoder holding the pretrained weights; the static projection, the unused drug slot
    and the pair projection start untrained, as in a model trained from scratch."""
    c, s = pre["config"], pre["sizes"]
    enc = CausalDDITransformer(num_drugs=1, num_diag=s["dx"], num_proc=s["px"], d_model=c["hidden"],
                               num_heads=c["heads"], num_layers=c["layers"], dropout=dropout,
                               static_dim=static_dim, num_ingr=s["med"])
    missing, unexpected = enc.load_state_dict(pre["state"], strict=False)
    left = [k for k in missing if not k.startswith(("static_proj.", "drug_emb.", "interaction_proj.", "head_y."))]
    if left or unexpected:
        raise SystemExit(f"pretrained encoder does not fit: missing {left}, unexpected {unexpected}")
    return enc


def fit_fold(cohort, seqs, train_rows, tg: Targets, n_arms: int, drop_codes: set[str], args,
             device, seed: int):
    """Train one Dragonnet transformer on ``train_rows``; returns the model and its inputs. With
    --pretrained the encoder starts from pretrain_transformer.py's weights and vocabulary (and
    learns at --encoder_lr); otherwise from random weights, with the training rows' vocabulary."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    rows = rng.permutation(train_rows)
    n_val = max(1, int(0.1 * len(rows)))
    val, tr = rows[:n_val], rows[n_val:]

    train_mask = np.zeros(len(cohort), dtype=bool)
    train_mask[tr] = True
    cols = D.static_columns(cohort.columns)
    static, _ = D.build_static(cohort, cols, train_mask)
    pre = load_pretrained(args.pretrained, seqs) if getattr(args, "pretrained", None) else None
    if pre:
        # An encoder pretrained with dose-weighted medication tokens (pretrain_transformer.py
        # --dose) has learned on scaled embeddings; fine-tune it the same way, and a plain one plainly.
        pre_dose, ft_dose = bool(pre["config"].get("dose", False)), bool(getattr(args, "dose_tokens", False))
        if pre_dose != ft_dose:
            raise SystemExit(f"{args.pretrained} was pretrained {'with' if pre_dose else 'without'} dose-weighted "
                             f"medication tokens; fine-tune it {'with' if pre_dose else 'without'} --dose_tokens")
    base = pre["luts"] if pre else seqs.lookup_tables(tr, args.min_freq)
    luts = mask_status_codes(masked_luts(base, seqs, drop_codes), seqs)
    collate = D.Collate(seqs, luts, static, None, dose=getattr(args, "dose_tokens", False))
    mk = lambda idx, shuffle: DataLoader(idx, batch_size=args.batch_size, shuffle=shuffle,
                                         collate_fn=collate, num_workers=args.workers)

    if pre:
        encoder, hidden = pretrained_encoder(pre, static.shape[1], args.dropout), pre["config"]["hidden"]
    else:
        sizes = {m: int(luts[m].max()) if luts[m].size else 0 for m in D.MODS}
        encoder, hidden = CausalDDITransformer(
            num_drugs=1, num_diag=sizes["dx"], num_proc=sizes["px"], d_model=args.hidden,
            num_heads=args.heads, num_layers=args.layers, dropout=args.dropout,
            static_dim=static.shape[1], num_ingr=sizes["med"]), args.hidden
    model = DragonTransformer(encoder, hidden, n_arms, [o["measured"] for o in tg.outcomes]).to(device)
    params = model.parameters()
    if pre:  # the pretrained part learns at --encoder_lr, the heads and the rest at --lr
        held = {id(p) for name, p in model.encoder.named_parameters()
                if name.startswith(("diag_emb", "proc_emb", "ingr_emb", "type_emb", "pos_encoder", "layers", "norms",
                                    "ffns"))}
        params = [{"params": [p for p in model.parameters() if id(p) in held],
                   "lr": getattr(args, "encoder_lr", None) or args.lr},
                  {"params": [p for p in model.parameters() if id(p) not in held]}]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    best, best_state, since = np.inf, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for b in mk(tr, True):
            loss = _batch_loss(model, b, device, tg, args.alpha)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        model.eval()
        with torch.no_grad():
            vl = [float(_batch_loss(model, b, device, tg, args.alpha)) for b in mk(val, False)]
        v = float(np.mean(vl))
        _log(f"    epoch {ep}: train loss {tot / max(nb, 1):.4f}  val loss {v:.4f}  "
             f"({(time.time() - t0) / 60:.1f} min)")
        if v < best:
            best, best_state, since = v, copy.deepcopy(model.state_dict()), 0
        else:
            since += 1
            if getattr(args, "patience", 0) and since >= args.patience:
                _log(f"    stopping: validation loss has not improved for {since} epoch(s)")
                break
    model.load_state_dict(best_state)
    model.prop_temperature = fit_temperature(model, mk(val, False), tg, device)
    _log(f"    propensity temperature {model.prop_temperature:.2f} on validation patients "
         f"(1 = calibrated, >1 = overconfident)")
    return model, collate


@torch.no_grad()
def fit_temperature(model, loader, tg: Targets, device) -> float:
    """One-parameter recalibration of the propensity head (temperature scaling, Guo et al.
    2017), fitted on the fold's held-out validation patients: softmax(logits / T). T > 1 means
    the head was overconfident — it pushed probabilities toward 0 and 1 further than the data
    support, which shows up downstream as spurious positivity violations and over-trimming."""
    model.eval()
    logits, arms = [], []
    for b in loader:
        prop, _, _ = model(b, device)
        logits.append(prop.float().cpu().numpy())
        arms.append(tg.arm[b["idx"].numpy()])
    z, a = np.concatenate(logits), np.concatenate(arms)

    def nll(t: float) -> float:
        s = z / t
        s = s - s.max(axis=1, keepdims=True)
        return float(-(s[np.arange(len(a)), a] - np.log(np.exp(s).sum(axis=1))).mean())

    from scipy.optimize import minimize_scalar
    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


@torch.no_grad()
def predict_fold(model, collate, rows, n_out: int, args, device):
    """Cross-fitted predictions on held-out rows: propensities e [n, K] as trained and e_cal
    after temperature scaling, and per outcome the outcome probability Q [n, K] and
    measurement probability P [n, K] (None if not needed)."""
    model.eval()
    loader = DataLoader(rows, batch_size=args.batch_size, shuffle=False, collate_fn=collate,
                        num_workers=args.workers)
    t = getattr(model, "prop_temperature", 1.0)
    ids, es, ec, qs, ps = [], [], [], [[] for _ in range(n_out)], [[] for _ in range(n_out)]
    for b in loader:
        prop, outs, meas = model(b, device)
        ids.append(b["idx"].numpy())
        es.append(torch.softmax(prop.float(), 1).cpu().numpy())
        ec.append(torch.softmax(prop.float() / t, 1).cpu().numpy())
        for k in range(n_out):
            qs[k].append(torch.sigmoid(outs[k].float()).cpu().numpy())
            if meas[k] is not None:
                ps[k].append(torch.sigmoid(meas[k].float()).cpu().numpy())
    return (np.concatenate(ids), np.concatenate(es), np.concatenate(ec),
            [np.concatenate(q) for q in qs], [np.concatenate(p) if p else None for p in ps])


CAL_EDGES = [0, .001, .005, .01, .02, .05, .1, .2, .3, .5, .7, .8, .9, .95, .98, .99, .995, .999, 1.0]


def propensity_diagnostics(e: np.ndarray, arm: np.ndarray, trim: float, version: str) -> pd.DataFrame:
    """Aggregate calibration of cross-fitted propensities (no patient-level rows).

    Per arm and probability band: patients, mean predicted P(arm), observed share in the arm.
    A summary row per arm then compares, among patients the model gave < ``trim`` for that
    arm, how many are actually in it with how many the model expected (the sum of their
    predicted probabilities). Observed far above expected means the head is overconfident and
    the trimming it drives is an artifact; observed close to expected means it is real."""
    rows = []
    for j in range(e.shape[1]):
        pj, inj = e[:, j], arm == j
        band = np.digitize(pj, CAL_EDGES[1:-1])
        for b in np.unique(band):
            m = band == b
            rows.append({"version": version, "arm": j, "band_lo": CAL_EDGES[b], "band_hi": CAL_EDGES[b + 1],
                         "n": int(m.sum()), "mean_pred": float(pj[m].mean()), "observed": float(inj[m].mean())})
        low = pj < trim
        rows.append({"version": version, "arm": j, "band_lo": 0.0, "band_hi": trim, "n": int(low.sum()),
                     "mean_pred": float(pj[low].mean()) if low.any() else np.nan,
                     "observed": float(inj[low].mean()) if low.any() else np.nan,
                     "summary": f"below_trim: {int(inj[low].sum())} in arm vs {pj[low].sum():.0f} expected"})
    rows.append({"version": version, "summary": f"frac_trimmed {float((e.min(axis=1) < trim).mean()):.4f}"})
    return pd.DataFrame(rows)


def aipw_from_heads(y, arm, e, q, r=None, p=None, clip=0.01, clip_r=0.05):
    """Per-arm influence functions from cross-fitted heads, matching ddi_estimator._aipw_arms."""
    n, k = e.shape
    e = np.clip(e, clip, 1.0)
    e = e / e.sum(axis=1, keepdims=True)
    q = np.clip(q, 1e-6, 1 - 1e-6)
    frac_pi_clipped = np.nan
    if p is not None:
        frac_pi_clipped = float((p[np.arange(n), arm] < clip_r).mean())
        p = np.clip(p, clip_r, 1.0)
    y = np.where(np.ones(n, bool) if r is None else r, y, 0.0)
    w = np.zeros((n, k))
    psi = np.zeros((n, k))
    for j in range(k):
        w[:, j] = (arm == j) / e[:, j] if p is None else (arm == j) * r / (e[:, j] * p[:, j])
        psi[:, j] = w[:, j] * (y - q[:, j]) + q[:, j]
    return psi, w, frac_pi_clipped


def _ci(est: float, infl: np.ndarray) -> tuple[float, float, float, float]:
    se = float(infl.std(ddof=1) / np.sqrt(len(infl)))
    p = float(2 * norm.sf(abs(est / se))) if se > 0 else np.nan
    return se, est - 1.96 * se, est + 1.96 * se, p


def support_note(y, arm, r, n_arms: int, min_cell: int) -> str:
    obs = np.ones(len(y), bool) if r is None else r
    meas = np.bincount(arm[obs], minlength=n_arms)
    events = np.bincount(arm[obs], weights=y[obs], minlength=n_arms)
    if meas.min() < min_cell or events.min() < 5:
        return (f"insufficient support (measured per arm {meas.tolist()}, "
                f"events per arm {events.astype(int).tolist()})")
    return ""


def estimate(target: tuple[str, ...], outcome: str, y, arm, e, q, r, p, keep, args):
    """Result row in the classical estimators' format, from cross-fitted heads."""
    k = 2 if len(target) == 1 else 4
    n = len(y)
    obs = np.ones(n, bool) if r is None else r
    if len(target) == 1:
        res = SingleResult(group=target[0], outcome=outcome, n_total=n,
                           n_treated=int((arm == 1).sum()), n_control=int((arm == 0).sum()),
                           n_measured=int(obs.sum()))
        for j, f in ((1, "y_rate_treated"), (0, "y_rate_control")):
            if (obs & (arm == j)).any():
                setattr(res, f, float(y[obs & (arm == j)].mean()))
        if r is not None:
            res.frac_measured_treated = float(obs[arm == 1].mean())
            res.frac_measured_control = float(obs[arm == 0].mean())
    else:
        counts = np.bincount(arm, minlength=4)
        rates = [float(y[obs & (arm == j)].mean()) if (obs & (arm == j)).any() else np.nan for j in range(4)]
        res = PairResult(pair=f"{target[0]} + {target[1]}", group_a=target[0], group_b=target[1],
                         outcome=outcome, n_total=n, n_00=int(counts[0]), n_10=int(counts[1]),
                         n_01=int(counts[2]), n_11=int(counts[3]), y_rate_00=rates[0],
                         y_rate_10=rates[1], y_rate_01=rates[2], y_rate_11=rates[3],
                         n_measured=int(obs.sum()))

    note = support_note(y, arm, r, k, args.min_cell)
    res.n_trimmed = int((~keep).sum())
    res.frac_trimmed = float(res.n_trimmed / n) if n else np.nan
    if note:
        res.note = note
        return res
    if res.frac_trimmed > args.max_frac_trimmed:
        res.note = (f"no common support: {100 * res.frac_trimmed:.0f}% of patients have "
                    f"P(some arm) < {args.trim} (limit {100 * args.max_frac_trimmed:.0f}%)")
        return res

    y, arm, e, q = y[keep], arm[keep], e[keep], q[keep]
    r = None if r is None else r[keep]
    p = None if p is None else p[keep]
    # Without the trimmed-share limit (the drug pairs run with --max_frac_trimmed 1) trimming can
    # leave an arm nearly empty; refuse that, as ddi_estimator.estimate_pair does.
    kept = np.bincount(arm if r is None else arm[r], minlength=k)
    obs_k = np.ones(len(y), bool) if r is None else r
    kept_events = np.bincount(arm[obs_k], weights=y[obs_k], minlength=k)
    if kept.min() < args.min_cell or kept_events.min() < 5:     # events re-checked since 2026-11-27
        res.note = (f"insufficient support after trimming for positivity "
                    f"(n_trimmed={res.n_trimmed:,}, smallest arm={int(kept.min())}, "
                    f"fewest events={int(kept_events.min())})")
        return res
    res.n_analyzed = len(y)
    psi, w, res.frac_pi_clipped = aipw_from_heads(y, arm, e, q, r, p, args.clip, args.clip_r)
    mu, g = psi.mean(axis=0), np.clip(q, 1e-6, 1 - 1e-6).mean(axis=0)
    res.max_weight = float(w.max())
    if not np.all(np.isfinite(mu)) or mu.min() < -1e-9 or mu.max() > 1 + 1e-9:
        res.note = (f"unstable: AIPW out of bounds (mu in [{mu.min():.3f}, {mu.max():.3f}], "
                    f"max_weight={res.max_weight:.0f})")
        return res

    if len(target) == 1:
        res.mu0, res.mu1 = float(mu[0]), float(mu[1])
        res.ate = res.mu1 - res.mu0
        res.gcomp_ate = float(g[1] - g[0])
        res.ate_se, res.ate_lo, res.ate_hi, res.ate_p = _ci(res.ate, psi[:, 1] - psi[:, 0])
        if res.mu0 > 0:
            res.rr = res.mu1 / res.mu0
    else:
        res.mu00, res.mu10, res.mu01, res.mu11 = (float(v) for v in mu)
        res.gcomp_mu00, res.gcomp_mu10, res.gcomp_mu01, res.gcomp_mu11 = (float(v) for v in g)
        res.gcomp_ddi_ate = float(g[3] - g[1] - g[2] + g[0])
        res.ate_a, res.ate_b, res.ate_both = res.mu10 - res.mu00, res.mu01 - res.mu00, res.mu11 - res.mu00
        res.ddi_ate = res.mu11 - res.mu10 - res.mu01 + res.mu00
        res.ddi_ate_se, res.ddi_ate_lo, res.ddi_ate_hi, res.ddi_ate_p = _ci(
            res.ddi_ate, psi[:, 3] - psi[:, 1] - psi[:, 2] + psi[:, 0])
        if res.mu00 > 0:
            res.reri = res.ddi_ate / res.mu00
        if mu.min() > 0:
            res.mult_int = float(np.log(res.mu11 * res.mu00 / (res.mu10 * res.mu01)))
        res.min_ps_11 = float(e[:, 3].min())
        res.frac_ps_11_below_clip = float((e[:, 3] <= args.clip * 1.001).mean())
    if res.n_trimmed:
        res.note = f"overlap population ({res.n_trimmed:,} trimmed)"
    return res


# --------------------------------------------------------------------------------------------
# Ablation: counterfactual token editing (the AMIA / BIBM estimator)
# --------------------------------------------------------------------------------------------
class EditCollate(D.Collate):
    """Collate that removes the target's medication tokens and inserts one representative token
    per drug switched on, dated on the index day — the intervention of the token-editing
    estimator."""

    def __init__(self, seqs, luts, static, drop_ids: set[int], insert_ids: list[int]):
        super().__init__(seqs, luts, static, None)
        self.drop_ids = np.asarray(sorted(drop_ids), dtype=np.int64)
        self.insert_ids = np.asarray(insert_ids, dtype=np.int64)

    def _pad(self, m: str, idx):
        if m != "med":
            return super()._pad(m, idx)
        off, codes, rel, _ = self.seqs.arr[m]
        lut = self.luts[m]
        toks, days = [], []
        for i in idx:
            t = lut[codes[off[i]:off[i + 1]]]
            d = rel[off[i]:off[i + 1]].astype(np.int64)
            k = (t > 0) & ~np.isin(t, self.drop_ids)
            keep = max(self.caps[m] - len(self.insert_ids), 0)      # cap after masking, as Collate
            t, d = t[k], d[k]
            t, d = (t[-keep:], d[-keep:]) if keep else (t[:0], d[:0])
            toks.append(np.concatenate([t, self.insert_ids]))
            days.append(np.concatenate([d, np.zeros(len(self.insert_ids), dtype=np.int64)]))
        L = max(1, max(len(t) for t in toks))
        T = np.zeros((len(idx), L), dtype=np.int64)
        Dd = np.zeros((len(idx), L), dtype=np.int64)
        for j, (t, d) in enumerate(zip(toks, days)):
            T[j, :len(t)] = t[:L]
            Dd[j, :len(d)] = d[:L]
        return torch.from_numpy(T), torch.from_numpy(Dd)


@torch.no_grad()
def token_edit_predictions(model, seqs, luts, static, rows, group_ids: list[set[int]],
                           representative: list[int], batch_size: int, device) -> np.ndarray:
    """Predicted risk for every arm (all on/off combinations of the target drugs), [n, 2**g]:
    each drug's tokens are removed, then re-inserted as its representative token when on."""
    model.eval()
    drop = set().union(*group_ids)
    k = len(group_ids)
    out = np.zeros((len(rows), 2 ** k))
    for j in range(2 ** k):
        on = [representative[g] for g in range(k) if (j >> g) & 1]
        collate = EditCollate(seqs, luts, static, drop, on)
        preds = []
        for b in DataLoader(rows, batch_size=batch_size, shuffle=False, collate_fn=collate):
            preds.append(torch.sigmoid(D.forward(model, b, device, mask_treatment=False).squeeze(-1).float()).cpu().numpy())
        out[:, j] = np.concatenate(preds)
    return out
