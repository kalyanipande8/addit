"""The bibm_new CausalDDITransformer, vendored unchanged.

Copied verbatim from ``ddi_handoff/treatment_effect_prediction.py`` — the copy that adds the
ingredient modality, ingredient dose weights and ``return_repr=True`` (the pooled
representation Phi used as the causal adjustment set). Two other copies of this module exist
and differ: the GitHub ``bibm_new`` HEAD has no ingredient modality, and the working-tree file
has the ingredient branch but no ``return_repr``. Vendoring the classes, rather than
importing a 3,300-line module whose copies disagree, pins exactly the architecture used.

Do not edit the classes below; changes belong in the caller. The only addition is
``MAX_POSITIONS``: the model's learned positional table has 1,000 slots per modality, so
callers must cap each modality's sequence at that length.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_POSITIONS = 1000


class DDIAwareSelfAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = hidden_dim // num_heads
        
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.W_o = nn.Linear(hidden_dim, hidden_dim)
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, ddi_mask=None):
        B, L, H = x.shape
        
        Q = self.W_q(x).view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, L, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            # mask is [B, L], expand to [B, 1, 1, L] or similar
            # scores is [B, Heads, L, L]
            # We want to mask positions that are padding
            mask = mask.unsqueeze(1).unsqueeze(2) # [B, 1, 1, L]
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        output = torch.matmul(attn, V)
        output = output.transpose(1, 2).contiguous().view(B, L, H)
        return self.W_o(output)

class CausalDDITransformer(nn.Module):
    def __init__(self, num_drugs, num_diag, num_proc, d_model, num_heads, num_layers, ddi_adj_matrix=None, dropout=0.1, static_dim=0, recency_decay=0.0, num_ingr=0):
        super().__init__()

        self.drug_emb = nn.Embedding(num_drugs + 1, d_model, padding_idx=0)
        self.diag_emb = nn.Embedding(num_diag + 1, d_model, padding_idx=0)
        self.proc_emb = nn.Embedding(num_proc + 1, d_model, padding_idx=0)
        # Ingredient is a parallel medication modality (RxNorm ingredient codes).
        self.num_ingr = num_ingr
        if num_ingr > 0:
            self.ingr_emb = nn.Embedding(num_ingr + 1, d_model, padding_idx=0)

        # Segment/Type Embedding: 0=Diag, 1=Proc, 2=Drug, 3=Ingredient
        self.type_emb = nn.Embedding(4, d_model)

        # Positional encoding
        self.pos_encoder = nn.Parameter(torch.randn(1, 1000, d_model))

        self.input_dropout = nn.Dropout(dropout)
        self.recency_decay = recency_decay
        self.static_dim = static_dim
        if static_dim > 0:
            self.static_proj = nn.Linear(static_dim, d_model)
        # Simple pair-interaction projection: captures aggregate drug pair signal
        self.interaction_proj = nn.Linear(d_model, d_model)
        
        # DDI-aware attention is disabled in this configuration.
        self.ddi_adj = None

        self.layers = nn.ModuleList([
            DDIAwareSelfAttention(d_model, num_heads, dropout=dropout) for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 4, d_model)
            ) for _ in range(num_layers)
        ])
        
        # S-learner outcome head (treatment-conditioned via the appended indicator).
        self.head_y = nn.Linear(d_model + 1, 1)

    def get_ddi_mask(self, drug_indices):
        return None

    def forward(self, diag_seq, drug_seq, proc_seq, diag_days=None, drug_days=None, proc_days=None, static_feats=None, drug_dose_weights=None, treatment_indicator=None, ingr_seq=None, ingr_days=None, ingr_dose_weights=None, return_repr=False):
        # Embeddings
        # We sum embeddings or concat? Summing is standard for BERT-like
        # But sequences might have different lengths if we treated them separately.
        # Here we assume they are aligned or we just sum them up if they are same length?
        # In our dataset, they are separate lists.
        # To make this work with the architecture, we need to combine them into one sequence or process separately.
        # The DDI mask only applies to the DRUG part of the sequence.
        
        # Strategy: Concatenate [Diag, Proc, Drug] into one long sequence.
        # But then DDI mask needs to be padded.
        
        # Simplified Strategy:
        # Embed all, but only apply DDI attention to the Drug part?
        # Or just sum them if we can align them?
        # Our data is NOT aligned (diag list, drug list, proc list are different lengths).
        
        # Better Strategy:
        # Concatenate embeddings: X = [E_diag, E_proc, E_drug]
        # Length = L_diag + L_proc + L_drug
        # DDI Mask will be 1 only for Drug-Drug positions, 0 elsewhere.
        
        B = diag_seq.shape[0]
        
        e_diag = self.diag_emb(diag_seq) # [B, Ld, H]
        e_proc = self.proc_emb(proc_seq) # [B, Lp, H]
        e_drug = self.drug_emb(drug_seq) # [B, Lm, H]

        use_ingr = (self.num_ingr > 0) and (ingr_seq is not None) and (ingr_seq.numel() > 0)

        # Optional continuous dosage weights (0..1) applied on drug embeddings.
        if drug_dose_weights is not None and drug_dose_weights.numel() > 0:
            dose_w = drug_dose_weights.to(e_drug.device).unsqueeze(-1)
            e_drug = e_drug * dose_w

        # Add Type Embeddings (0=Diag, 1=Proc, 2=Drug)
        type_diag = torch.zeros_like(diag_seq, dtype=torch.long)
        type_proc = torch.ones_like(proc_seq, dtype=torch.long)
        type_drug = torch.full_like(drug_seq, 2, dtype=torch.long)

        e_diag = self.input_dropout(e_diag + self.type_emb(type_diag))
        e_proc = self.input_dropout(e_proc + self.type_emb(type_proc))
        e_drug = self.input_dropout(e_drug + self.type_emb(type_drug))

        # Add positional encoding locally
        e_diag = e_diag + self.pos_encoder[:, :e_diag.size(1), :]
        e_proc = e_proc + self.pos_encoder[:, :e_proc.size(1), :]
        e_drug = e_drug + self.pos_encoder[:, :e_drug.size(1), :]

        if use_ingr:
            e_ingr = self.ingr_emb(ingr_seq)
            # Continuous dose weight scales the ingredient embedding (missing dose -> 1.0).
            if ingr_dose_weights is not None and ingr_dose_weights.numel() > 0:
                e_ingr = e_ingr * ingr_dose_weights.to(e_ingr.device).unsqueeze(-1)
            type_ingr = torch.full_like(ingr_seq, 3, dtype=torch.long)
            e_ingr = self.input_dropout(e_ingr + self.type_emb(type_ingr))
            e_ingr = e_ingr + self.pos_encoder[:, :e_ingr.size(1), :]

        if self.recency_decay and self.recency_decay > 0:
            def apply_recency(emb, days):
                if days is None or days.numel() == 0:
                    return emb
                max_days = days.max(dim=1, keepdim=True).values
                age = (max_days - days).clamp(min=0)
                weights = torch.exp(-age / self.recency_decay).unsqueeze(-1)
                return emb * weights

            e_diag = apply_recency(e_diag, diag_days)
            e_proc = apply_recency(e_proc, proc_days)
            e_drug = apply_recency(e_drug, drug_days)
            if use_ingr:
                e_ingr = apply_recency(e_ingr, ingr_days)

        # Concat (ingredient appended last when present)
        parts = [e_diag, e_proc, e_drug]
        masks = [(diag_seq != 0), (proc_seq != 0), (drug_seq != 0)]
        if use_ingr:
            parts.append(e_ingr)
            masks.append(ingr_seq != 0)
        x = torch.cat(parts, dim=1) # [B, L_total, H]
        mask = torch.cat(masks, dim=1) # [B, L_total]
        
        # Transformer Layers
        for attn, norm, ffn in zip(self.layers, self.norms, self.ffns):
            residual = x
            x = attn(x, mask=mask)
            x = norm(x + residual)
            
            residual = x
            x = ffn(x)
            x = norm(x + residual)
            
        # Pooling (Mean of non-padding tokens)
        # mask is [B, L]
        mask_float = mask.float().unsqueeze(2) # [B, L, 1]
        z = (x * mask_float).sum(dim=1) / (mask_float.sum(dim=1) + 1e-9)
        
        if self.static_dim > 0 and static_feats is not None and static_feats.numel() > 0:
            z = z + self.static_proj(static_feats)

        # Compute a lightweight pair interaction feature from drug embeddings
        try:
            # drug sequence is at the tail of the concatenated sequence: last L_drug positions
            Ld = e_drug.size(1)
            if Ld > 0:
                drug_mean = e_drug.mean(dim=1)  # [B, H]
                pair_feat = self.interaction_proj(drug_mean * drug_mean)
                z = z + pair_feat
        except Exception:
            # Keep graceful fallback if shapes mismatch
            pass

        z = self.input_dropout(z)

        # Expose the pooled multimodal representation Phi(x) for the doubly-robust causal
        # head (Dragonnet) to consume as the confounder summary.
        if return_repr:
            return z

        # S-learner outcome prediction. The treatment is encoded in the (edited) drug
        # sequence; the appended indicator matches that intervention at ATE time.
        if treatment_indicator is None:
            treatment_indicator = torch.zeros(z.size(0), 1, dtype=z.dtype, device=z.device)
        elif treatment_indicator.dim() == 1:
            treatment_indicator = treatment_indicator.unsqueeze(1).float()
        else:
            treatment_indicator = treatment_indicator.float()

        y = self.head_y(torch.cat([z, treatment_indicator], dim=1))
        return y

# ==========================================
# 3. Training & Evaluation
# ==========================================

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs are logits
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

