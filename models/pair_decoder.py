"""Symmetric low-rank interaction decoder with optional pairwise similarity features."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PairDecoder(nn.Module):
    def __init__(
        self,
        drug_dim=512,
        hidden=256,
        num_severity=3,
        dropout=0.35,
        rank=64,
        extra_dim=0,
    ):
        super().__init__()
        self.extra_dim = extra_dim
        self.pa = nn.Linear(drug_dim, rank, bias=False)
        self.pb = nn.Linear(drug_dim, rank, bias=False)
        # [a + b, a * b, |a - b|, low_rank_sym, cos_sim, extra_feat]
        pair_dim = drug_dim * 3 + rank + 1 + extra_dim
        self.norm = nn.LayerNorm(pair_dim)
        self.trunk = nn.Sequential(
            nn.Linear(pair_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.prob_head = nn.Linear(hidden // 2, 1)
        self.severity_head = nn.Linear(hidden // 2, num_severity)
        self.explain_head = nn.Linear(hidden // 2, drug_dim)

    def forward(self, za, zb, extra_feat=None):
        low = self.pa(za) * self.pb(zb) + self.pa(zb) * self.pb(za)
        cos = F.cosine_similarity(za, zb, dim=-1, eps=1e-8).unsqueeze(-1)
        parts = [za + zb, za * zb, (za - zb).abs(), low, cos]
        if self.extra_dim > 0 and extra_feat is not None:
            parts.append(extra_feat)
        feat = self.norm(torch.cat(parts, dim=-1))
        h = self.trunk(feat)
        logit = self.prob_head(h).squeeze(-1)
        return {
            "logit": logit,
            "prob": torch.sigmoid(logit),
            "severity_logits": self.severity_head(h),
            "explain_gate": torch.sigmoid(self.explain_head(h)),
        }
