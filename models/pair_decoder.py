"""Tri-head pair decoder: probability, severity, explainability."""
import torch
import torch.nn as nn


class PairDecoder(nn.Module):
    def __init__(self, drug_dim: int = 512, hidden: int = 256, num_severity: int = 3):
        super().__init__()
        # Symmetric pair representation: (a+b, a*b, |a-b|) so f(a,b) == f(b,a)
        pair_dim = drug_dim * 3
        self.trunk = nn.Sequential(
            nn.Linear(pair_dim, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.prob_head = nn.Linear(hidden, 1)              # P(interaction)
        self.severity_head = nn.Linear(hidden, num_severity)
        self.explain_head = nn.Linear(hidden, drug_dim)    # feature-gate for attribution

    def forward(self, za: torch.Tensor, zb: torch.Tensor):
        h = self.trunk(torch.cat([za + zb, za * zb, (za - zb).abs()], dim=-1))
        return {
            "prob": torch.sigmoid(self.prob_head(h)).squeeze(-1),
            "severity_logits": self.severity_head(h),
            "explain_gate": torch.sigmoid(self.explain_head(h)),
        }
