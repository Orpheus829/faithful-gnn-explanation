"""
Stage 1 — GNN Model
GraphSAGE with MC Dropout for uncertainty-aware node classification.

MC Dropout: keep dropout active at inference time and run N forward passes.
The variance across passes gives us attribution uncertainty in Stage 2.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATConv

# Seed set in train.py entry point — not here to avoid side effects on import


class FraudGNN(nn.Module):
    """
    Two-layer GraphSAGE with:
      - Dropout on every layer (active at train AND inference for MC Dropout)
      - Optional attention layer (GAT) for richer attribution signals
      - Returns logits + intermediate embeddings (needed by GNNExplainer)
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        out_channels: int = 2,
        dropout: float = 0.4,
        use_attention: bool = False,
    ):
        super().__init__()
        self.dropout_p = dropout
        self.use_attention = use_attention

        if use_attention:
            self.conv1 = GATConv(in_channels, hidden_channels, heads=4, dropout=dropout)
            self.conv2 = GATConv(hidden_channels * 4, hidden_channels, heads=1, dropout=dropout)
        else:
            self.conv1 = SAGEConv(in_channels, hidden_channels)
            self.conv2 = SAGEConv(hidden_channels, hidden_channels)

        self.lin = nn.Linear(hidden_channels, out_channels)
        self.bn1 = nn.BatchNorm1d(hidden_channels)

    def forward(self, x, edge_index):
        # Layer 1
        h = self.conv1(x, edge_index)
        if not self.use_attention:
            h = self.bn1(h)
        h = F.relu(h)
        # training=True keeps dropout active at inference for MC Dropout.
        # This is intentional — do NOT change to training=self.training.
        h = F.dropout(h, p=self.dropout_p, training=True)

        # Layer 2
        h = self.conv2(h, edge_index)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout_p, training=True)

        logits = self.lin(h)
        return logits

    def predict_proba(self, x, edge_index) -> torch.Tensor:
        """Single forward pass — probabilities."""
        return F.softmax(self.forward(x, edge_index), dim=-1)


def mc_dropout_predict(
    model: FraudGNN,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    n_samples: int = 30,
    device: str = "cpu",
) -> dict:
    """
    Run N stochastic forward passes to estimate:
      - mean prediction (more robust than single pass)
      - predictive variance (epistemic uncertainty)

    Returns dict with keys: mean_probs, variance, entropy
    """
    model.train()  # keep dropout active
    all_probs = []

    with torch.no_grad():
        for _ in range(n_samples):
            probs = model.predict_proba(x.to(device), edge_index.to(device))
            all_probs.append(probs.cpu())

    stacked = torch.stack(all_probs, dim=0)  # [N_samples, N_nodes, 2]

    mean_probs = stacked.mean(dim=0)          # [N_nodes, 2]
    variance   = stacked.var(dim=0)           # [N_nodes, 2]

    # Predictive entropy as uncertainty scalar per node
    eps = 1e-8
    entropy = -(mean_probs * (mean_probs + eps).log()).sum(dim=-1)  # [N_nodes]

    return {
        "mean_probs": mean_probs,
        "variance": variance,
        "entropy": entropy,
        "all_samples": stacked,
    }
