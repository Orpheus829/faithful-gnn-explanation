"""
Stage 1 — Training
Trains FraudGNN on the preprocessed fraud graph.
Handles class imbalance via weighted cross-entropy.
Saves best checkpoint by val F1 (more meaningful than accuracy on imbalanced data).
"""

import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from sklearn.metrics import f1_score, roc_auc_score, classification_report

from models.gnn import FraudGNN, mc_dropout_predict


# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ── Config ───────────────────────────────────────────────────────────────────
CONFIG = {
    "hidden_channels": 128,
    "dropout": 0.4,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "epochs": 200,
    "patience": 20,          # early stopping
    "use_attention": False,  # flip to True to use GAT instead of SAGE
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "checkpoint_dir": "checkpoints",
    "mc_samples": 30,        # for MC Dropout uncertainty at test time
}

os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)


def compute_class_weights(labels: torch.Tensor) -> torch.Tensor:
    """Inverse frequency weighting to handle fraud class imbalance."""
    counts = torch.bincount(labels)
    weights = 1.0 / counts.float()
    return weights / weights.sum() * len(counts)


def train_epoch(model, data, optimizer, class_weights, device):
    model.train()
    optimizer.zero_grad()

    logits = model(data.x.to(device), data.edge_index.to(device))
    loss = F.cross_entropy(
        logits[data.train_mask],
        data.y[data.train_mask].to(device),
        weight=class_weights.to(device),
    )
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, data, mask, device):
    model.eval()
    logits = model(data.x.to(device), data.edge_index.to(device))
    preds = logits[mask].argmax(dim=-1).cpu()
    probs = F.softmax(logits[mask], dim=-1)[:, 1].cpu()
    labels = data.y[mask].cpu()

    f1  = f1_score(labels, preds, zero_division=0)
    auc = roc_auc_score(labels, probs)
    return f1, auc


def train(data_path = "data/processed/fraud_graph.pt"):
    print(f"Device: {CONFIG['device']}")
    data = torch.load(data_path, weights_only=False)

    class_weights = compute_class_weights(data.y)
    print(f"Class weights: {class_weights}")

    model = FraudGNN(
        in_channels=data.num_node_features,
        hidden_channels=CONFIG["hidden_channels"],
        dropout=CONFIG["dropout"],
        use_attention=CONFIG["use_attention"],
    ).to(CONFIG["device"])

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=CONFIG["lr"],
        weight_decay=CONFIG["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=10, factor=0.5
    )

    best_val_f1 = 0.0
    patience_counter = 0

    print("\nTraining...\n")
    for epoch in range(1, CONFIG["epochs"] + 1):
        loss = train_epoch(model, data, optimizer, class_weights, CONFIG["device"])
        val_f1, val_auc = evaluate(model, data, data.val_mask, CONFIG["device"])
        scheduler.step(val_f1)

        print(f"Epoch {epoch}/{CONFIG['epochs']} | Loss: {loss:.4f} | "
              f"Val F1: {val_f1:.4f} | Val AUC: {val_auc:.4f}")

        # Early stopping + checkpoint
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            ckpt_path = os.path.join(CONFIG["checkpoint_dir"], "best_model.pt")
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_f1": val_f1,
                "val_auc": val_auc,
                "config": CONFIG,
            }, ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= CONFIG["patience"]:
                print(f"\nEarly stopping at epoch {epoch}")
                break

    # ── Final evaluation with MC Dropout ────────────────────────────────────
    print("\n── Test evaluation (MC Dropout) ──")
    ckpt = torch.load(os.path.join(CONFIG["checkpoint_dir"], "best_model.pt"))
    model.load_state_dict(ckpt["model_state"])

    mc_out = mc_dropout_predict(
        model, data.x, data.edge_index,
        n_samples=CONFIG["mc_samples"],
        device=CONFIG["device"],
    )

    test_preds  = mc_out["mean_probs"][data.test_mask].argmax(dim=-1).numpy()
    test_probs  = mc_out["mean_probs"][data.test_mask][:, 1].numpy()
    test_labels = data.y[data.test_mask].numpy()

    print(classification_report(test_labels, test_preds, target_names=["legit", "fraud"]))
    print(f"Test AUC:  {roc_auc_score(test_labels, test_probs):.4f}")
    print(f"Mean entropy (uncertainty): {mc_out['entropy'][data.test_mask].mean():.4f}")

    # Save MC outputs for Stage 2 (attribution)
    torch.save({
        "mc_out": mc_out,
        "data": data,
        "test_labels": test_labels,
    }, os.path.join(CONFIG["checkpoint_dir"], "mc_outputs.pt"))
    print("\nMC outputs saved → checkpoints/mc_outputs.pt")


if __name__ == "__main__":
    train()



