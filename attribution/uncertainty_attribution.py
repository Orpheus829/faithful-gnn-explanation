"""
Stage 2 — Attribution Extraction
Uses GNNExplainer to get node-level feature importance scores,
then runs MC Dropout to estimate uncertainty over those attributions.

Memory fix: uses k-hop subgraph per node instead of full graph.
Full graph on CPU caused OOM (2.3GB allocation attempt).
"""

import os
import gc
import pickle
import torch
import numpy as np
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph
from models.gnn import FraudGNN

import random
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

V_COLS = [f"V{i}" for i in range(1, 40)]
NUM_COLS = ["TransactionAmt", "card1", "card2", "card3", "card5",
            "addr1", "addr2", "dist1", "dist2"] + V_COLS


def build_feature_names(num_features: int, artifacts_path: str) -> list[str]:
    """
    Recover exact feature names by loading LabelEncoders saved during preprocessing.
    Categorical features get names like 'ProductCD=W', 'card4=visa'.
    Falls back to generic names only if artifact file is missing.
    """
    names = list(NUM_COLS)

    if os.path.exists(artifacts_path):
        with open(artifacts_path, "rb") as f:
            artifacts = pickle.load(f)
        encoders = artifacts["label_encoders"]
        cat_cols  = artifacts["cat_cols"]
        for col in cat_cols:
            le = encoders[col]
            for cls in le.classes_:
                names.append(f"{col}={cls}")
    else:
        print(f"  WARNING: {artifacts_path} not found — categorical features will have generic names.")
        remaining = num_features - len(NUM_COLS)
        names += [f"cat_feature_{i}" for i in range(remaining)]

    if len(names) > num_features:
        names = names[:num_features]
    elif len(names) < num_features:
        names += [f"feature_{i}" for i in range(len(names), num_features)]

    return names


def _compute_confidence_thresholds(all_rel_uncertainties: list[float]) -> tuple[float, float]:
    """
    Compute data-driven thresholds from 33rd/66th percentile.
    Replaces hardcoded 0.2/0.5 values.
    """
    if len(all_rel_uncertainties) < 3:
        return 0.2, 0.5
    low_thresh  = float(np.percentile(all_rel_uncertainties, 33))
    high_thresh = float(np.percentile(all_rel_uncertainties, 66))
    return low_thresh, high_thresh


def _get_subgraph(data: Data, node_idx: int, num_hops: int = 2, device: str = "cpu"):
    """
    Extract k-hop subgraph around node_idx.
    This is the key memory fix — instead of passing the full graph
    (50k+ nodes) to GNNExplainer, we pass only the local neighborhood
    (typically 50-200 nodes). Reduces memory by 100-1000x per call.

    Returns: (sub_x, sub_edge_index, local_node_idx)
      local_node_idx = position of original node in the subgraph
    """
    subset, sub_edge_index, mapping, _ = k_hop_subgraph(
        node_idx=node_idx,
        num_hops=num_hops,
        edge_index=data.edge_index,
        relabel_nodes=True,
        num_nodes=data.num_nodes,
    )

    sub_x = data.x[subset].to(device)
    sub_edge_index = sub_edge_index.to(device)
    local_node_idx = int(mapping[0]) if mapping.numel() > 0 else 0

    return sub_x, sub_edge_index, local_node_idx


def extract_uncertainty_over_attributions(
    model: FraudGNN,
    data: Data,
    node_indices: list[int],
    n_mc_samples: int = 30,
    num_hops: int = 2,
    device: str = "cpu",
) -> dict[int, dict]:
    """
    Run GNNExplainer N times under different MC Dropout masks.
    Uses k-hop subgraph per node to avoid OOM on full graph.
    Variance across runs = attribution-level uncertainty.
    Returns: { node_idx: { "mean": [F], "std": [F], "entropy": float } }
    """
    per_run_attributions = {idx: [] for idx in node_indices}

    for run in range(n_mc_samples):
        model.train()  # intentional — keeps dropout stochastic for MC sampling

        for idx in node_indices:
            # Extract local subgraph — critical for memory efficiency
            sub_x, sub_edge_index, local_idx = _get_subgraph(
                data, idx, num_hops=num_hops, device=device
            )

            explainer = Explainer(
                model=model,
                algorithm=GNNExplainer(epochs=30),  # reduced epochs for speed
                explanation_type="model",
                node_mask_type="attributes",
                edge_mask_type="object",
                model_config=dict(
                    mode="multiclass_classification",
                    task_level="node",
                    return_type="raw",
                ),
            )

            try:
                explanation = explainer(sub_x, sub_edge_index, index=local_idx)
                feat_imp = explanation.node_mask.cpu().numpy().flatten()
            except Exception as e:
                print(f"  Warning: explainer failed for node {idx}, run {run}: {e}")
                feat_imp = np.zeros(data.num_node_features)

            per_run_attributions[idx].append(feat_imp)

            # Free subgraph memory immediately
            del sub_x, sub_edge_index, explainer
            gc.collect()

        if (run + 1) % 5 == 0:
            print(f"  MC attribution run {run+1}/{n_mc_samples}")

    uncertain_attributions = {}
    for idx in node_indices:
        runs = np.stack(per_run_attributions[idx], axis=0)  # [MC, F]
        mean_imp = runs.mean(axis=0)
        std_imp  = runs.std(axis=0)
        p = np.abs(mean_imp) / (np.abs(mean_imp).sum() + 1e-8)
        entropy = -(p * np.log(p + 1e-8)).sum()
        uncertain_attributions[idx] = {
            "mean": mean_imp,
            "std": std_imp,
            "entropy": float(entropy),
        }

    return uncertain_attributions


def build_attribution_report(uncertain_attributions: dict,
                            feature_names: list[str],
                            top_k: int = 10,
                            ) -> dict[int, list[dict]]:
    """
    Convert raw attribution arrays into ranked reports.
    Confidence thresholds are computed from data distribution.
    """
    all_rel_uncertainties = []
    for attr in uncertain_attributions.values():
        rel = attr["std"] / (np.abs(attr["mean"]) + 1e-8)
        all_rel_uncertainties.extend(rel.tolist())

    low_thresh, high_thresh = _compute_confidence_thresholds(all_rel_uncertainties)
    print(f"  Confidence thresholds (data-driven): "
          f"HIGH < {low_thresh:.3f}, MEDIUM < {high_thresh:.3f}, LOW >= {high_thresh:.3f}")

    reports = {}
    for node_idx, attr in uncertain_attributions.items():
        mean = attr["mean"]
        std  = attr["std"]
        ranked_indices = np.argsort(np.abs(mean))[::-1][:top_k]

        features = []
        for i in ranked_indices:
            importance    = float(mean[i])
            uncertainty   = float(std[i])
            rel_unc       = uncertainty / (abs(importance) + 1e-8)
            confidence    = ("high" if rel_unc < low_thresh
                             else "medium" if rel_unc < high_thresh
                             else "low")
            features.append({
                "feature": feature_names[i] if i < len(feature_names) else f"feature_{i}",
                "importance": round(importance, 4),
                "uncertainty": round(uncertainty, 4),
                "confidence_level": confidence,
            })

        reports[node_idx] = features
    return reports


def run_attribution_pipeline(
    checkpoint_dir: str = "checkpoints",
    artifacts_path: str = "data/processed/feature_artifacts.pkl",
    n_nodes: int = 10,        # keep small on CPU — increase on Colab GPU
    n_mc_samples: int = 5,    # keep small on CPU — increase on Colab GPU
    num_hops: int = 2,
    device: str = "cpu",
):
    print("Loading model and data...")
    ckpt     = torch.load(os.path.join(checkpoint_dir, "best_model.pt"),
                          map_location=device, weights_only=False)
    mc_saved = torch.load(os.path.join(checkpoint_dir, "mc_outputs.pt"),
                          map_location=device, weights_only=False)
    data: Data = mc_saved["data"]

    # Free mc_saved from memory — only need data
    del mc_saved
    gc.collect()

    model = FraudGNN(
        in_channels=data.num_node_features,
        hidden_channels=ckpt["config"]["hidden_channels"],
        dropout=ckpt["config"]["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])

    test_idx   = data.test_mask.nonzero(as_tuple=True)[0]
    fraud_test = test_idx[data.y[test_idx] == 1][:n_nodes // 2]
    legit_test = test_idx[data.y[test_idx] == 0][:n_nodes // 2]
    nodes_to_explain = torch.cat([fraud_test, legit_test]).tolist()

    print(f"Running MC attribution for {len(nodes_to_explain)} nodes "
          f"({n_mc_samples} MC samples, {num_hops}-hop subgraph)...")

    uncertain_attributions = extract_uncertainty_over_attributions(
        model, data, nodes_to_explain,
        n_mc_samples=n_mc_samples,
        num_hops=num_hops,
        device=device,
    )

    feature_names = build_feature_names(data.num_node_features, artifacts_path)
    reports = build_attribution_report(uncertain_attributions, feature_names, top_k=10)

    out_path = os.path.join(checkpoint_dir, "attribution_reports.pt")
    torch.save({
        "reports": reports,
        "uncertain_attributions": uncertain_attributions,
        "nodes_to_explain": nodes_to_explain,
        "feature_names": feature_names,
        "labels": {idx: int(data.y[idx]) for idx in nodes_to_explain},
    }, out_path)

    print(f"\nAttribution reports saved → {out_path}")
    print(f"\nSample report for node {nodes_to_explain[0]}:")
    for feat in reports[nodes_to_explain[0]][:5]:
        print(f"  {feat['feature']:30s}  importance={feat['importance']:+.4f}  "
              f"uncertainty={feat['uncertainty']:.4f}  confidence={feat['confidence_level']}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_attribution_pipeline(device=device)
