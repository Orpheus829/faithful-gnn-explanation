"""
Stage 4 — Faithfulness Metrics
Two metrics that measure whether the LLM explanation actually reflects
the GNN's attribution scores — not just whether it sounds plausible.

Metric 1: Spearman rank correlation
  - Extract which features the LLM mentioned in its explanation
  - Rank those features by how early/prominently they appear in the text
  - Correlate that rank with the ground-truth attribution rank
  - High correlation = explanation faithfully reflects model reasoning

Metric 2: Feature coverage @ k
  - Did the top-k most important features appear in the explanation at all?
  - Simple precision metric, easy to interpret

Both metrics are computed for baseline vs uncertainty-aware condition,
then compared to test the research hypothesis.
"""

import json
import re
import numpy as np
from scipy.stats import spearmanr
from collections import defaultdict


def extract_mentioned_features(
    explanation: str,
    feature_names: list[str],
) -> list[tuple[str, int]]:
    """
    Find which features from the attribution report are mentioned
    in the LLM explanation, and at what character position.

    Returns list of (feature_name, position) sorted by position.
    Position = index of first mention in text (lower = earlier = more prominent).
    """
    explanation_lower = explanation.lower()
    mentions = []

    for feat in feature_names:
        # Handle V-features (V1, V2...) and named features
        feat_lower = feat.lower()
        # Try exact match first, then partial for compound names
        pos = explanation_lower.find(feat_lower)
        if pos == -1 and "_" in feat:
            # Try space-separated version: "card1" → "card 1"
            alt = feat_lower.replace("_", " ")
            pos = explanation_lower.find(alt)
        if pos != -1:
            mentions.append((feat, pos))

    return sorted(mentions, key=lambda x: x[1])


def spearman_faithfulness(
    top_features: list[dict],
    explanation: str,
    top_k: int = 10,
) -> dict:
    """
    Computes Spearman rank correlation between:
      - Ground truth: attribution importance rank (rank 1 = most important)
      - Explanation: mention order rank (rank 1 = mentioned first)

    A perfectly faithful explanation would mention features in the exact
    order of their attribution importance → correlation = 1.0

    Returns dict with correlation, p-value, and coverage stats.
    """
    feature_names = [f["feature"] for f in top_features[:top_k]]
    gt_ranks = {feat: i + 1 for i, feat in enumerate(feature_names)}

    mentions = extract_mentioned_features(explanation, feature_names)
    mentioned_features = [m[0] for m in mentions]

    if len(mentioned_features) < 2:
        return {
            "spearman_r": None,
            "p_value": None,
            "n_mentioned": len(mentioned_features),
            "coverage": len(mentioned_features) / len(feature_names),
            "note": "Too few features mentioned for correlation",
        }

    # Only compute correlation over features that were actually mentioned
    gt_rank_list  = [gt_ranks[f] for f in mentioned_features]
    exp_rank_list = list(range(1, len(mentioned_features) + 1))

    corr, pval = spearmanr(gt_rank_list, exp_rank_list)

    return {
        "spearman_r": float(corr),
        "p_value": float(pval),
        "n_mentioned": len(mentioned_features),
        "coverage": len(mentioned_features) / len(feature_names),
        "mentioned_features": mentioned_features,
    }


def coverage_at_k(
    top_features: list[dict],
    explanation: str,
    k: int = 3,
) -> float:
    """
    Precision@k: what fraction of the top-k most important features
    appear anywhere in the explanation?

    This is a simpler metric than Spearman — useful as a sanity check
    and for cases where Spearman can't be computed.
    """
    top_k_features = [f["feature"] for f in top_features[:k]]
    mentions = extract_mentioned_features(explanation, top_k_features)
    mentioned = {m[0] for m in mentions}
    return len(mentioned) / k


def compute_all_metrics(
    verbalization_path: str = "checkpoints/verbalization_outputs.json",
    output_path: str = "experiments/ablations/faithfulness_results.json",
    top_k_spearman: int = 10,
    top_k_coverage: int = 3,
) -> dict:
    """
    Runs both metrics over all nodes for both conditions.
    Produces the main results table for the ablation.
    """
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(verbalization_path) as f:
        data = json.load(f)

    baseline_scores     = defaultdict(list)
    uncertainty_scores  = defaultdict(list)

    for node_id, item in data.items():
        top_features = item["top_features"]

        for condition, expl, scores_dict in [
            ("baseline",    item["baseline_explanation"],    baseline_scores),
            ("uncertainty", item["uncertainty_explanation"], uncertainty_scores),
        ]:
            if not expl:
                continue

            spearman = spearman_faithfulness(top_features, expl, top_k=top_k_spearman)
            cov3     = coverage_at_k(top_features, expl, k=top_k_coverage)
            cov5     = coverage_at_k(top_features, expl, k=5)

            scores_dict["spearman_r"].append(
                spearman["spearman_r"] if spearman["spearman_r"] is not None else np.nan
            )
            scores_dict["coverage_at_3"].append(cov3)
            scores_dict["coverage_at_5"].append(cov5)
            scores_dict["n_mentioned"].append(spearman["n_mentioned"])

    def summarize(scores: defaultdict) -> dict:
        return {
            k: {
                "mean": float(np.nanmean(v)),
                "std":  float(np.nanstd(v)),
                "n":    int(np.sum(~np.isnan(v))),
            }
            for k, v in scores.items()
        }

    results = {
        "baseline":          summarize(baseline_scores),
        "uncertainty_aware": summarize(uncertainty_scores),
    }

    # Print results table
    print("\n" + "="*60)
    print("FAITHFULNESS EVALUATION RESULTS")
    print("="*60)
    print(f"{'Metric':<25} {'Baseline':>15} {'Uncertainty-aware':>18}")
    print("-"*60)

    metrics = ["spearman_r", "coverage_at_3", "coverage_at_5"]
    for metric in metrics:
        b = results["baseline"][metric]
        u = results["uncertainty_aware"][metric]
        diff = u["mean"] - b["mean"]
        direction = "↑" if diff > 0 else "↓"
        print(f"{metric:<25} {b['mean']:>8.3f} ± {b['std']:.3f}   "
              f"{u['mean']:>8.3f} ± {u['std']:.3f}  {direction} {abs(diff):.3f}")

    print("="*60)
    print("\nPositive Δ = uncertainty-aware condition is more faithful")

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved → {output_path}")

    return results


if __name__ == "__main__":
    compute_all_metrics()
