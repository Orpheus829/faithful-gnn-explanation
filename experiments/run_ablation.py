"""
Ablation Analysis
Combines Spearman + judge scores into the final results table and plots.
Run this after both evaluation scripts to generate paper-ready figures.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.stats import wilcoxon, mannwhitneyu

RESULTS_DIR = "experiments/ablations"
FIGURES_DIR = "experiments/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)


def load_results():
    with open(f"{RESULTS_DIR}/faithfulness_results.json") as f:
        spearman_results = json.load(f)
    with open(f"{RESULTS_DIR}/judge_scores.json") as f:
        judge_results = json.load(f)
    return spearman_results, judge_results


def print_final_table(spearman_results, judge_results):
    """Prints the main results table — this goes in your README."""
    print("\n" + "="*70)
    print("MAIN RESULTS TABLE")
    print("="*70)
    print(f"{'Metric':<30} {'Baseline':>12} {'Uncertainty':>14} {'Δ':>8}")
    print("-"*70)

    rows = [
        ("Spearman r (↑)",      "spearman_r"),
        ("Coverage @ 3 (↑)",    "coverage_at_3"),
        ("Coverage @ 5 (↑)",    "coverage_at_5"),
    ]

    for label, key in rows:
        b = spearman_results["baseline"][key]["mean"]
        u = spearman_results["uncertainty_aware"][key]["mean"]
        d = u - b
        sig = " *" if abs(d) > 0.05 else ""
        print(f"{label:<30} {b:>12.3f} {u:>14.3f} {d:>+8.3f}{sig}")

    # Judge scores
    bj = judge_results["summary"]["baseline"]["mean"]
    uj = judge_results["summary"]["uncertainty"]["mean"]
    dj = uj - bj
    sig = " *" if abs(dj) > 0.5 else ""
    print(f"{'Judge score /10 (↑)':<30} {bj:>12.2f} {uj:>14.2f} {dj:>+8.2f}{sig}")

    print("="*70)
    print("* |Δ| > threshold — noteworthy difference")
    print("\nConclusion: uncertainty-aware prompting",
          "IMPROVES" if uj > bj else "does NOT improve",
          "faithfulness")


def plot_comparison(spearman_results, judge_results):
    """Bar chart comparing both conditions across all metrics."""
    metrics = ["Spearman r", "Coverage@3", "Coverage@5", "Judge score"]
    keys    = ["spearman_r", "coverage_at_3", "coverage_at_5"]

    baseline_vals = [spearman_results["baseline"][k]["mean"] for k in keys]
    baseline_vals.append(judge_results["summary"]["baseline"]["mean"] / 10)

    uncertainty_vals = [spearman_results["uncertainty_aware"][k]["mean"] for k in keys]
    uncertainty_vals.append(judge_results["summary"]["uncertainty"]["mean"] / 10)

    baseline_stds = [spearman_results["baseline"][k]["std"] for k in keys]
    baseline_stds.append(judge_results["summary"]["baseline"]["std"] / 10)

    uncertainty_stds = [spearman_results["uncertainty_aware"][k]["std"] for k in keys]
    uncertainty_stds.append(judge_results["summary"]["uncertainty"]["std"] / 10)

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars_b = ax.bar(x - width/2, baseline_vals, width,
                    yerr=baseline_stds, capsize=4,
                    color="#4C72B0", alpha=0.85, label="Baseline")
    bars_u = ax.bar(x + width/2, uncertainty_vals, width,
                    yerr=uncertainty_stds, capsize=4,
                    color="#DD8452", alpha=0.85, label="Uncertainty-aware")

    ax.set_xlabel("Faithfulness Metric")
    ax.set_ylabel("Score")
    ax.set_title("Faithfulness: Baseline vs Uncertainty-Aware Prompting\n"
                 "(Judge score normalized to [0,1])")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.15)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out = f"{FIGURES_DIR}/ablation_comparison.png"
    plt.savefig(out, dpi=150)
    print(f"Plot saved → {out}")
    plt.show()


def significance_test(spearman_results, judge_results):
    """
    Wilcoxon signed-rank test on paired per-node scores.
    Paired test is correct here — same node, two conditions.
    Reports p-value and effect direction.
    """
    print("\n── Statistical Significance (Wilcoxon signed-rank, paired) ──")

    verbalization_path = "checkpoints/verbalization_outputs.json"
    judge_path = "experiments/ablations/judge_scores.json"

    if not os.path.exists(verbalization_path) or not os.path.exists(judge_path):
        print("  Per-node data not found — run evaluation scripts first.")
        return

    with open(verbalization_path) as f:
        verb_data = json.load(f)
    with open(judge_path) as f:
        judge_data = json.load(f)["per_node"]

    # Collect paired judge scores
    baseline_judge, uncertainty_judge = [], []
    for node_id in judge_data:
        b = judge_data[node_id].get("baseline")
        u = judge_data[node_id].get("uncertainty")
        if b and u and "composite" in b and "composite" in u:
            baseline_judge.append(b["composite"])
            uncertainty_judge.append(u["composite"])

    if len(baseline_judge) < 5:
        print("  Too few paired samples for significance test.")
        return

    stat, p = wilcoxon(baseline_judge, uncertainty_judge, alternative="two-sided")
    direction = "uncertainty-aware > baseline" if np.mean(uncertainty_judge) > np.mean(baseline_judge) else "baseline > uncertainty-aware"
    print(f"  Judge score: W={stat:.1f}, p={p:.4f}  [{direction}]")
    if p < 0.05:
        print("  → Statistically significant (p < 0.05)")
    elif p < 0.1:
        print("  → Marginal significance (p < 0.1)")
    else:
        print("  → Not statistically significant (p >= 0.1)")
    print(f"  n paired samples: {len(baseline_judge)}")


if __name__ == "__main__":
    spearman_results, judge_results = load_results()
    print_final_table(spearman_results, judge_results)
    significance_test(spearman_results, judge_results)
    plot_comparison(spearman_results, judge_results)
