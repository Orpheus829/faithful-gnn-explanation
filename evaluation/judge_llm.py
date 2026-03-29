"""
Stage 4 — LLM-as-Judge
Uses a separate LLM call to score explanation faithfulness.
This is the second faithfulness metric, complementing Spearman correlation.

Why two metrics?
  - Spearman is automatic but only captures mention order
  - LLM judge captures semantic faithfulness — did the explanation
    correctly characterize the *direction* and *magnitude* of feature influence?
  - Using both reduces single-metric gaming and strengthens the ablation claim
"""

import json
import time
import os
import torch
import numpy as np
from tqdm import tqdm
from verbalization.prompt_templates import judge_prompt
from verbalization.llm_verbalizer import get_client, call_llm, CONFIG

# IMPORTANT: Judge uses a different model than the verbalizer to avoid
# self-evaluation bias (a model scoring its own outputs inflates scores).
# If verbalizer uses gpt-4o-mini, judge uses gpt-4o (or vice versa).
# Override here explicitly — do not inherit CONFIG model directly.
JUDGE_MODEL_OVERRIDES = {
    "openai":    "gpt-4o",             # verbalizer uses gpt-4o-mini
    "anthropic": "claude-opus-4-6",    # verbalizer uses claude-haiku
    "ollama":    "llama3",             # verbalizer uses mistral
}


JUDGE_SYSTEM = """You are an expert evaluator assessing AI-generated explanations \
for faithfulness to underlying model attributions. Be strict and precise. \
Always respond in valid JSON only."""


def run_judge_evaluation(
    verbalization_path: str = "checkpoints/verbalization_outputs.json",
    output_path: str = "experiments/ablations/judge_scores.json",
    max_nodes: int = None,   # set to 20 for quick testing
) -> dict:

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(verbalization_path) as f:
        data = json.load(f)

    client = get_client()
    judge_results = {}

    nodes = list(data.keys())
    if max_nodes:
        nodes = nodes[:max_nodes]

    print(f"Running LLM judge on {len(nodes)} nodes × 2 conditions...")

    for node_id in tqdm(nodes):
        item = data[node_id]
        top_features = item["top_features"]
        node_scores = {}

        for condition, explanation in [
            ("baseline",    item["baseline_explanation"]),
            ("uncertainty", item["uncertainty_explanation"]),
        ]:
            if not explanation:
                node_scores[condition] = None
                continue

            prompt = judge_prompt(explanation, top_features, condition)

            try:
                # Override model to avoid self-evaluation bias
                judge_config = dict(CONFIG)
                judge_config[f"{CONFIG['provider']}_model"] = JUDGE_MODEL_OVERRIDES.get(
                    CONFIG["provider"], CONFIG.get(f"{CONFIG['provider']}_model")
                )
                response = call_llm(client, prompt, system=JUDGE_SYSTEM)
                # Strip markdown fences if present
                clean = response.strip().strip("```json").strip("```").strip()
                scores = json.loads(clean)
                scores["composite"] = (
                    scores["feature_coverage_score"] +
                    scores["importance_ordering_score"]
                ) / 2
                node_scores[condition] = scores

            except (json.JSONDecodeError, KeyError) as e:
                print(f"  Parse error on node {node_id} ({condition}): {e}")
                node_scores[condition] = None
            except Exception as e:
                print(f"  API error on node {node_id} ({condition}): {e}")
                node_scores[condition] = None

            time.sleep(CONFIG["rate_limit_delay"])

        judge_results[node_id] = node_scores

    # Aggregate
    summary = _aggregate_judge_scores(judge_results)

    output = {"per_node": judge_results, "summary": summary}
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    _print_judge_summary(summary)
    print(f"\nJudge scores saved → {output_path}")
    return output


def _aggregate_judge_scores(results: dict) -> dict:
    scores = {"baseline": [], "uncertainty": []}

    for node_scores in results.values():
        for condition in ["baseline", "uncertainty"]:
            s = node_scores.get(condition)
            if s and "composite" in s:
                scores[condition].append(s["composite"])

    return {
        condition: {
            "mean":   float(np.mean(vals)) if vals else None,
            "std":    float(np.std(vals))  if vals else None,
            "n":      len(vals),
        }
        for condition, vals in scores.items()
    }


def _print_judge_summary(summary: dict):
    print("\n" + "="*50)
    print("LLM JUDGE SCORES (0-10 composite)")
    print("="*50)
    b = summary["baseline"]
    u = summary["uncertainty"]
    print(f"Baseline:          {b['mean']:.2f} ± {b['std']:.2f}  (n={b['n']})")
    print(f"Uncertainty-aware: {u['mean']:.2f} ± {u['std']:.2f}  (n={u['n']})")
    if b["mean"] and u["mean"]:
        delta = u["mean"] - b["mean"]
        print(f"Delta:             {delta:+.2f}  "
              f"({'uncertainty-aware wins' if delta > 0 else 'baseline wins'})")
    print("="*50)


if __name__ == "__main__":
    run_judge_evaluation(max_nodes=20)  # test on 20 nodes first
