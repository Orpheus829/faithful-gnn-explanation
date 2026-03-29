from dotenv import load_dotenv
load_dotenv()

"""
Stage 3 — LLM Verbalizer
Runs both prompt conditions (baseline + uncertainty-aware) for each node
and saves outputs for faithfulness evaluation in Stage 4.

Supports OpenAI and Anthropic APIs. Set LLM_PROVIDER in config.
For free usage, point to a local Ollama model (see config).
"""

import os
import json
import time
import torch
from tqdm import tqdm
from openai import OpenAI

from verbalization.prompt_templates import (
    SYSTEM_PROMPT,
    baseline_prompt,
    uncertainty_aware_prompt,
)


# ── Config ───────────────────────────────────────────────────────────────────
CONFIG = {
    # Options: "openai" | "anthropic" | "ollama". Used ollama
    "provider":"ollama",
    "ollama_model": "phi",
    "ollama_base_url": "http://localhost:11434",

    "temperature": 0.3,                  # low temp for consistent, grounded output
    "max_tokens": 120,
    "output_dir": "checkpoints",
    "rate_limit_delay": 0.1,             # seconds between API calls
}

# Recommended upgrades:
# "gemma:2b"  -> better balance
# "mistral"   -> higher quality (slower)
# "llama3"    -> best quality (heavy)


# ---- Ollama Client--------------------------------------------
def get_client():
    return OpenAI(
        base_url=f"{CONFIG['ollama_base_url']}/v1",
            api_key="ollama",
            timeout = 120
    )

#--------------LLM Call-----------------------------------------
def call_llm(client, prompt: str, system: str = SYSTEM_PROMPT) -> str:
    """Single LLM call — provider-agnostic."""
    try:
        response = client.chat.completions.create(
            model = CONFIG["ollama_model"],
            messages=[
                    {"role":"system", "content":system},
                    {"role":"user", "content": prompt},
            ],
            temperature=CONFIG["temperature"],
            max_tokens=CONFIG["max_tokens"],
            timeout = 30,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"LLM error: {e}")
        return ""



def verbalize_all(
    attribution_path: str = "checkpoints/attribution_reports.pt",
    mc_path: str = "checkpoints/mc_outputs.pt",
):
    print("Loading attribution reports...")
    saved = torch.load(attribution_path, map_location="cpu", weights_only=False)
    mc_saved = torch.load(mc_path, map_location="cpu", weights_only=False)

    reports = saved["reports"]
    labels = saved["labels"]
    nodes = saved["nodes_to_explain"]
    nodes = nodes[:3]
    mc_out = mc_saved["mc_out"]

    client = get_client()
    results = {}

    print(f"\nVerbalizing {len(nodes)} nodes with 2 conditions each...")
    print(f"Provider: {CONFIG['provider']}\n")

    for node_idx in tqdm(nodes):
        top_features = reports[node_idx]
        label = labels[node_idx]
        prediction = "FRAUDULENT" if label == 1 else "LEGITIMATE"

        # Mean probability from MC Dropout as confidence
        mean_prob = mc_out["mean_probs"][node_idx]
        confidence = float(mean_prob[label])

        # ── Condition A: Baseline ────────────────────────────────────────────
        prompt_a = baseline_prompt(
            node_id=node_idx,
            prediction=prediction,
            confidence=confidence,
            top_features=top_features,
        )
        try:
            explanation_a = call_llm(client, prompt_a)
        except Exception as e:
            print(f"  Error on node {node_idx} (baseline): {e}")
            explanation_a = ""
        time.sleep(CONFIG["rate_limit_delay"])

        # ── Condition B: Uncertainty-aware ───────────────────────────────────
        prompt_b = uncertainty_aware_prompt(
            node_id=node_idx,
            prediction=prediction,
            confidence=confidence,
            top_features=top_features,
        )
        try:
            explanation_b = call_llm(client, prompt_b)
        except Exception as e:
            print(f"  Error on node {node_idx} (uncertainty-aware): {e}")
            explanation_b = ""
        time.sleep(CONFIG["rate_limit_delay"])

        results[node_idx] = {
            "node_idx": node_idx,
            "label": label,
            "prediction": prediction,
            "confidence": confidence,
            "top_features": top_features,
            "baseline_explanation": explanation_a,
            "uncertainty_explanation": explanation_b,
            "baseline_prompt": prompt_a,
            "uncertainty_prompt": prompt_b,
        }

    # Save
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    out_path = os.path.join(CONFIG["output_dir"], "verbalization_outputs.json")

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nVerbalization outputs saved → {out_path}")
    print(f"Total nodes verbalized: {len(results)}")

    # Print one example
    sample = results[nodes[0]]
    print(f"\n── Sample (node {nodes[0]}, {sample['prediction']}) ──")
    print(f"\nBaseline:\n{sample['baseline_explanation']}")
    print(f"\nUncertainty-aware:\n{sample['uncertainty_explanation']}")

    return results


if __name__ == "__main__":
    verbalize_all()
