# Faithful Explanation Generation for GNN Predictions via Uncertainty-Aware Attribution

> **Research question:** Does exposing attribution uncertainty to an LLM improve the faithfulness of its generated explanations for GNN-based fraud predictions?

---

## Motivation

Explainability methods like GNNExplainer produce feature importance scores — but these are numbers, not explanations. LLMs can verbalize them into natural language, but do the resulting explanations actually reflect the model's reasoning? This project investigates whether feeding *uncertainty* over attributions alongside the scores improves **faithfulness** of LLM-generated explanations.

This work is inspired by:
- Stengel-Eskin et al., **LAQuer** — localized attribution in generated content
- Stengel-Eskin et al., **MAgICoRe** — multi-agent iterative refinement
- Work on pragmatic uncertainty verbalization

---

## Pipeline

```
[IEEE-CIS Fraud Graph]
        ↓
[Stage 1] GNN Training (GraphSAGE + MC Dropout)
        ↓
[Stage 2] Attribution Extraction (GNNExplainer × MC samples → mean + variance)
        ↓
[Stage 3] LLM Verbalization (two conditions: baseline vs uncertainty-aware)
        ↓
[Stage 4] Faithfulness Evaluation (attribution rank correlation + LLM-as-judge)
        ↓
[Ablation] Does uncertainty signal improve faithfulness scores?
```

---


---

## Quick Start (Minimal)

```bash
!pip install -r requirements.txt
ollama pull phi

python data/preprocess.py
python models/train.py
python attribution/uncertainty_attribution.py
python verbalization/llm_verbalizer.py
```

## Setup

### 1. Install dependencies

```bash
# On Colab — run these cells first
!pip install -r requirements.txt

#For PyTorch Geometric (if needed):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
```

### 2. Download dataset

Download from [Kaggle IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data):
- `train_transaction.csv`
- `train_identity.csv`

Place both in `data/raw/`.

### 3. Run pipeline

```bash
# Preprocess
python data/preprocess.py

# Train GNN
python models/train.py

# Extract attributions with uncertainty
python attribution/uncertainty_attribution.py

# Verbalize with LLM (set your API key first)
python verbalization/llm_verbalizer.py

# Evaluate faithfulness
python evaluation/faithfulness_metrics.py
```

---

## Project Structure

```
faithful-gnn-explanations/
├── data/
│   ├── datasets/                        # download Kaggle CSVs here
│   ├── processed/                  # fraud_graph.pt (auto-generated)
│   └── preprocess.py
├── models/
│   ├── gnn.py                      # GraphSAGE + MC Dropout
│   └── train.py
├── attribution/
│   └── uncertainty_attribution.py  # GNNExplainer × MC → ranked features + confidence
├── verbalization/
│   ├── prompt_templates.py         # baseline vs uncertainty-aware prompts
│   └── llm_verbalizer.py           # LLM API calls + response parsing
├── evaluation/
│   ├── faithfulness_metrics.py     # rank correlation + LLM-as-judge
│   └── judge_llm.py
├── experiments/
│   └── ablations/                  # results tables and plots
├── paper_notes.md
├── requirements.txt
└── README.md
```

---

## Results (to be filled after experiments)

| Condition | Faithfulness (rank corr ↑) | Judge score ↑ |
|---|---|---|
| Baseline (no uncertainty) | — | — |
| Uncertainty-aware | — | — |

---

## Key Design Decisions

- **MC Dropout over GNNExplainer runs** — uncertainty is estimated by running GNNExplainer N times on different dropout masks, then measuring variance in the resulting attribution scores. This is more principled than single-pass attribution.
- **Two faithfulness metrics** — (1) Spearman rank correlation between attribution scores and features mentioned in the LLM explanation; (2) LLM-as-judge scoring for groundedness. Using two metrics reduces single-metric gaming.
- **Ablation is the contribution** — the core research claim is tested by comparing the two prompt conditions head-to-head, holding everything else constant.

## Known Limitations
- **Local LLM inference (Ollama) can be slow or unstable on CPU-only systems
- **Small models (e.g., phi) may produce weak or poorly formatted explanations
- **Larger models (mistral, llama3) require more RAM and may timeout
- **LLM output quality depends heavily on model choice

## The core contribution is the uncertainty-aware attribution pipeline, not the specific LLM used.

---

---

## Note on LLM Usage

- This project uses **local LLM inference via Ollama** for explanation generation.

- The LLM component is configurable and not central to the core contribution of this work.  
- Model performance (speed and output quality) may vary depending on system capabilities and chosen model size.

- The primary focus of this project is the **uncertainty-aware attribution pipeline**, which is independent of the specific LLM used.

---

## paper_notes.md

See `paper_notes.md` for detailed connections to related work and positioning of this project relative to existing literature.


