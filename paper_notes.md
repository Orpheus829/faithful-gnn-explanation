# Paper Notes — Connections to Related Work

## How this project relates to Stengel-Eskin's research

### Primary connection: Confidence Estimation and Calibration

**Stengel-Eskin et al., "Multi-agent pragmatic reasoning for better calibration" (NeurIPS 2024)**

This paper investigates how agents can reason about calibrated confidence
to produce better-calibrated outputs. Our work extends this intuition to
the explanation domain: we ask whether a language model, when given
*calibrated uncertainty signals* over feature attributions, produces
explanations that are more faithful to the underlying model's reasoning.

Our uncertainty-aware prompting condition is directly inspired by this —
we operationalize "calibrated confidence" as MC Dropout variance over
GNNExplainer attribution runs, then pass this signal to the LLM as
explicit HIGH/MEDIUM/LOW confidence labels.

**Nguyen et al., "Attribution-based steering for multimodal models" (2025)**

This work uses attribution signals to *steer* model outputs. Our project
is a complementary investigation: rather than steering model behavior, we
ask whether attribution signals can steer *explanation quality*. The
faithfulness evaluation we design could be applied to their setting as well.

---

### Secondary connection: Ambiguity and Underspecification

Attribution scores are inherently uncertain — the same prediction can be
explained by different feature subsets. This connects to Stengel-Eskin's
work on ambiguity: our MC Dropout approach to attribution uncertainty is
essentially modeling the *underspecification* of explanations given a
single trained model. A model's reasoning is not deterministic — different
stochastic forward passes yield different attribution profiles, and we
argue this variance should be communicated to downstream consumers.

---

## Other papers

### GNNExplainer (Ying et al., NeurIPS 2019)
- We use this directly for feature-level attribution
- Key idea: masks edges/features to maximize mutual information with prediction
- Our extension: run it N times under MC Dropout to get attribution variance

### MC Dropout (Gal & Ghahramani, ICML 2016)
- Dropout at inference = sampling from approximate posterior
- We apply this not just to predictions but to the explanations themselves
- Key insight: uncertainty in the model's reasoning should propagate to
  uncertainty in the explanation

### Jacovi & Goldberg, "Towards Faithfully Interpretable NLP Systems" (ACL 2020)
- Defines faithfulness as: an explanation reflects the actual reasoning
  process of the model, not just a plausible-sounding post-hoc story
- Our Spearman metric operationalizes their definition:
  a faithful explanation should mention features in proportion to their
  actual importance to the model, not in proportion to how suspicious
  they sound to a human reader
- Key distinction they draw: faithfulness ≠ plausibility. Our baseline
  condition may produce plausible explanations that are unfaithful.
  Our ablation tests whether uncertainty signals close that gap.

---

## Positioning statement (for cold email / paper_notes)

> "Most work on LLM-generated explanations evaluates plausibility —
> does the explanation sound reasonable? We instead evaluate faithfulness:
> does the explanation reflect what the model actually computed?
> We show that providing the LLM with calibrated attribution uncertainty
> (estimated via MC Dropout) significantly improves explanation faithfulness
> on a financial fraud detection benchmark, as measured by attribution rank
> correlation and LLM-as-judge scoring."

This positions the work relative to:
- Jacovi & Goldberg (faithfulness vs plausibility distinction)
- Stengel-Eskin NeurIPS 2024 (calibrated confidence improving output quality)
- Nguyen et al. 2025 (attribution as a signal for steering LLM behavior)
