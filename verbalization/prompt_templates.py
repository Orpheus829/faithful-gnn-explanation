"""
Stage 3 — Prompt Templates (STRICT FINAL VERSION)

Goal:
- Zero hallucination
- Strict grounding
- Enforced structure
- Correct uncertainty handling
"""

# ── SYSTEM PROMPT ───────────────────────────────────────────────

SYSTEM_PROMPT = """You are a financial fraud analyst.

STRICT RULES:
- Use ONLY the feature names exactly as given.
- Do NOT guess or infer what a feature represents.
- Do NOT introduce external concepts (e.g., transaction amount, location, behavior).
- Base reasoning ONLY on feature importance scores and provided confidence labels.
- If information is insufficient, explicitly say so.
- Do NOT use vague language.

Your explanation must be factual, grounded, and concise.
"""


# ── BASELINE PROMPT ─────────────────────────────────────────────

def baseline_prompt(
    node_id: int,
    prediction: str,
    confidence: float,
    top_features: list[dict],
) -> str:

    feature_lines = "\n".join(
        f"  - {f['feature']}: importance score = {f['importance']:+.4f}"
        for f in top_features
    )

    return f"""A graph neural network analyzed transaction #{node_id} and predicted it is {prediction} (model confidence: {confidence:.1%}).

Top contributing features (ranked):
{feature_lines}

Task:
Write a concise explanation (3-5 sentences).

STRICT REQUIREMENTS:
- Explicitly reference feature names from the list.
- Do NOT interpret what features mean.
- Do NOT add external assumptions.
- Do NOT use vague phrases like:
  "these features suggest", "pattern", "may indicate", "could be"
- Focus only on relative importance of features.

You MUST follow this exact format:

Top features: <comma-separated feature names>

Explanation: <2-3 sentences referencing importance scores only>

Confidence note: <one sentence>

If this format is not followed exactly, the answer is invalid.
"""


# ── UNCERTAINTY-AWARE PROMPT ────────────────────────────────────

def uncertainty_aware_prompt(
    node_id: int,
    prediction: str,
    confidence: float,
    top_features: list[dict],
) -> str:

    feature_lines = "\n".join(
        f"  - {f['feature']}: importance = {f['importance']:+.4f} "
        f"[confidence: {f['confidence_level'].upper()}]"
        for f in top_features
    )

    return f"""A graph neural network analyzed transaction #{node_id} and predicted it is {prediction} (model confidence: {confidence:.1%}).

Top contributing features with attribution confidence:
{feature_lines}

Confidence guide:
- HIGH → stable influence
- MEDIUM → moderate stability
- LOW → unstable, unreliable

Task:
Write a concise explanation (3-5 sentences).

STRICT REQUIREMENTS:
- Use ONLY provided feature names.
- Do NOT interpret feature meaning.
- Do NOT introduce HIGH or MEDIUM unless explicitly present.
- Do NOT use vague phrases like:
  "these features suggest", "pattern", "may indicate", "could be"

CRITICAL RULE:
If ALL features are LOW:
- You MUST explicitly write:
  "All features have LOW confidence, so this explanation is unreliable."
- Do NOT give conditional or vague statements.
- Do NOT imply strong evidence.

You MUST follow this exact format:

Top features: <comma-separated feature names>

Explanation: <2-3 sentences referencing importance scores>

Confidence note: <explicit reliability statement>

If this format is not followed exactly, the answer is invalid.
"""


# ── JUDGE PROMPT (Stage 4) ──────────────────────────────────────

def judge_prompt(
    explanation: str,
    top_features: list[dict],
    condition: str,
) -> str:

    feature_summary = ", ".join(
        f"{f['feature']} ({f['importance']:+.3f})"
        for f in top_features[:5]
    )

    return f"""You are evaluating explanation faithfulness.

GROUND TRUTH FEATURES:
{feature_summary}

EXPLANATION ({condition}):
\"\"\"{explanation}\"\"\"

Score:

1. FEATURE COVERAGE (0-10)
- Do top features appear?

2. IMPORTANCE ALIGNMENT (0-10)
- Are higher importance features emphasized more?

STRICT:
- Do NOT infer feature meanings.
- Only compare presence and emphasis.

Return JSON:
{{
  "feature_coverage_score": <0-10>,
  "importance_ordering_score": <0-10>,
  "reasoning": "<one sentence>"
}}"""