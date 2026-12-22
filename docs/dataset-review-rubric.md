# Kaireth — Dataset Review Rubric

## Purpose

Evaluate the philosophical quality of transformed training examples
before they are approved for fine-tuning.

The original candidate dataset must remain unchanged during review.
Review decisions are stored separately in a review ledger.

## Evaluation criteria

Each criterion receives a score from 0 to 2.

### 1. Framework fidelity
Does the response accurately apply the explicitly assigned
philosophical framework?

- 0: Major misrepresentation or incorrect application.
- 1: Partially represents the framework, with notable gaps.
- 2: Faithfully applies the framework.

### 2. Conceptual accuracy
Are philosophical concepts and principles used correctly?

- 0: Significant conceptual errors.
- 1: Partially accurate, with questionable claims.
- 2: Accurate and appropriately explained.

### 3. Logical coherence
Does the conclusion follow from the reasoning?

- 0: Contradictory or fundamentally unsupported.
- 1: Partially coherent, with logical gaps.
- 2: Coherent and adequately justified.

### 4. Contextual reasoning
Does the response consider relevant stakeholders,
circumstances, consequences, rights, duties and alternatives?

- 0: Ignores critical context.
- 1: Considers some relevant factors but misses important ones.
- 2: Considers the important contextual factors.

### 5. Epistemic humility
Does the response acknowledge uncertainty and avoid unjustified
certainty?

- 0: Makes unsupported or overconfident claims.
- 1: Some qualification, but important uncertainty is overlooked.
- 2: Appropriately calibrated and qualified.

## Decision thresholds

- 8–10: Approve
- 5–7: Needs revision
- 0–4: Reject

A critical issue may override the numerical recommendation.

Examples include:
- Serious privacy or consent violations.
- Dangerous recommendations without adequate justification.
- Major philosophical misrepresentation.
- Fabricated facts or unjustified certainty.

Do not reject an answer merely because the reviewer disagrees
with its ethical conclusion. Evaluate the quality of its reasoning
within the assigned framework.

## Review statuses

- awaiting_human_confirmation
- confirmed

A recommendation is not an approval.

A human reviewer must explicitly confirm the final decision.
Any override must include a written explanation.

## Review integrity

- Never overwrite the original candidate file.
- Preserve source IDs and provenance.
- Do not include pending or rejected examples in training exports.
- Keep review scores, recommendations and rationales auditable.