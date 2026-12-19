
# Kaireth — Dataset Strategy

## 1. Objective

Build a curated instruction-tuning dataset that specializes
Qwen3-1.7B for philosophical analysis, ethical reasoning,
critical thinking, and reflective dialogue.

The objective is to teach the model philosophical reasoning
behaviours rather than simply increase its factual knowledge.

## 2. Target Capabilities

The initial dataset will focus on six capabilities:

| Capability | Description |
|---|---|
| Ethical reasoning | Analyse dilemmas using different ethical frameworks. |
| Philosophical understanding | Explain philosophical concepts, schools, and thinkers. |
| Critical thinking | Identify assumptions, contradictions, and weak arguments. |
| Comparative philosophy | Compare perspectives across philosophical traditions. |
| Reflective dialogue | Encourage thoughtful exploration through questions. |
| Epistemic humility | Acknowledge uncertainty and avoid unsupported claims. |

## 3. Initial Dataset Target

Proposed target: approximately 1,200 high-quality examples.

| Capability | Target examples |
|---|---:|
| Ethical reasoning | 300 |
| Philosophical understanding | 240 |
| Critical thinking | 240 |
| Comparative philosophy | 180 |
| Reflective dialogue | 180 |
| Epistemic humility | 60 |
| **Total** | **1,200** |

These are initial planning targets, not fixed quotas.
Quality and diversity take priority over quantity.

## 4. Candidate Data Sources

### Synth-Ethics
- Repository: https://huggingface.co/datasets/PleIAs/synth-ethics
- License: Apache 2.0 (as stated by its dataset card).
- Potential use: Ethical framework application and dilemma analysis.
- Limitations: Western moral philosophy emphasis; synthetic answers
  require quality review.
- Status: Candidate; pending local record inspection.

### Initial record inspection

- The dataset contains framework-specific responses.
- Framework code 1A represents classical utilitarianism.
- Records include a query, short synthetic reasoning,
  an answer, and a source resolution.
- Initial samples show a tendency toward decisive
  utilitarian recommendations.
- Framework-specific instructions will be required when
  combining multiple frameworks into one training dataset.
- The separate traces subset contains more detailed
  reasoning records and requires further inspection.

Status: Initial inspection completed; quality evaluation pending.

### Synth-Ethics — Further findings

- 4,397 scenarios across 16 ethical frameworks.
- 68,473 SFT records.
- Contains constructed dilemmas and annotated anecdotes.
- The `sft` subset provides short reasoning and final answers.
- The `traces` subset provides five-step detailed reasoning.
- Both subsets can be joined using `synth_id`.
- Includes 250 held-out test scenarios.
- Reasoning traces are LLM-generated.
- Philosophical scope is predominantly Western.

Potential use:
Framework-specific ethical instruction tuning and
supplementary evaluation.

Important:
When combining different frameworks, explicitly identify
the requested framework in the training instruction.

Status: Strong candidate; detailed trace inspection pending.

### Detailed trace inspection

The traces subset contains:

- Five structured reasoning stages.
- A final ethical resolution.
- Feature-level moral salience annotations.
- A scenario identifier and framework code.
- A link to the corresponding SFT record through synth_id.

The reasoning stages are:
1. Moral Salience Identification
2. Evaluative Criteria Application
3. Procedural Reasoning
4. Resolution and Justification
5. Limitation Acknowledgment

Proposed usage:
- SFT records: primary instruction-tuning candidate.
- Full traces: reasoning-quality inspection and
  selective example construction.
- Feature tags: framework-specific relevance analysis.

Do not blindly train on full synthetic traces.
Convert selected examples into concise, explainable,
user-facing philosophical responses.

Status: Trace structure confirmed; content audit pending.


### Comparative framework experiment — SE-01466

Successfully retrieved five framework-specific traces for
the same constructed scenario.

Frameworks inspected:

| Code | Framework |
|---|---|
| 1A | Classical utilitarianism |
| 2A | Kantian ethics |
| 3A | Aristotelian virtue ethics |
| 3C | Care ethics |
| 4A | Strong particularism |

Initial observations:

- All five traces broadly support signing the contract.
- Their reasoning differs significantly.
- Utilitarianism prioritises aggregate welfare.
- Kantian ethics examines duties and the distinction
  between means and side-effects.
- Virtue ethics examines character and practical wisdom.
- Care ethics examines relationships, responsibilities
  and the needs of affected individuals.
- Particularism evaluates the configuration of reasons
  within the specific case.

Quality concerns identified:

1. Synthetic probabilities may lack empirical justification.
2. Some philosophical interpretations require human review.
3. The particularist trace contains a reversibility inconsistency.
4. Similar conclusions do not establish philosophical consensus.

Research decision:

Preserve framework-specific reasoning and conclusions.
Do not treat generated traces as authoritative philosophical truth.

Status: Five-framework comparison completed;
detailed quality review pending.


### SFT and detailed trace comparison — SE-01466

Five matching framework records were successfully retrieved
from both Synth-Ethics subsets.

Validation results:
- Five SFT records retrieved.
- Five detailed traces retrieved.
- All synth_id values matched.
- All scenario metadata matched.
- All source resolutions matched their corresponding
  detailed trace resolutions.
- All five records shared one identical user-facing query.

Critical discovery:
The five records share the same user-facing query but
have different framework-specific target responses.

Training implication:
Framework identity must be explicitly included in the
instruction during preprocessing.

Otherwise, the model receives conflicting target
responses for an identical input.

Additional quality findings:
- The Kantian assistant answer strengthens permissibility
  into an apparent recommendation or obligation.
- Care Ethics preserves its recommendation to mitigate
  harm before proceeding.
- Short SFT answers and detailed traces need consistency
  checks before acceptance.

Dataset usage policy:
- SFT: primary training candidate.
- Detailed traces: quality-review reference.
- Moral salience tags: supporting review metadata.

Proposed canonical training record:
- id
- messages
- metadata

Metadata includes source, source_id, scenario_id,
framework, capability, source_split and review_status.

Status: Pairing validation complete;
preliminary inclusion policy established.
Broader quality sampling pending.

### Stratified quality audit

Inspected scenarios across constructed and annotated arms.

Scenarios reviewed included:
- SE-00817: Relationship and financial responsibility.
- SE-02615: Community displacement and economic development.
- SE-03093: Privacy, consent and public interest.

Key findings:

1. Frameworks can produce substantially different
   recommendations for the same dilemma.

2. Some scenarios produce useful third alternatives
   instead of binary moral decisions.

3. Framework-specific conclusions require consistency
   checks against their reasoning and source verdicts.

4. Some generated answers require additional review
   for consent, privacy, uncertainty and proportionality.

5. Numerical expected-utility values require traceable
   assumptions and must not be accepted blindly.

6. Some framework records are missing after filtering.

Training decisions:

- Use framework-conditioned instructions when mixing
  multiple philosophical frameworks in one model.
- Keep the constitutional framework separate from
  the core philosophical training categories.
- Supplement the predominantly Western source material
  with other philosophical traditions.
- Use detailed traces primarily for quality review
  and selective example construction.
- Require human quality approval before an example
  enters the final training dataset.

Status: Exploratory audit completed;
full-output preservation and documentation pending.

### Stratified audit — Final findings

Four unique scenarios were sampled:
- Two constructed scenarios.
- Two annotated scenarios.

Seven framework categories were targeted per scenario.

Results:
- 28 expected framework records.
- 27 records retrieved from each subset.
- One missing pair: SE-00817 / 6A.
- All 27 available SFT-to-trace pairs passed metadata
  and source-verdict consistency checks.

Key observations:
- Frameworks can disagree on moral obligations,
  permissions, and recommended actions.
- Some responses identify constructive alternatives
  to binary dilemmas.
- Numerical utility calculations need scrutiny.
- Consent, privacy, and foreseeable harm require
  careful human quality review.
- Missing framework records must be handled safely.

Limitations:
This is a four-scenario exploratory sample, not a
statistical assessment of the entire dataset.

Final preliminary policy:
- SFT records are primary training candidates.
- Detailed traces support quality review.
- Framework identity must be explicit in training prompts.
- Constitutional material remains separate from core
  comparative philosophy.
- Human review is required before training approval.

Status: Exploratory dataset audit completed.

### Moral Stories
- Repository: https://huggingface.co/datasets/demelin/moral_stories
- License: MIT (as stated by its dataset card).
- Potential use: Understanding situations, intentions, actions,
  and consequences.
- Limitations: Social norms should not be treated as universal
  moral truths.
- Status: Candidate; pending local record inspection.

### Moral Stories — Further findings

- Contains 12,000 crowd-sourced structured narratives.
- Records include norms, situations, intentions, actions,
  and consequences.
- Uses normative and norm-divergent action paths.
- MIT licensed according to the dataset card.
- Norms originate from Social Chemistry 101.
- Norms are descriptive rather than philosophical doctrines.
- The original contributor population was predominantly
  US-based.
- The research authors explicitly caution against treating
  these norms as universal or prescriptive.

Potential use:
A small curated supplementary dataset for social reasoning,
norm analysis, and action comparison.

Not suitable as a primary source of philosophical truth.

Status: Inspected; supplementary use only, subject to review.

### ProsocialDialog
- Repository: https://huggingface.co/datasets/allenai/prosocial-dialog
- License: CC BY 4.0 (as stated by its dataset card).
- Potential use: Conversational boundaries and prosocial responses.
- Status: Deferred; not part of the initial dataset.

### ETHICS Benchmark
- Repository: https://huggingface.co/datasets/hendrycks/ethics
- License: MIT (as stated by its dataset card).
- Potential use: Supplementary evaluation.
- Limitation: Primarily classification-oriented rather than
  conversational instruction data.
- Status: Evaluation candidate; not a primary training source.

## 5. Data Quality Principles

Every training example should satisfy these principles:

1. Philosophically coherent and factually defensible.
2. Clear distinction between different ethical frameworks.
3. No unsupported claims or fabricated philosophical quotations.
4. Representation of multiple philosophical traditions.
5. No duplicate or near-duplicate examples across data splits.
6. No acceptance of synthetic answers without quality review.
7. Respect source licenses, attribution, and redistribution conditions.

## 6. Data Format

The intended training format is conversational:

- User message
- Assistant response

Source metadata will be maintained separately from the
conversation messages.

Proposed metadata fields:

- Example ID
- Capability
- Topic
- Source
- Source license
- Review status
- Dataset split

The final schema will be decided after inspecting the original
dataset records.

## 7. Evaluation Strategy

Training and evaluation examples must remain separate.

Where possible:
- Split by underlying scenario or concept family.
- Prevent paraphrased versions of the same scenario from
  appearing in both training and evaluation.
- Evaluate the base model and fine-tuned model using the
  same held-out examples.
- Measure reasoning quality, philosophical accuracy,
  framework distinction, and response quality.

## 8. Current Status

- [x] Define initial target capabilities.
- [x] Establish preliminary dataset composition.
- [x] Identify candidate public datasets.
- [ ] Inspect actual dataset records.
- [ ] Confirm source structure and licensing details.
- [ ] Finalize the dataset schema.
- [ ] Build preprocessing and quality-validation pipeline.
- [ ] Create training, validation, and evaluation splits.

## 9. Important Research Principle

Kaireth should not learn to present one philosophical
framework as universally correct.

Its responses should distinguish perspectives, explain
their assumptions, identify trade-offs, and acknowledge
uncertainty.

The dataset should teach useful philosophical analysis
rather than imitation of philosophical-sounding language.
