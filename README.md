# Kaireth

**The Pursuit of Understanding**

Kaireth is an experimental language-model adaptation research project exploring how parameter-efficient fine-tuning can specialize smaller language models for philosophical reasoning, comparative analysis, ethical exploration and reflective dialogue.

The project investigates whether a resource-constrained language model can develop more reliable, framework-aware philosophical reasoning through carefully curated data and supervised fine-tuning.

## Research Objective

To investigate the extent to which Supervised Fine-Tuning (SFT) and parameter-efficient adaptation can improve a smaller pretrained language model's ability to perform specialized philosophical tasks.

The primary focus is on dataset quality, framework-specific reasoning, model adaptation and measurable improvements over the original pretrained model.

## Intended Capabilities

- Philosophical concept explanation
- Comparative analysis across philosophical traditions
- Ethical dilemma exploration
- Argument and assumption analysis
- Framework-aware philosophical reasoning
- Socratic and reflective dialogue

## Research Methodology

1. Curate and validate a philosophically diverse instruction dataset.
2. Establish a baseline using an unmodified pretrained model.
3. Apply Supervised Fine-Tuning using QLoRA and PEFT.
4. Evaluate the adapted model against the original baseline.
5. Analyze performance, limitations and observed improvements.
6. Document experiments and maintain reproducibility.

## Technical Stack

- Python 3.12
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- BitsAndBytes
- PEFT
- TRL
- Accelerate
- uv

## Base Model

**Qwen/Qwen3-1.7B**

The model is being explored using 4-bit NF4 quantization and Low-Rank Adaptation (LoRA).

The training approach uses Quantized Low-Rank Adaptation (QLoRA), allowing parameter-efficient experimentation within limited GPU memory.

## Hardware and Environment

- GPU: NVIDIA RTX 3050 Laptop GPU (6 GB VRAM)
- RAM: 16 GB
- Environment: WSL2 Ubuntu
- Python: 3.12
- Dependency management: uv

The project is designed around a zero-cost development and experimentation constraint, using existing hardware and freely available tooling.

## Dataset Engineering

Kaireth uses a curated philosophical instruction dataset combining selected third-party material and original Kaireth-authored scenarios.

The dataset emphasizes philosophical framework coverage, response quality, human-reviewed revisions and traceable scenario provenance.

### Current Dataset Snapshot

| Metric | Current value |
|---|---:|
| Candidate records reviewed | 125 |
| Curated records | 96 |
| Represented scenarios | 9 |
| Philosophical frameworks | 15 |
| Initially approved responses | 32 |
| Approved revised responses | 64 |
| Versioned scenario groups | 5 |
| Versioned records included | 51 |

The curated dataset contains two original Kaireth scenarios, each represented across all 15 philosophical frameworks.

### Dataset Integrity

The initial curated dataset has undergone a comprehensive integrity audit.

- All 96 curated records have unique identifiers.
- All 96 exported responses match their eligible approved source content.
- All 64 revision-required candidates have approved revisions.
- Scenario-version history and source identities have been verified.
- Scenario text fingerprints are validated using SHA-256.
- Automated project tests: 81 passed.

**Dataset readiness:** The current dataset is not yet designated training-ready. Further assessment of dataset scale, scenario diversity and philosophical reasoning quality is required before meaningful training and evaluation claims can be made.

## Current Progress

### Environment and Model Preparation

- [x] Development environment established using WSL2.
- [x] GPU access verified on NVIDIA RTX 3050 6GB.
- [x] PyTorch CUDA execution validated.
- [x] BitsAndBytes NF4 quantization tested.
- [x] Qwen3-1.7B loaded locally in 4-bit NF4.
- [x] Local inference successfully tested.
- [x] Model architecture inspected.
- [x] LoRA adapters attached and verified across 196 linear modules.
- [x] Base-model freezing and trainable parameter counts verified.

### Dataset Engineering

- [x] Initial philosophical dataset assembled.
- [x] Philosophical framework coverage established across 15 frameworks.
- [x] Original Kaireth scenarios developed.
- [x] Scenario review and revision history implemented.
- [x] Human-reviewed response revisions completed.
- [x] Initial curated dataset exported.
- [x] Dataset structure and record integrity audited.
- [x] Approved response provenance verified.
- [x] Scenario-version provenance audited.
- [x] Automated tests passed (81/81).
- [ ] Further dataset expansion and diversity assessment.
- [ ] Final training-readiness assessment.

### Model Training and Evaluation

- [ ] Training feasibility validation.
- [ ] Baseline benchmarking.
- [ ] QLoRA fine-tuning experiments.
- [ ] Hyperparameter experimentation.
- [ ] Comparative evaluation against the base model.
- [ ] Analysis of framework fidelity and philosophical reasoning improvements.
- [ ] Experiment documentation and reproducibility.

## Research Scope

The initial research focuses exclusively on text-based language-model specialization through supervised fine-tuning and parameter-efficient adaptation.

Retrieval-Augmented Generation (RAG), multimodal features, multi-agent orchestration and application development are outside the initial research scope.

The primary objective is to understand and improve the model itself, rather than build a surrounding application.

## Reproducibility

Project dependencies are managed using `uv`.

The pretrained model weights are downloaded separately from Hugging Face and are not stored in this Git repository.

Dataset curation, review decisions, scenario histories and experiment artifacts are maintained to support traceability and reproducibility.

## Project Status

**Active research and development — Dataset integrity audit completed.**

The initial curated dataset has passed its structural, content-provenance and scenario-provenance checks. Further dataset-quality assessment and training-readiness work remain before the first fine-tuning experiment.

Results, experimental findings and architectural decisions will be documented as research progresses.

## Licensing

- **Source code:** MIT License. See [LICENSE](LICENSE).
- **Original Kaireth dataset material:** CC BY 4.0. See [LICENSE-DATA](LICENSE-DATA) and [DATASET_LICENSE.md](DATASET_LICENSE.md).
- **Third-party material:** Retains its respective original licence and provenance.

The CC BY 4.0 licence does not automatically apply to third-party datasets or pretrained model weights.