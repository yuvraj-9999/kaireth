
# Kaireth

**The Pursuit of Understanding**

Kaireth is an experimental language-model adaptation project exploring how parameter-efficient fine-tuning can specialize smaller language models for philosophical reasoning, comparative analysis, ethical exploration and reflective dialogue.

## Research Objective

To investigate the extent to which supervised fine-tuning and parameter-efficient adaptation can improve a resource-constrained language model's ability to perform specialized philosophical tasks.

## Intended Capabilities

- Philosophical concept explanation
- Comparative analysis across philosophical traditions
- Ethical dilemma exploration
- Argument and assumption analysis
- Socratic and reflective dialogue

## Research Methodology

1. Curate and validate a philosophically diverse instruction dataset.
2. Establish a baseline using an unmodified pretrained model.
3. Apply Supervised Fine-Tuning using QLoRA.
4. Evaluate the adapted model against the original baseline.
5. Analyze performance, limitations and observed improvements.

## Initial Technical Stack

- Python 3.12
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- BitsAndBytes
- PEFT
- TRL
- Accelerate
- Gradio (planned for local demonstration)

## Initial Model Candidate

Qwen/Qwen3-1.7B

The model is being explored using 4-bit NF4 quantization and LoRA adapters.

## Current Progress

- [x] Development environment established using WSL2.
- [x] GPU access verified on NVIDIA RTX 3050 6GB.
- [x] PyTorch CUDA execution validated.
- [x] BitsAndBytes NF4 quantization tested.
- [x] Qwen3-1.7B loaded locally in 4-bit NF4.
- [x] Local inference successfully tested.
- [x] Model architecture inspected.
- [x] LoRA adapters attached and verified across  196 linear layers.
- [x] Base-model freezing and trainable parameter counts verified.
- [ ] Training feasibility validation.
- [ ] Philosophical dataset engineering.
- [ ] Baseline benchmarking.
- [ ] QLoRA fine-tuning experiments.
- [ ] Comparative evaluation.
- [ ] Local conversational demonstration.

## Research Scope

The initial research focuses on text-based language-model specialization through fine-tuning.

Retrieval-augmented generation, multimodal features and multi-agent orchestration are outside the initial implementation scope.

## Reproducibility

Project dependencies are managed using `uv`.

The pretrained model weights are downloaded separately from Hugging Face and are not stored in this Git repository.

## Project Status

Active research and development.

Results and architectural decisions will be documented as experimentation progresses.

## Licensing

- **Source code:** MIT License. See [LICENSE](LICENSE).
- **Original Kaireth dataset material:** CC BY 4.0. See [LICENSE-DATA](LICENSE-DATA) and [DATASET_LICENSE.md](DATASET_LICENSE.md).
- **Third-party material:** Retains its respective original licence and provenance.

The CC BY 4.0 licence does not automatically apply to third-party datasets or pretrained model weights.
