
# Kaireth — Model Selection

## Decision status

Primary model selected for initial experimentation, pending hardware feasibility validation.

## Primary candidate

- Model: Qwen/Qwen3-1.7B
- Model family: Qwen3
- Parameters: 1.7 billion
- Architecture: Dense causal language model
- Context length: 32,768 tokens
- License: Apache 2.0
- Model card: https://huggingface.co/Qwen/Qwen3-1.7B

### Selection rationale

- Provides more parameter capacity than the 0.6B fallback.
- Uses a conventional dense Transformer architecture.
- Supports conversational and reasoning-oriented tasks.
- Provides thinking and non-thinking modes.
- Suitable candidate for supervised task specialization through PEFT.

## Fallback candidate

- Model: Qwen/Qwen3-0.6B
- Model card: https://huggingface.co/Qwen/Qwen3-0.6B

Will be evaluated if the primary model cannot be trained reliably with available computing resources.

## Alternative reviewed

- Model: Qwen/Qwen3.5-0.8B
- Model card: https://huggingface.co/Qwen/Qwen3.5-0.8B

Not selected initially because its multimodal hybrid architecture introduces additional complexity that is unnecessary for our text-only research scope.

## Training strategy

- Training paradigm: Supervised Fine-Tuning (SFT)
- Adaptation method: QLoRA
- Parameter-efficient training: LoRA adapters
- Base weights: Frozen and loaded in 4-bit precision
- Initial quantization target: NF4

## Hardware constraints

- GPU: NVIDIA RTX 3050 Laptop GPU
- VRAM: 6 GB
- System RAM: 16 GB
- WSL-reported memory: 7.6 GiB

Actual training feasibility must be established through a small hardware and training smoke test.

## Research principle

Evaluate the original model before fine-tuning and compare it against the adapted model using the same held-out evaluation set.

Do not claim improvement unless supported by evaluation results.
