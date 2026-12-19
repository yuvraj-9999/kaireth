# Experiment 003: First QLoRA Training Step

## Objective
Validate that Qwen3-1.7B can complete an actual training update
using QLoRA on the available RTX 3050 6GB GPU.

## Configuration
- Base model: Qwen/Qwen3-1.7B
- Quantization: 4-bit NF4 with double quantization
- Adaptation: LoRA
- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.05
- Target modules: all-linear
- Batch size: 1
- Training sequence length: 16 tokens
- Optimizer: AdamW
- Learning rate: 1e-4
- Gradient checkpointing: Enabled

## Training procedure
1. Loaded the quantized base model.
2. Attached LoRA adapters.
3. Prepared the model for k-bit training.
4. Tokenized a sample text.
5. Generated labels from the input token sequence.
6. Performed a forward pass and calculated next-token loss.
7. Called loss.backward() to calculate gradients.
8. Called optimizer.step() to update trainable parameters.

## Results
- Training step completed successfully.
- Loss was finite: approximately 2.8169.
- LoRA gradients were successfully calculated.
- No base-model gradients were detected.
- LoRA adapter weights changed after the optimizer update.
- Peak GPU allocated memory: approximately 2.418 GiB.
- Peak GPU reserved memory: approximately 3.32 GiB.

## Conclusion
The QLoRA training pipeline successfully completed one optimizer
step on the available hardware.

This validates the basic training infrastructure, not meaningful
fine-tuning quality. The experiment used a tiny sample and does
not establish philosophical reasoning improvements.