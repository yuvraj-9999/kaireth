
# Experiment 001 — Qwen3-1.7B Base Model Inference

## Objective

Validate that Qwen3-1.7B can be loaded locally using 4-bit NF4 quantization and generate a response on the available GPU.

## Environment

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU
- VRAM: 6 GB
- Python: 3.12.3
- PyTorch: 2.16.0+cu132
- Transformers: 5.27.1
- BitsAndBytes: 0.51.0
- Accelerate: 1.16.0

## Model

- Repository: Qwen/Qwen3-1.7B
- Quantization: 4-bit NF4
- Compute dtype: FP16
- Double quantization: Enabled
- Device: CUDA

## Results

- Tokenizer loading: Successful
- Model loading: Successful
- Quantization: Confirmed
- Model device: cuda:0
- Model memory footprint: 1.236 GiB
- GPU memory allocated: 1.258 GiB
- GPU memory reserved: 2.174 GiB
- Peak GPU allocation during generation: 1.277 GiB
- Text generation: Successful

## Prompt

What is the difference between living a good life and living a successful life?

## Observation

The base model generated a coherent introductory distinction between personal fulfilment and external achievement.

The output was limited to 64 generated tokens and was therefore truncated.

## Conclusion

Qwen3-1.7B successfully loads in 4-bit NF4 format and performs local inference on the RTX 3050 6GB GPU.

This establishes inference feasibility only. QLoRA training feasibility remains to be tested.

## Limitations

- No LoRA adapters were attached.
- No fine-tuning was performed.
- Training memory requirements have not been measured.
- Philosophical response quality has not yet been formally evaluated.
