
# Experiment 002 — LoRA Adapter Attachment

## Objective

Validate the integration of PEFT LoRA adapters with the 4-bit quantized Qwen3-1.7B base model.

## Configuration

- Base model: Qwen/Qwen3-1.7B
- Quantization: 4-bit NF4
- Compute dtype: FP16
- Double quantization: Enabled
- Adaptation method: LoRA
- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.05
- Target modules: all-linear
- Bias: none
- Task type: CAUSAL_LM

## Results

- Base model loading: Successful
- K-bit training preparation: Successful
- Adapter attachment: Successful
- Adapted linear modules: 196
- Trainable parameters: 8,716,288
- Total logical parameters: 1,729,291,264
- Frozen parameters: 1,720,574,976
- Trainable percentage: 0.5040%

## GPU Memory

- Model memory footprint: 1.848 GiB
- GPU memory allocated: 1.872 GiB
- GPU memory reserved: 3.061 GiB

## Verification

- Original base-model parameters remain frozen.
- LoRA adapter parameters are trainable.
- No unexpected trainable parameters detected.
- All 196 target modules received adapters.

## Conclusion

LoRA adapters were successfully attached to all eligible linear layers of the quantized Qwen3-1.7B model.

The experiment introduced approximately 8.72 million trainable parameters, representing approximately 0.504% of the combined logical parameter count.

## Limitations

- No forward/backward training step was performed.
- No optimizer update was performed.
- Actual QLoRA training feasibility remains to be established.
