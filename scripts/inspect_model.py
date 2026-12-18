import torch
import bitsandbytes as bnb

from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

MODEL_ID = "Qwen/Qwen3-1.7B"

def main():
    print("========== KAIRETH ARCHITECTURE INSPECTION ==========")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    print("\nLoading Qwen3-1.7B...")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quantization_config,
        dtype=torch.float16,
        device_map="auto",
        local_files_only=True,
    )

    torch.cuda.synchronize()

    print("Model loaded successfully!")
    print("Quantized:", model.is_quantized)
    print("Primary device:", model.device)

    print("\n========== LINEAR LAYER INSPECTION ==========")

    linear_layers = []

    for name, module in model.named_modules():
        if isinstance(module, bnb.nn.Linear4bit):
            linear_layers.append(
                {
                    "name": name,
                    "input_features": module.in_features,
                    "output_features": module.out_features,
                }
            )

    print("Total 4-bit linear layers:", len(linear_layers))

    for layer in linear_layers[:30]:
        print(
            f"{layer['name']}: "
            f"{layer['input_features']} -> "
            f"{layer['output_features']}"
        )

    if not linear_layers:
        raise RuntimeError("No quantized linear layers were found.")

    print("\n========== MEMORY ==========")

    print(
        "Model memory footprint:",
        round(model.get_memory_footprint() / 1024**3, 3),
        "GiB",
    )

    print(
        "GPU memory allocated:",
        round(torch.cuda.memory_allocated() / 1024**3, 3),
        "GiB",
    )

    print("\nKAIRETH ARCHITECTURE INSPECTION PASSED!")


if __name__ == "__main__":
    main()
