import torch

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

MODEL_ID = "Qwen/Qwen3-1.7B"

def main():
    print("========== KAIRETH LORA ATTACHMENT TEST ==========")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable.")

    print("GPU: ", torch.cuda.get_device_name(0))

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    print("\n========== LOADING BASE MODEL ==========")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quantization_config,
        dtype=torch.float16,
        device_map={"": torch.cuda.current_device()},
        local_files_only=True,
    )

    print("Base model loaded!")
    print("Quantized:", model.is_quantized)

    print("\n========== PREPARING BASE MODEL ==========")

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=False,
    )

    print("Base model prepared!")

    print("\n========== CONFIGURING LORA ==========")

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
        inference_mode=False,
    )

    print("LoRA configuration created!")

    print("\n========== ATTACHING ADAPTERS ==========")

    model = get_peft_model(model, lora_config)

    print("Adapters attached successfully!")

    base_model = model.get_base_model()

    total_params = 0
    trainable_params = 0

    for name, parameter in base_model.named_parameters():
        parameter_count = parameter.numel()

        if parameter.__class__.__name__ == "Params4bit":
            parameter_count *= 2 * parameter.element_size()

        total_params += parameter_count

        if parameter.requires_grad:
            trainable_params += parameter_count

    frozen_params = total_params - trainable_params

    trainable_percentage = (
        100 * trainable_params / total_params
    )

    print("\n========== PARAMETER ANALYSIS ==========")

    print("Total parameters:", f"{total_params:,}")
    print("Trainable parameters:", f"{trainable_params:,}")
    print("Frozen parameters:", f"{frozen_params:,}")
    print("Trainable percentage:", f"{trainable_percentage:.4f}%")

    adapter_modules = [
        name
        for name, module in model.named_modules()
        if hasattr(module, "lora_A")
        and hasattr(module, "lora_B")
    ]

    print("\n========== ADAPTER MODULES ==========")

    print("Total adapted modules:", len(adapter_modules))

    for name in adapter_modules[:15]:
        print(name)

    unexpected_trainable = [
        name
        for name, parameter in base_model.named_parameters()
        if parameter.requires_grad and "lora_" not in name
    ]

    if unexpected_trainable:
        raise RuntimeError(
            "Unexpected trainable base-model parameters detected: "
            + ", ".join(unexpected_trainable[:10])
        )

    if not adapter_modules or trainable_params == 0:
        raise RuntimeError("LoRA adapters were not attached correctly.")


    print("\nBase model remains frozen: VERIFIED")
    print("LoRA parameters are trainable: VERIFIED")

    torch.cuda.synchronize()

    print("\n========== GPU MEMORY ==========")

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

    print(
        "GPU memory reserved:",
        round(torch.cuda.memory_reserved() / 1024**3, 3),
        "GiB",
    )

    print("\nKAIRETH LORA ATTACHMENT TEST PASSED!")


if __name__ == "__main__":
    main()

    





