from torch.version import cuda
import torch

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

MODEL_ID = "Qwen/Qwen3-1.7B"

TRAINING_TEXT = (
    "Philosophy encourages people to question their beliefs "
    "and examine the reasons behind them."
)

def main():
    print("========== KAIRETH TRAINING SMOKE TEST ==========")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable.")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    print("GPU:", torch.cuda.get_device_name(0))

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    print("\n========== LOADING MODEL ==========")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        local_files_only=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quantization_config,
        dtype=torch.float16,
        device_map={"": torch.cuda.current_device()},
        local_files_only=True,
    )

    print("Model Loaded !")

    model.config.use_cache = False

    print("\n========== PREPARING MODEL ==========")

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },
    )

    print("\n========== ATTACHING LORA ==========")

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
        inference_mode=False,
    )

    model = get_peft_model(model, lora_config)
    model.train()

    print("LoRA Adapters attached !")

    base_model = model.get_base_model()

    named_parameters = list(base_model.named_parameters())

    trainable_named = [
        (name, parameter)
        for name, parameter in named_parameters
        if parameter.requires_grad
    ]

    trainable_parameters = [
        parameter for _, parameter in trainable_named
    ]

    unexpected_trainable = [
        name
        for name, parameter in named_parameters
        if parameter.requires_grad and "lora_" not in name
    ]

    if unexpected_trainable:
        raise RuntimeError(
            f"Unexpected trainable parameters found: {unexpected_trainable[:5]}"
        )

    if not trainable_parameters:
        raise RuntimeError("No trainable LoRA parameters found.")

    trainable_tensor_count = len(trainable_parameters)

    trainable_parameter_count = sum(
        parameter.numel()
        for parameter in trainable_parameters
    )

    print("Trainable adapter tensors:", trainable_tensor_count)
    print(
        "Trainable adapter parameters:",
        f"{trainable_parameter_count:,}",
    )

    first_lora_b = None
    selected_module_name = None

    for module_name, module in model.named_modules():

        lora_b = getattr(module, "lora_B", None)

        if lora_b is None:
            continue

        adapter_names = list(lora_b.keys())

        if not adapter_names:
            continue

        adapter_layer = lora_b[adapter_names[0]]
        candidate= getattr(adapter_layer, "weight", None)

        if isinstance(candidate, torch.nn.Parameter):
            first_lora_b = candidate
            selected_module_name = module_name
            break

    if first_lora_b is None:
        raise RuntimeError(
            "Could not locate a LoRA B weight through module inspection."
        )

    print("Selected LoRA B module: ", selected_module_name)

    adapter_before= first_lora_b.detach().clone()

    print("\n========== PREPARING TRAINING DATA ==========")

    encoded = tokenizer(
        TRAINING_TEXT,
        return_tensors="pt",
    ).to("cuda")

    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    labels = input_ids.clone()

    print("Input token shape:", tuple(input_ids.shape))
    print("Number of tokens:", input_ids.shape[1])

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=1e-4,
        weight_decay=0.0,
    )

    optimizer.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_host_memory_stats()

    print("\n========== FORWARD PASS ==========")

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        use_cache=False,
    )

    loss = outputs.loss

    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite training loss: {loss.item()}")

    print("Training Loss: ", loss.item())

    print("\n========== BACKWARD PASS ==========")

    loss.backward()

    gradients = [
        parameter.grad
        for parameter in trainable_parameters
    ]

    missing_gradients = sum(
        gradient is None for gradient in gradients
    )

    non_finite_gradients = sum(
        not torch.isfinite(gradient).all().item()
        for gradient in gradients
        if gradient is not None
    )

    nonzero_gradient_tensors = sum(
        torch.count_nonzero(gradient).item() > 0
        for gradient in gradients
        if gradient is not None
    )

    base_gradients = [
        name
        for name, parameter in named_parameters
        if "lora_" not in name and parameter.grad is not None
    ]

    print("Trainable tensors:", len(trainable_parameters))
    print("Missing gradients:", missing_gradients)
    print("Non-finite gradients:", non_finite_gradients)
    print("Tensors with non-zero gradients:", nonzero_gradient_tensors)
    print("Frozen base parameters with gradients:", len(base_gradients))

    if missing_gradients > 0 or non_finite_gradients > 0:
        raise RuntimeError("Adapter gradient validation failed.")

    if nonzero_gradient_tensors == 0:
        raise RuntimeError("No non-zero adapter gradients were produced.")

    if base_gradients:
        raise RuntimeError("Frozen base model received gradients.")

    print("\n========== OPTIMIZER UPDATE ==========")

    optimizer.step()
    torch.cuda.synchronize()

    adapter_changed = not torch.equal(
        adapter_before,
        first_lora_b.detach(),
    )

    print("LoRA B matrix changed:", adapter_changed)

    if not adapter_changed:
        raise RuntimeError("LoRA adapter was not updated.")


    print("\n========== GPU MEMORY ==========")

    print(
        "Peak allocated:",
        round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "GiB",
    )

    print(
        "Peak reserved:",
        round(torch.cuda.max_memory_reserved() / 1024**3, 3),
        "GiB",
    )

    print("\nKAIRETH TRAINING SMOKE TEST PASSED!")


if __name__ == "__main__":
    main()


