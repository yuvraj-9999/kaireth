
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

MODEL_ID = "Qwen/Qwen3-1.7B"

print("========== KAIRETH MODEL TEST ==========")
print("Model:", MODEL_ID)
print("GPU:", torch.cuda.get_device_name(0))

# 1. Configure 4-bit NF4 quantization
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# 2. Load tokenizer from the existing local cache
print("\n========== LOADING TOKENIZER ==========")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    local_files_only=True,
)

print("Tokenizer loaded!")

# 3. Load the quantized model
print("\n========== LOADING MODEL ==========")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config,
    dtype=torch.float16,
    device_map="auto",
    local_files_only=True,
)

print("Model loaded successfully!")

torch.cuda.synchronize()

# 4. Inspect model placement and memory
print("\n========== MODEL DETAILS ==========")

print("Model device:", model.device)
print("Quantized:", model.is_quantized)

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

# 5. Prepare a philosophical question
print("\n========== PHILOSOPHICAL RESPONSE TEST ==========")

messages = [
    {
        "role": "user",
        "content": (
            "What is the difference between living a good life "
            "and living a successful life?"
        ),
    }
]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=False,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

# 6. Generate a response
torch.cuda.reset_peak_memory_stats()

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=False,
    )

# 7. Extract and decode the generated response
response_tokens = outputs[0][inputs["input_ids"].shape[-1]:]

response = tokenizer.decode(
    response_tokens,
    skip_special_tokens=True,
)

torch.cuda.synchronize()

print("\n========== QWEN3 RESPONSE ==========")
print(response)

print("\n========== GENERATION MEMORY ==========")

print(
    "Peak GPU memory allocated:",
    round(torch.cuda.max_memory_allocated() / 1024**3, 3),
    "GiB",
)

print(
    "GPU memory reserved:",
    round(torch.cuda.memory_reserved() / 1024**3, 3),
    "GiB",
)

print("\nKAIRETH MODEL SMOKE TEST PASSED!")
