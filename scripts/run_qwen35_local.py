"""Run ~/Qwen3.5-0.8B (Qwen3_5ForConditionalGeneration) through AirLLM streaming."""
import os

import torch
from transformers import AutoTokenizer
from airllm.auto_model import AutoModel

MODEL_PATH = os.path.expanduser("~/Qwen3.5-0.8B")

model = AutoModel.from_pretrained(MODEL_PATH)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
prompt = "Qwen, what is the capital of the United States? Answer in one short sentence."
input_ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}], return_tensors="pt", add_generation_prompt=True)["input_ids"]

out = model.generate(input_ids.to(model.device), max_new_tokens=64, do_sample=False)
print("=== prompt ===")
print(prompt)
print("=== generation ===")
print(tokenizer.decode(out[0][input_ids.shape[-1]:], skip_special_tokens=True))
print(f"\ndevice={model.device}, VRAM peak={torch.cuda.max_memory_allocated()/1024**3:.2f} GB")
