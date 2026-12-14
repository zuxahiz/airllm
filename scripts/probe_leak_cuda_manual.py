"""Leak probe for AirLLMLlamaCuda: sample CPU RSS + GPU allocated/reserved per decode step.

A leak shows up as monotonic growth of RSS or VRAM-allocated across identical
decode steps; a flat line (with small allocator jitter) means correct release.
"""
import gc
import os

import psutil
import torch

from transformers import AutoTokenizer
from airllm import AirLLMLlamaCuda

MODEL = os.path.expanduser(os.environ.get("TEST_MODEL", "Qwen/Qwen3.5-0.8B"))
N_TOK = int(os.environ.get("PROBE_TOKENS", "100"))

proc = psutil.Process()
vram_peak = lambda: torch.cuda.max_memory_allocated() / 1024 ** 3


def snap(tag):
    a = torch.cuda.memory_allocated() / 1024 ** 3
    r = torch.cuda.memory_reserved() / 1024 ** 3
    print(f"[{tag:>14}] RSS={proc.memory_info().rss/1024**3:7.3f} GB | "
          f"VRAM alloc={a:6.3f} reserved={r:6.3f} peak={vram_peak():6.3f} GB", flush=True)


tokenizer = AutoTokenizer.from_pretrained(MODEL)
input_ids = tokenizer("The capital of France is", return_tensors="pt")["input_ids"]

model = AirLLMLlamaCuda(MODEL)
gc.collect()
snap("after init   ")

gen = model.model_generate(input_ids)
tok1 = next(gen)
snap("prefill done ")

for i in range(N_TOK):
    tok = next(gen)
    if i % 10 == 9 or i == 0:
        snap(f"decode step {i+1:>3}")

snap(f"total {N_TOK} steps")
print("generated head:", tokenizer.decode([tok1.item()] + [], skip_special_tokens=True),
      "...", tokenizer.decode([tok.item()], skip_special_tokens=True))
