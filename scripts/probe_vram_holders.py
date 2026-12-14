"""Locate VRAM holders: record CUDA alloc/free history over a few decode steps,
replay it, and rank live bytes by the Python frame that allocated them."""
import os

import torch

from transformers import AutoTokenizer
from airllm import AirLLMLlamaCuda

MODEL = os.path.expanduser(os.environ.get("TEST_MODEL", "Qwen/Qwen3.5-0.8B"))
N_STEPS = int(os.environ.get("N_STEPS", "3"))

tokenizer = AutoTokenizer.from_pretrained(MODEL)
ids = tokenizer("The capital of France is", return_tensors="pt")["input_ids"]

torch.cuda.memory._record_memory_history(max_entries=1_000_000)
model = AirLLMLlamaCuda(MODEL)
gen = model.model_generate(ids)
next(gen)  # prefill
for _ in range(N_STEPS):
    next(gen)
snap = torch.cuda.memory._snapshot()  # must snapshot BEFORE disabling (disable clears history)
torch.cuda.memory._record_memory_history(enabled=None)
torch.cuda.synchronize()

live = {}  # addr -> (size, frames)
from collections import Counter
count = Counter()
for trace in snap["device_traces"]:
    for rec in trace:
        action = rec["action"]
        count[action] += 1
        if action == "alloc":
            live[rec["addr"]] = (rec["size"], rec["frames"])
        elif action == "free_completed":
            live.pop(rec["addr"], None)
print("action counts:", dict(count), flush=True)


def py_frame(frames):
    for f in frames:
        fn = f.get("filename", "")
        if fn.endswith(".py") and ("airllm" in fn or "transformers" in fn or "safetensors" in fn):
            return f"{os.path.basename(fn)}:{f.get('line')} {f.get('name','')}"
    return "?unknown?"


groups = {}
for size, frames in live.values():
    key = py_frame(frames)
    if key in groups:
        groups[key][0] += size
        groups[key][1] += 1
    else:
        groups[key] = [size, 1]

total = sum(v[0] for v in groups.values())
print(f"total live: {total/1024**3:.3f} GB across {sum(v[1] for v in groups.values())} blocks\n")
for key, (size, n) in sorted(groups.items(), key=lambda kv: -kv[1][0])[:15]:
    print(f"{size/1024**3:8.4f} GB  x{n:<4d} {key}")
