"""Smoke test + correctness check for AirLLMLlamaCuda (manual CUDA Llama decoder).

Runs the hand-written streaming decoder on a Llama-layout checkpoint and compares its
generated tokens against plain transformers on the same prompt.
"""
import os
import resource
import time

import psutil
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "0")

from transformers import AutoModelForCausalLM, AutoTokenizer
from airllm import AirLLMLlamaCuda

MODEL = os.path.expanduser(os.environ.get("TEST_MODEL", "Qwen/Qwen3.5-0.8B"))
MAX_NEW = int(os.environ.get("TEST_MAX_NEW", "32"))

tokenizer = AutoTokenizer.from_pretrained(MODEL)
prompt = "The capital of France is"
input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]

proc = psutil.Process()

def mem(tag):
    vram_alloc = torch.cuda.memory_allocated() / 1024 ** 3
    vram_resv = torch.cuda.memory_reserved() / 1024 ** 3
    print(f"[{tag}] RSS={proc.memory_info().rss/1024**3:.2f} GB | "
          f"VRAM alloc={vram_alloc:.2f} reserved={vram_resv:.2f} peak={torch.cuda.max_memory_allocated()/1024**3:.2f} GB")

mem("before init (split may take a while)")
t0 = time.time()

# --- manual streaming decoder ---
model = AirLLMLlamaCuda(MODEL)
mem("after init")
out_air = model.generate(input_ids, max_new_tokens=MAX_NEW)
mem("after generate")
print(f"[airllm-mlx-style] {out_air!r}  ({time.time()-t0:.1f}s end-to-end)")

# --- ground truth: plain transformers (whole model resident) ---
mem("before ref load")
torch.cuda.empty_cache()
ref = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
mem("after ref load")
with torch.no_grad():
    ref_ids = ref.generate(input_ids.cuda(), max_new_tokens=MAX_NEW, do_sample=False)
out_ref = tokenizer.decode(ref_ids[0][input_ids.shape[-1]:], skip_special_tokens=True)
print(f"[transformers ref ] {out_ref!r}")

gen_air = tokenizer(prompt + out_air, return_tensors="pt")["input_ids"][0]
gen_ref = ref_ids[0]
n = min(len(gen_air), len(gen_ref))
mismatch = next((i for i in range(n) if gen_air[i].item() != gen_ref[i].item()), None)
print(f"token match: {'OK, all %d tokens identical' % n if mismatch is None else f'FIRST MISMATCH at position {mismatch}'}")
print(f"process peak RSS (maxrss): {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2:.2f} GB")
mem("final")
