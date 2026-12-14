"""Step-by-step verification of AirLLMLlamaCuda against plain transformers.

  step 1: prefill logits   (manual vs ref, same input)
  step 2: decode-step-1 logits (manual vs ref, input + tok1)
  step 3: 32-token greedy sequence (manual vs ref.generate)
with CPU RSS / GPU alloc / reserved snapshots at every step; the manual phase's
VRAM peak is read before the reference model is loaded.
"""
import os

import psutil
import torch

import airllm.airllm_llama_cuda as mc
from transformers import AutoModelForCausalLM, AutoTokenizer
from airllm import AirLLMLlamaCuda

MODEL = os.path.expanduser(os.environ.get("TEST_MODEL", "Qwen/Qwen3-0.6B"))
N_TOK = int(os.environ.get("N_TOKENS", "32"))

proc = psutil.Process()


def snap(tag):
    print(f"[{tag:>16}] RSS={proc.memory_info().rss/1024**3:7.3f} GB | "
          f"VRAM alloc={torch.cuda.memory_allocated()/1024**3:6.3f} "
          f"reserved={torch.cuda.memory_reserved()/1024**3:6.3f} "
          f"peak={torch.cuda.max_memory_allocated()/1024**3:6.3f} GB", flush=True)


def logits_diff(a, b):
    a, b = a.float(), b.float()
    cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    return f"maxabs={(a - b).abs().max().item():.2e} cos={cos:.6f}"


tokenizer = AutoTokenizer.from_pretrained(MODEL)
ids = tokenizer("The capital of France is", return_tensors="pt")["input_ids"]

# capture every logits tensor the manual decoder samples from
captured = []
orig_sample = mc.sample
mc.sample = lambda logits, temperature=0: (captured.append(logits.detach().cpu()),
                                           orig_sample(logits, temperature))[1]

torch.cuda.reset_peak_memory_stats()
model = AirLLMLlamaCuda(MODEL)
snap("manual init     ")

gen = model.model_generate(ids)
tok1 = next(gen)  # step 1: prefill
snap("prefill         ")
assert len(captured) == 1
tok2 = next(gen)  # step 2: first decode
snap("decode step 1   ")
assert len(captured) == 2
manual_peak = torch.cuda.max_memory_allocated() / 1024 ** 3
print(f"manual-phase VRAM peak: {manual_peak:.3f} GB")

# ---- reference (loaded AFTER the manual phase)
ref = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
snap("ref loaded      ")

with torch.no_grad():
    ref_l0 = ref(ids.cuda()).logits[0, -1].cpu()
    ref_l1 = ref(torch.cat([ids, tok1.cpu()[None]], dim=1).cuda()).logits[0, -1].cpu()

print(f"step1 prefill logits  : {logits_diff(captured[0], ref_l0)}")
print(f"step2 decode-1 logits : {logits_diff(captured[1], ref_l1)}")
print(f"tok1 manual={tok1.item()} ref-argmax={ref_l0.argmax().item()} | "
      f"tok2 manual={tok2.item()} ref-argmax={ref_l1.argmax().item()}")

# ---- step 3: full N_TOK-token greedy comparison
with torch.no_grad():
    ref_ids = ref.generate(ids.cuda(), max_new_tokens=N_TOK, do_sample=False)[0]
    ref_text = tokenizer.decode(ref_ids[ids.shape[-1]:])
manual_out = model.generate(ids, max_new_tokens=N_TOK)
# compare generated text (re-encoding prompt+text would re-tokenize the boundary)
mm = next((i for i in range(min(len(ref_text), len(manual_out))) if ref_text[i] != manual_out[i]),
          None if len(ref_text) == len(manual_out) else min(len(ref_text), len(manual_out)))
print(f"step3 {N_TOK}-token sequence: "
      f"{'OK, all identical' if mm is None else f'FIRST MISMATCH at char {mm}'}")
print(f"ref   : {ref_text!r}")
print(f"manual: {manual_out!r}")
snap("final           ")
