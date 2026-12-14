"""Validate AirLLMQwen35Cuda (manual CUDA port of the Qwen3.5 layout) against transformers.

1. text generation: greedy tokens vs Qwen3_5ForCausalLM/ForConditionalGeneration;
2. vision tower: manual VisionTower vs Qwen3_5VisionModel on random pixels;
3. MTP head: manual MTPHead chain vs a reference built from the checkpoint's mtp.* weights.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "air_llm"))
import torch

MODEL = os.path.expanduser(os.environ.get("TEST_MODEL", "~/Qwen3.5-0.8B"))
PROMPT = "You are a helpful assistant. Please write a haiku about streams of weights."
N_TOKENS = int(os.environ.get("N_TOKENS", "32"))


def cos(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return float((a @ b).item() / (a.norm() * b.norm()).item())


def main():
    from airllm.utils import clean_memory
    from airllm.airllm_qwen35_cuda import AirLLMQwen35Cuda

    print(f"model: {MODEL}")
    manual = AirLLMQwen35Cuda(MODEL)
    args = manual.args
    print(f"layers={args.n_layers} linear={args.layer_types.count('linear_attention')} "
          f"full={args.layer_types.count('full_attention')} tied={manual.tie_word_embeddings}")

    messages = [{"role": "user", "content": PROMPT}]
    enc = manual.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    ids = torch.tensor(enc["input_ids"]).unsqueeze(0)
    print(f"prompt tokens: {ids.shape[1]}")

    # ---- 1. text generation ----------------------------------------------------------------
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
    cfg = AutoConfig.from_pretrained(MODEL)
    ref_model = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
    ref_model.to("cuda", torch.bfloat16).eval()

    with torch.inference_mode():
        ref_out = ref_model.generate(ids, max_new_tokens=N_TOKENS, do_sample=False,
                                     pad_token_id=manual.tokenizer.eos_token_id)
        ref_tokens = ref_out[0, ids.shape[1]:].tolist()

    print(f"ref tokens ({len(ref_tokens)}): {ref_tokens}")
    got = []
    for tok in manual.model_generate(ids, temperature=0):
        got.append(int(tok) if not isinstance(tok, (list, tuple)) else int(tok[0]))
        if len(got) >= N_TOKENS:
            break
    print(f"manual tokens ({len(got)}): {got}")
    n_match = sum(a == b for a, b in zip(ref_tokens, got))
    print(f"token match: {n_match}/{len(ref_tokens)}")
    print("ref    :", manual.tokenizer.decode(ref_tokens))
    print("manual :", manual.tokenizer.decode(got))

    # ---- 2. vision tower -------------------------------------------------------------------
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    vcfg = cfg.vision_config
    ref_vis = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16).to("cuda").eval().model.visual

    t, h, w = 1, 10, 10
    n_patches = t * h * w
    pixel = (torch.randn(n_patches, vcfg.in_channels * vcfg.temporal_patch_size *
                         vcfg.patch_size * vcfg.patch_size) * 0.1).to("cuda", torch.bfloat16)
    grid = torch.tensor([[t, h, w]])
    with torch.inference_mode():
        ref_merged = ref_vis(pixel, grid.cuda()).pooler_output
        man_merged = manual.encode_images(pixel, grid)
    print(f"vision merged: ref {tuple(ref_merged.shape)} manual {tuple(man_merged.shape)} "
          f"cos={cos(ref_merged, man_merged):.6f} maxabs={(ref_merged - man_merged).abs().max().item():.4f}")
    del ref_vis
    clean_memory()

    # ---- 3. MTP head -----------------------------------------------------------------------
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer, Qwen3_5TextRotaryEmbedding, Qwen3_5RMSNorm)
    from transformers.cache_utils import DynamicCache

    tcfg = cfg.text_config
    ref_fc = torch.nn.Linear(args.dim * 2, args.dim, bias=False).to("cuda", torch.bfloat16)
    ref_layer = Qwen3_5DecoderLayer(tcfg, layer_idx=3).to("cuda", torch.bfloat16).eval()
    ref_norm = Qwen3_5RMSNorm(args.dim).to("cuda", torch.bfloat16)
    ref_nh = Qwen3_5RMSNorm(args.dim).to("cuda", torch.bfloat16)
    ref_ne = Qwen3_5RMSNorm(args.dim).to("cuda", torch.bfloat16)
    ref_rope = Qwen3_5TextRotaryEmbedding(tcfg).to("cuda")
    ref_layer.self_attn.config._attn_implementation = "eager"
    with torch.inference_mode():
        from safetensors import safe_open
        import json
        mtp_sd = {}
        idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))["weight_map"]
        for key, fname in idx.items():
            if key.startswith("mtp."):
                f = safe_open(os.path.join(MODEL, fname), framework="pt")
                mtp_sd[key] = f.get_tensor(key).to("cuda", torch.bfloat16)
        ref_fc.weight.copy_(mtp_sd["mtp.fc.weight"])
        ref_norm.weight.copy_(mtp_sd["mtp.norm.weight"])
        ref_nh.weight.copy_(mtp_sd["mtp.pre_fc_norm_hidden.weight"])
        ref_ne.weight.copy_(mtp_sd["mtp.pre_fc_norm_embedding.weight"])
        ref_layer.load_state_dict({k[len("mtp.layers.0."):]: v for k, v in mtp_sd.items()
                                   if k.startswith("mtp.layers.0.")})

        g = torch.Generator().manual_seed(0)
        d = args.dim
        h_t = torch.randn(1, 1, d, generator=g).to("cuda", torch.bfloat16)
        e_seq = [torch.randn(1, 1, d, generator=g).to("cuda", torch.bfloat16) for _ in range(4)]
        dummy = torch.zeros(1, 1, d, device="cuda", dtype=torch.bfloat16)
        ref_cache = DynamicCache()
        ref_outs = []
        with torch.inference_mode():
            for s, e in enumerate(e_seq):
                x = ref_fc(torch.cat([ref_nh(h_t), ref_ne(e)], dim=-1))
                pe = ref_rope(dummy, torch.tensor([[s]], device="cuda"))
                out = ref_layer(x, position_embeddings=pe, attention_mask=None,
                                cache=ref_cache, position_ids=torch.tensor([[s]], device="cuda"))
                ref_outs.append(ref_norm(out))
        man_cache = None
        man_outs = []
        with torch.inference_mode():
            for e in e_seq:
                hh, man_cache = manual.mtp(h_t, e, man_cache)
                man_outs.append(hh)
        for s, (r, m) in enumerate(zip(ref_outs, man_outs)):
            print(f"MTP step {s}: cos={cos(r, m):.6f} "
                  f"maxabs={(r - m).abs().max().item():.4f}")
        # logits through the shared (tied) embed table
        ref_logits = torch.matmul(ref_outs[-1], manual._embed_w.T)
        man_logits = torch.matmul(man_outs[-1], manual._embed_w.T)
        print(f"MTP logits: cos={cos(ref_logits, man_logits):.6f} "
              f"argmax ref={ref_logits.argmax(-1).item()} man={man_logits.argmax(-1).item()}")

    print("DONE")


if __name__ == "__main__":
    main()
