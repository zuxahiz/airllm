"""Manual (hand-written) CUDA implementation of the Qwen3.5 decoder, mirroring the
streaming design of ``airllm_llama_cuda.py``: per layer build -> load that layer's
shard -> run -> evict, so only one decoder layer is resident on the GPU at a time.

Qwen3.5 (`Qwen3_5ForConditionalGeneration`) differs from the Llama layout in ways the
plain port cannot express, so this module carries its own blocks:

* text layers are a mix of **Gated DeltaNet** linear attention (``linear_attn.*``) and
  full attention every 4th layer (``self_attn.*``); the recurrent/conv states of the
  linear layers are small (16 heads x 128 x 128 per layer) and stay resident, which is
  what replaces the KV cache on those layers;
* norms are **zero-centered** RMSNorm (scale ``1 + w``), q/k norms are per-head, and
  full attention has an output **sigmoid gate** (the q_proj output is [q | gate]) plus
  **partial rotary** (only the first ``int(0.25 * head_dim)`` dims rotate);
* text weights live under ``model.language_model.*``; the **vision tower**
  (``model.visual.*``) and the **MTP head** (``mtp.*``) stream in once and stay
  resident (they are not part of the per-layer loop);
* embeddings are tied, so lm_head reuses the embed table.

The gated-delta-rule and conv math follow ``transformers/models/qwen3_5/
modeling_qwen3_5.py`` (torch fallback path, no ``fla``/``causal-conv1d`` kernels):
the prefill runs the same per-token recurrence as decode, which is mathematically
identical to the reference chunked kernel (small bf16 differences only).

Usage::

    from airllm.airllm_qwen35_cuda import AirLLMQwen35Cuda
    model = AirLLMQwen35Cuda("~/Qwen3.5-0.8B")
    ids = model.tokenizer(model.tokenizer.apply_chat_template(
        [{"role": "user", "content": "Hi"}], add_generation_prompt=True),
        return_tensors="pt")["input_ids"]
    print(model.generate(ids, max_new_tokens=32))
"""
import gc

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
from transformers.vision_utils import (
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)
from tqdm import tqdm

from .utils import clean_memory, load_layer, find_or_create_local_splitted_path, default_device
from .airllm_llama_cuda import (
    _zero_bias_linear,
    _set_weight,
    sample,
    RMSNorm,
    RotaryEmbedding,
)

# HF shard key -> module attribute path for the full-attention text layers
_ATTN_WEIGHT_MAP = {
    "self_attn.q_proj.weight": "attention.q_proj.weight",
    "self_attn.k_proj.weight": "attention.k_proj.weight",
    "self_attn.v_proj.weight": "attention.v_proj.weight",
    "self_attn.o_proj.weight": "attention.o_proj.weight",
    "self_attn.q_norm.weight": "attention.q_norm",
    "self_attn.k_norm.weight": "attention.k_norm",
}

# HF shard key -> module attribute path for the Gated DeltaNet layers
_DELTA_WEIGHT_MAP = {
    "linear_attn.in_proj_qkv.weight": "linear_attn.in_proj_qkv.weight",
    "linear_attn.in_proj_z.weight": "linear_attn.in_proj_z.weight",
    "linear_attn.in_proj_b.weight": "linear_attn.in_proj_b.weight",
    "linear_attn.in_proj_a.weight": "linear_attn.in_proj_a.weight",
    "linear_attn.conv1d.weight": "linear_attn.conv1d.weight",
    "linear_attn.dt_bias": "linear_attn.dt_bias",
    "linear_attn.A_log": "linear_attn.A_log",
    "linear_attn.norm.weight": "linear_attn.norm.weight",
    "linear_attn.out_proj.weight": "linear_attn.out_proj.weight",
}

_MLP_WEIGHT_MAP = {
    "mlp.gate_proj.weight": "mlp.gate.weight",
    "mlp.up_proj.weight": "mlp.up.weight",
    "mlp.down_proj.weight": "mlp.down.weight",
    "input_layernorm.weight": "input_layernorm.weight",
    "post_attention_layernorm.weight": "post_attention_layernorm.weight",
}

# mtp.layers.0 uses the full-attention block naming
_MTP_LAYER_WEIGHT_MAP = {**_ATTN_WEIGHT_MAP, **_MLP_WEIGHT_MAP}

_VISION_MLP_WEIGHT_MAP = {
    "mlp.linear_fc1.weight": "mlp.linear_fc1.weight",
    "mlp.linear_fc1.bias": "mlp.linear_fc1.bias",
    "mlp.linear_fc2.weight": "mlp.linear_fc2.weight",
    "mlp.linear_fc2.bias": "mlp.linear_fc2.bias",
}

_VISION_BLOCK_WEIGHT_MAP = {
    "norm1.weight": "norm1.weight",
    "norm1.bias": "norm1.bias",
    "norm2.weight": "norm2.weight",
    "norm2.bias": "norm2.bias",
    "attn.qkv.weight": "attn.qkv.weight",
    "attn.qkv.bias": "attn.qkv.bias",
    "attn.proj.weight": "attn.proj.weight",
    "attn.proj.bias": "attn.proj.bias",
    **_VISION_MLP_WEIGHT_MAP,
}

_MERGER_WEIGHT_MAP = {
    "norm.weight": "norm.weight",
    "norm.bias": "norm.bias",
    "linear_fc1.weight": "linear_fc1.weight",
    "linear_fc1.bias": "linear_fc1.bias",
    "linear_fc2.weight": "linear_fc2.weight",
    "linear_fc2.bias": "linear_fc2.bias",
}


class GatedDeltaNet(nn.Module):
    """Qwen3.5 Gated DeltaNet (linear attention). ``conv_state`` (C, K-1) and
    ``rec_state`` (V heads, K dim, V dim, fp32) are the layer's persistent caches;
    they are updated in place on every call."""

    def __init__(self, dim, num_k_heads, num_v_heads, head_k_dim, head_v_dim,
                 conv_kernel, norm_eps):
        super().__init__()
        self.num_k_heads, self.num_v_heads = num_k_heads, num_v_heads
        self.head_k_dim, self.head_v_dim = head_k_dim, head_v_dim
        self.key_dim = num_k_heads * head_k_dim
        self.value_dim = num_v_heads * head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel = conv_kernel

        self.in_proj_qkv = _zero_bias_linear(dim, self.conv_dim)
        self.in_proj_z = _zero_bias_linear(dim, self.value_dim)
        self.in_proj_b = _zero_bias_linear(dim, num_v_heads)
        self.in_proj_a = _zero_bias_linear(dim, num_v_heads)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, kernel_size=conv_kernel,
                                bias=False, groups=self.conv_dim,
                                padding=conv_kernel - 1)
        self.dt_bias = nn.Parameter(torch.ones(num_v_heads), requires_grad=False)
        self.A_log = nn.Parameter(torch.zeros(num_v_heads), requires_grad=False)
        self.norm = RMSNorm(head_v_dim, eps=norm_eps)
        self.out_proj = _zero_bias_linear(self.value_dim, dim)

    def forward(self, x, conv_state, rec_state):
        B, S, _ = x.shape
        mixed = self.in_proj_qkv(x).transpose(1, 2)
        z = self.in_proj_z(x).view(B, S, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(x)
        a = self.in_proj_a(x)

        # Causal depthwise conv1d: prepend the last K-1 inputs, conv, keep the S outputs;
        # the state becomes the last K-1 inputs of the (state + x) sequence.
        y = torch.cat([conv_state, mixed], dim=-1)
        conv_out = F.conv1d(y, self.conv1d.weight, None, groups=self.conv_dim)[:, :, -S:]
        conv_state.copy_(y[:, :, -self.conv_kernel + 1:])
        mixed = F.silu(conv_out).transpose(1, 2)

        query, key, value = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.view(B, S, self.num_k_heads, self.head_k_dim)
        key = key.view(B, S, self.num_k_heads, self.head_k_dim)
        value = value.view(B, S, self.num_v_heads, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

        # Gated delta rule. Prefill (S>1) reuses the reference's chunked implementation
        # (bit-exact path of the transformers model); single-token decode uses the equivalent
        # fp32 recurrence. q/k l2-normalized inside the kernel, S <- S*exp(g) + k(v - S^T k) beta
        beta = b.sigmoid().to(torch.bfloat16).float()
        if S > 1:
            core, last_state = torch_chunk_gated_delta_rule(
                query, key, value, g, beta.to(torch.bfloat16),
                initial_state=rec_state, output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            rec_state.copy_(last_state)
            core = core.float()
        else:
            inv = torch.rsqrt(query.float().pow(2).sum(-1, keepdim=True) + 1e-6)
            q = (query.float() * inv) * self.head_k_dim ** -0.5
            k = key.float() * torch.rsqrt(key.float().pow(2).sum(-1, keepdim=True) + 1e-6)
            core = torch.empty(B, S, self.num_v_heads, self.head_v_dim,
                               device=x.device, dtype=torch.float32)
            for t in range(S):
                state = rec_state * g[:, t].exp()[..., None, None]
                kv_mem = (state * k[:, t].unsqueeze(-1)).sum(dim=-2)
                state = state + k[:, t].unsqueeze(-1) * ((value[:, t].float() - kv_mem) * beta[:, t].unsqueeze(-1)).unsqueeze(-2)
                core[:, t] = (state * q[:, t].unsqueeze(-1)).sum(dim=-2)
            rec_state.copy_(state)

        core = core.view(-1, self.head_v_dim)
        zg = z.reshape(-1, self.head_v_dim)
        core = self.norm(core.to(x.dtype)) * F.silu(zg)
        return self.out_proj(core.view(B, S, -1))


class Qwen35Attention(nn.Module):
    """Full attention: q_proj -> [q | gate], per-head zero-centered q/k RMSNorm,
    partial rotary, GQA, output * sigmoid(gate), o_proj."""

    def __init__(self, dim, n_heads, n_kv_heads, head_dim, rope_theta, partial, norm_eps):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = n_heads, n_kv_heads, head_dim
        self.repeats = n_heads // n_kv_heads
        assert n_heads % n_kv_heads == 0
        self.q_proj = _zero_bias_linear(dim, n_heads * head_dim * 2)
        self.k_proj = _zero_bias_linear(dim, n_kv_heads * head_dim)
        self.v_proj = _zero_bias_linear(dim, n_kv_heads * head_dim)
        self.o_proj = _zero_bias_linear(n_heads * head_dim, dim)
        self.q_norm = nn.Parameter(torch.zeros(head_dim), requires_grad=False)
        self.k_norm = nn.Parameter(torch.zeros(head_dim), requires_grad=False)
        self.eps = norm_eps
        self.rope = RotaryEmbedding(head_dim, rope_theta, int(head_dim * partial))

    def forward(self, x, kv_cache=None):
        B, L, _ = x.shape
        q, gate = self.q_proj(x).view(B, L, self.n_heads, self.head_dim * 2).chunk(2, dim=-1)
        gate = gate.reshape(B, L, -1)

        q = _zcrmsnorm(q.float(), self.q_norm, self.eps).to(q.dtype)
        k = self.k_proj(x).view(B, L, self.n_kv_heads, self.head_dim)
        k = _zcrmsnorm(k.float(), self.k_norm, self.eps).to(x.dtype)
        v = self.v_proj(x)

        offset = kv_cache[0].shape[2] if kv_cache is not None else 0
        qr = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        kr = k.transpose(1, 2)
        vr = v.view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        qr, kr = self.rope(qr, offset), self.rope(kr, offset)
        if kv_cache is not None:
            kr = torch.cat([kv_cache[0], kr], dim=2)
            vr = torch.cat([kv_cache[1], vr], dim=2)
        new_cache = (kr, vr)

        if self.repeats > 1:
            kr = kr.repeat_interleave(self.repeats, dim=1)
            vr = vr.repeat_interleave(self.repeats, dim=1)
        out = F.scaled_dot_product_attention(qr, kr, vr, is_causal=kv_cache is None)
        out = out.transpose(1, 2).reshape(B, L, -1)
        return self.o_proj(out * torch.sigmoid(gate)), new_cache


def _zcrmsnorm(x_float, weight, eps):
    """Zero-centered RMSNorm on an fp32 input: (x / ||x||) * (1 + w)."""
    return x_float * torch.rsqrt(x_float.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight.float())


class Qwen35Block(nn.Module):
    """One text decoder layer: pre-norm -> (linear or full attention) -> residual -> MLP."""

    def __init__(self, args, layer_type):
        super().__init__()
        self.layer_type = layer_type
        if layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(
                args.dim, args.linear_num_k_heads, args.linear_num_v_heads,
                args.linear_head_k_dim, args.linear_head_v_dim,
                args.linear_conv_kernel, args.norm_eps)
        else:
            self.attention = Qwen35Attention(
                args.dim, args.n_heads, args.n_kv_heads, args.head_dim,
                args.rope_theta, args.partial_rotary, args.norm_eps)
        self.mlp = nn.Module()
        self.mlp.gate = _zero_bias_linear(args.dim, args.hidden_dim)
        self.mlp.up = _zero_bias_linear(args.dim, args.hidden_dim)
        self.mlp.down = _zero_bias_linear(args.hidden_dim, args.dim)
        self.input_layernorm = RMSNorm(args.dim, eps=args.norm_eps, zero_centered=True)
        self.post_attention_layernorm = RMSNorm(args.dim, eps=args.norm_eps, zero_centered=True)

    def forward(self, x, layer_cache=None):
        if self.layer_type == "linear_attention":
            r = self.linear_attn(self.input_layernorm(x), layer_cache[0], layer_cache[1])
        else:
            r, layer_cache = self.attention(self.input_layernorm(x), layer_cache)
        h = x + r
        h = h + self.mlp.down(F.silu(self.mlp.gate(self.post_attention_layernorm(h)))
                              * self.mlp.up(self.post_attention_layernorm(h)))
        return h, layer_cache


def _fill_mlp_and_norms(block, rel_key, value, device, dtype):
    path = _MLP_WEIGHT_MAP.get(rel_key)
    if path is not None:
        _set_weight(block, path, value, device, dtype)
        return True
    return False


# ---- vision tower ------------------------------------------------------------------------

class AxialRotary(nn.Module):
    """2D axial rotary for the vision tower: h and w coordinates each rotate half of the
    head dim with the same freqs (head_dim // 4 inverse frequencies)."""

    def __init__(self, head_dim, theta, device="cpu"):
        super().__init__()
        spatial_dim = head_dim // 2
        inv_freq = 1.0 / (theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, pos_hw):
        # pos_hw: (N, 2) h/w coords (get_vision_position_ids layout) -> (cos, sin) (N, head_dim) fp32
        pos_hw = pos_hw.transpose(0, 1).contiguous()  # (2, N)
        freqs = pos_hw.to(torch.float32)[:, :, None] * self.inv_freq
        cos, sin = freqs.cos(), freqs.sin()
        cos = torch.cat([torch.cat([cos[0], cos[1]], -1)] * 2, -1)
        sin = torch.cat([torch.cat([sin[0], sin[1]], -1)] * 2, -1)
        return cos, sin


class VisionBlock(nn.Module):
    def __init__(self, dim, n_heads, intermediate):
        super().__init__()
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn.proj = nn.Linear(dim, dim, bias=True)
        self.mlp = nn.Module()
        self.mlp.linear_fc1 = nn.Linear(dim, intermediate, bias=True)
        self.mlp.linear_fc2 = nn.Linear(intermediate, dim, bias=True)

    def forward(self, x, cos, sin, seqlen, start):
        hs = self.norm1(x)
        q, k, v = self.attn.qkv(hs).reshape(seqlen, 3, -1, self.head_dim).permute(1, 0, 2, 3).unbind(0)
        c, s = cos[start:start + seqlen].float().unsqueeze(1), sin[start:start + seqlen].float().unsqueeze(1)
        q = (q.float() * c + _rotate_half_v(q.float()) * s).to(q.dtype)
        k = (k.float() * c + _rotate_half_v(k.float()) * s).to(k.dtype)
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
        x = x + self.attn.proj(out[0].transpose(0, 1).reshape(seqlen, -1))
        return x + self.mlp.linear_fc2(F.gelu(self.mlp.linear_fc1(self.norm2(x)), approximate="tanh"))


def _rotate_half_v(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class VisionTower(nn.Module):
    def __init__(self, vcfg, out_dim, device="cpu", dtype=torch.bfloat16):
        super().__init__()
        self._vcfg = vcfg
        self.patch_size = vcfg.patch_size
        self.temporal_patch_size = vcfg.temporal_patch_size
        self.spatial_merge_size = vcfg.spatial_merge_size
        self.spatial_merge_unit = self.spatial_merge_size ** 2
        self.num_grid_per_side = int(vcfg.num_position_embeddings ** 0.5)
        theta = vcfg.rope_parameters["rope_theta"] if getattr(vcfg, "rope_parameters", None) else 10000.0
        head_dim = getattr(vcfg, "head_dim", None) or vcfg.hidden_size // vcfg.num_heads

        self.patch_embed = nn.Conv3d(vcfg.in_channels, vcfg.hidden_size,
                                     kernel_size=(self.temporal_patch_size, self.patch_size, self.patch_size),
                                     stride=(self.temporal_patch_size, self.patch_size, self.patch_size), bias=True)
        self.pos_embed = nn.Embedding(vcfg.num_position_embeddings, vcfg.hidden_size)
        self.axial = AxialRotary(head_dim, theta)
        self.blocks = nn.ModuleList([VisionBlock(vcfg.hidden_size, vcfg.num_heads, vcfg.intermediate_size)
                                     for _ in range(vcfg.depth)])

        # merger (use_postshuffle_norm=False): per-patch LayerNorm(hidden), then reshape the
        # spatial_merge_size^2 neighbors into one token, fc1 (merge*hidden -> merge*hidden),
        # gelu, fc2 (merge*hidden -> out)
        merge_hidden = vcfg.hidden_size * self.spatial_merge_unit
        self.merger = nn.Module()
        self.merger.norm = nn.LayerNorm(vcfg.hidden_size, eps=1e-6)
        self.merger.linear_fc1 = nn.Linear(merge_hidden, merge_hidden, bias=True)
        self.merger.linear_fc2 = nn.Linear(merge_hidden, out_dim, bias=True)

    def forward(self, pixel_values, grid_thw):
        """pixel_values: (N, C*tp*ph*pw) flattened patches -> merged embeddings (N/merge, out_dim)."""
        device, dtype = self.patch_embed.weight.device, self.patch_embed.weight.dtype
        pixel_values = pixel_values.to(dtype)
        n_image = grid_thw.shape[0]
        thw = [tuple(r.tolist()) for r in grid_thw]
        total_patches = sum(t * h * w for t, h, w in thw)
        assert pixel_values.shape[0] == total_patches

        x = self.patch_embed(
            pixel_values.view(total_patches, self.patch_embed.in_channels,
                              self.temporal_patch_size, self.patch_size, self.patch_size)
        ).view(total_patches, -1)

        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            grid_thw.to(device), num_grid_per_side=self.num_grid_per_side, mode="bilinear",
            align_corners=True, spatial_merge_size=self.spatial_merge_size)
        pos_embeds = (self.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1).to(dtype)
        x = x + pos_embeds

        position_ids = get_vision_position_ids(grid_thw.to(device), self.spatial_merge_size)
        cos, sin = self.axial(position_ids)
        # per-image attention spans: [0, T0*H0*W0, T0*H0*W0 + T1*H1*W1, ...]
        lens = torch.tensor([int(t * h * w) for t, h, w in thw], device=device)
        cu_seqlens = torch.cat([lens.new_zeros(1), lens.cumsum(0)])

        for blk in self.blocks:
            for i in range(n_image):
                t, h, w = thw[i]
                seqlen, start = t * h * w, int(cu_seqlens[i].item())
                x[start:start + seqlen] = blk(x[start:start + seqlen], cos, sin, seqlen, start)

        # merge spatial_merge_size x spatial_merge_size neighboring patches: per-patch LN
        # first (pre-shuffle norm), then group the 4 patches into one token
        x = self.merger.norm(x).view(total_patches // self.spatial_merge_unit, self.spatial_merge_unit, -1)
        merged = x.reshape(x.shape[0], -1)
        merged = self.merger.linear_fc2(F.gelu(self.merger.linear_fc1(merged)))
        return merged


# MTP head: fc(cat(norm_hidden(h_t), norm_embed(e_{t+1}))) -> one full-attention layer -> norm.
# Follows the DeepSeek-V3/Qwen3-Next MTP convention (HF transformers loads none of the
# ``mtp.*`` weights, so there is no reference module to diff against); the attention
# position of the MTP token is the one right after the main-model hidden state.
class MTPHead(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.fc = _zero_bias_linear(args.dim * 2, args.dim)
        self.block = Qwen35Block(args, "full_attention")
        self.norm = RMSNorm(args.dim, eps=args.norm_eps, zero_centered=True)
        self.norm_hidden = RMSNorm(args.dim, eps=args.norm_eps, zero_centered=True)
        self.norm_embed = RMSNorm(args.dim, eps=args.norm_eps, zero_centered=True)

    def forward(self, h_t, e_next, kv_cache):
        x = self.fc(torch.cat([self.norm_hidden(h_t), self.norm_embed(e_next)], dim=-1))
        x, kv_cache = self.block(x, kv_cache)
        return self.norm(x), kv_cache


class _Args:
    """Plain namespace so the Qwen35 modules stay decoupled from the Llama ModelArgs."""


class AirLLMQwen35Cuda:
    """Manual Qwen3.5 decoder on CUDA with per-layer streaming (see module docstring)."""

    def set_layer_names_dict(self):
        self.layer_names_dict = {
            "embed": "model.language_model.embed_tokens",
            "layer_prefix": "model.language_model.layers",
            "norm": "model.language_model.norm",
            "lm_head": "lm_head",
            "resident": ["model.visual", "mtp"],
        }

    def __init__(self, model_local_path_or_repo_id, device=None, dtype=None,
                 layer_shards_saving_path=None, hf_token=None, delete_original=False,
                 show_memory_util=False):
        self.hf_token = hf_token
        self.set_layer_names_dict()
        self.show_memory_util = show_memory_util

        self.model_local_path, self.checkpoint_path = find_or_create_local_splitted_path(
            model_local_path_or_repo_id,
            layer_shards_saving_path,
            layer_names=self.layer_names_dict,
            hf_token=hf_token,
            delete_original=delete_original)

        self.config = AutoConfig.from_pretrained(
            self.model_local_path,
            token=hf_token if hf_token is not None else None, trust_remote_code=True)
        tcfg = self.config.text_config

        cfg_dtype = getattr(self.config, "torch_dtype", None)
        if isinstance(cfg_dtype, str):
            cfg_dtype = getattr(torch, cfg_dtype, None)
        self.dtype = dtype if dtype is not None else (
            cfg_dtype if isinstance(cfg_dtype, torch.dtype) else torch.bfloat16)
        self.device = torch.device(device if device is not None else default_device())
        self.tie_word_embeddings = bool(getattr(tcfg, "tie_word_embeddings", True))

        self.layer_names = [self.layer_names_dict["embed"]] + \
            [f'{self.layer_names_dict["layer_prefix"]}.{i}' for i in range(tcfg.num_hidden_layers)] + \
            [self.layer_names_dict["norm"], self.layer_names_dict["lm_head"]]

        args = _Args()
        args.dim = tcfg.hidden_size
        args.n_layers = tcfg.num_hidden_layers
        args.n_heads = tcfg.num_attention_heads
        args.n_kv_heads = tcfg.num_key_value_heads
        args.head_dim = getattr(tcfg, "head_dim", None) or tcfg.hidden_size // tcfg.num_attention_heads
        args.hidden_dim = tcfg.intermediate_size
        args.norm_eps = tcfg.rms_norm_eps
        args.vocab_size = tcfg.vocab_size
        rope = tcfg.rope_parameters
        args.rope_theta = rope["rope_theta"]
        args.partial_rotary = rope.get("partial_rotary_factor", 1.0)
        args.layer_types = list(tcfg.layer_types)
        args.linear_num_k_heads = tcfg.linear_num_key_heads
        args.linear_num_v_heads = tcfg.linear_num_value_heads
        args.linear_head_k_dim = tcfg.linear_key_head_dim
        args.linear_head_v_dim = tcfg.linear_value_head_dim
        args.linear_conv_kernel = tcfg.linear_conv_kernel_dim
        self.args = args

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_local_path, token=hf_token if hf_token is not None else None,
            trust_remote_code=True)

        # per-layer persistent caches: full attention -> (k, v) or None;
        # linear attention -> [conv_state, rec_state]
        self.caches = [None] * args.n_layers
        self._init_linear_caches()

        self._load_embed()
        self._load_norm()
        self._load_visual()
        self._load_mtp()

    # ---- weight streaming -----------------------------------------------------------------

    def _init_linear_caches(self):
        for i, lt in enumerate(self.args.layer_types):
            if lt == "linear_attention":
                a = self.args
                conv_state = torch.zeros(1, a.linear_num_k_heads * a.linear_head_k_dim * 2
                                         + a.linear_num_v_heads * a.linear_head_v_dim,
                                         a.linear_conv_kernel - 1,
                                         device=self.device, dtype=self.dtype)
                rec_state = torch.zeros(1, a.linear_num_v_heads, a.linear_head_k_dim,
                                        a.linear_head_v_dim, device=self.device, dtype=torch.float32)
                self.caches[i] = [conv_state, rec_state]

    def _load_embed(self):
        name = self.layer_names_dict["embed"]
        sd = load_layer(self.checkpoint_path, name)
        w = sd[f'{name}.weight'].to(device=self.device, dtype=self.dtype)
        del sd
        self._embed_w = w  # kept resident: lm_head is tied to it

    def _load_norm(self):
        name = self.layer_names_dict["norm"]
        sd = load_layer(self.checkpoint_path, name)
        self._norm_w = sd[f'{name}.weight'].to(device=self.device, dtype=self.dtype)
        del sd

    def _load_block(self, i):
        a = self.args
        block = Qwen35Block(a, a.layer_types[i]).to(device=self.device, dtype=self.dtype)
        layer_name = f'{self.layer_names_dict["layer_prefix"]}.{i}'
        sd = load_layer(self.checkpoint_path, layer_name)
        try:
            prefix = f'{layer_name}.'
            for key, value in sd.items():
                if not key.startswith(prefix):
                    continue
                rel = key[len(prefix):]
                if a.layer_types[i] == "linear_attention":
                    path = _DELTA_WEIGHT_MAP.get(rel)
                else:
                    path = _ATTN_WEIGHT_MAP.get(rel)
                if path is None:
                    if _fill_mlp_and_norms(block, rel, value, self.device, self.dtype):
                        continue
                    print(f"warning: {layer_name}: unexpected weight '{key}' ignored")
                    continue
                _set_weight(block, path, value, self.device, self.dtype)
        finally:
            del sd
        return block

    @staticmethod
    def _evict():
        gc.collect()
        clean_memory()

    def _load_visual(self):
        vcfg = self.config.vision_config
        vis = VisionTower(vcfg, self.args.dim).to(device=self.device, dtype=self.dtype)
        name = "model.visual"
        sd = load_layer(self.checkpoint_path, name)
        try:
            prefix = f'{name}.'
            for key, value in sd.items():
                if not key.startswith(prefix):
                    continue
                rel = key[len(prefix):]
                if rel.startswith("patch_embed."):
                    # checkpoint wraps the Conv3d in a PatchEmbed module (.proj); ours is the raw conv
                    path = "patch_embed." + rel[len("patch_embed.proj."):]
                elif rel.startswith("pos_embed."):
                    path = rel
                elif rel.startswith("blocks."):
                    idx = int(rel.split(".")[1])
                    sub = _VISION_BLOCK_WEIGHT_MAP.get(rel.split(".", 2)[2])
                    if sub is None:
                        print(f"warning: visual: unexpected weight '{key}' ignored")
                        continue
                    path = "blocks." + str(idx) + "." + sub
                elif rel.startswith("merger."):
                    sub = _MERGER_WEIGHT_MAP.get(rel.split(".", 1)[1])
                    if sub is None:
                        print(f"warning: visual: unexpected weight '{key}' ignored")
                        continue
                    path = "merger." + sub
                else:
                    print(f"warning: visual: unexpected weight '{key}' ignored")
                    continue
                _set_weight(vis, path, value, self.device, self.dtype)
        finally:
            del sd
        self.visual = vis

    def _load_mtp(self):
        a = self.args
        mtp = MTPHead(a).to(device=self.device, dtype=self.dtype)
        name = "mtp"
        sd = load_layer(self.checkpoint_path, name)
        try:
            prefix = f'{name}.'
            for key, value in sd.items():
                if not key.startswith(prefix):
                    continue
                rel = key[len(prefix):]
                if rel in ("pre_fc_norm_hidden.weight",):
                    _set_weight(mtp.norm_hidden, "weight", value, self.device, self.dtype)
                elif rel in ("pre_fc_norm_embedding.weight",):
                    _set_weight(mtp.norm_embed, "weight", value, self.device, self.dtype)
                elif rel == "norm.weight":
                    _set_weight(mtp, "norm.weight", value, self.device, self.dtype)
                elif rel.startswith("fc."):
                    _set_weight(mtp, "fc." + rel[len("fc."):], value, self.device, self.dtype)
                elif rel.startswith("layers.0."):
                    path = _MTP_LAYER_WEIGHT_MAP.get(rel[len("layers.0."):])
                    if path is None:
                        if _fill_mlp_and_norms(mtp.block, rel[len("layers.0."):], value, self.device, self.dtype):
                            continue
                        print(f"warning: mtp: unexpected weight '{key}' ignored")
                        continue
                    _set_weight(mtp.block, path, value, self.device, self.dtype)
                else:
                    print(f"warning: mtp: unexpected weight '{key}' ignored")
        finally:
            del sd
        self.mtp = mtp
        self._mtp_cache = None
        self.use_mtp = False  # when True, model_generate also yields an MTP bonus token

    # ---- text generation --------------------------------------------------------------------

    def generate(self, x, temperature=0, max_new_tokens=None, **kwargs):
        x = x.to(self.device) if isinstance(x, torch.Tensor) else torch.tensor(x, device=self.device)
        tokens = []
        for item in self.model_generate(x, temperature=temperature):
            if isinstance(item, (list, tuple)):
                tokens.extend(int(t) for t in item)
            else:
                tokens.append(int(item))
            if max_new_tokens is not None and len(tokens) >= max_new_tokens:
                break
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def _forward_layers(self, x, desc):
        for i in tqdm(range(self.args.n_layers), desc=desc):
            block = self._load_block(i)
            try:
                x, self.caches[i] = block(x, self.caches[i])
            finally:
                del block
            self._evict()
        return x

    def model_generate(self, input_ids, temperature=0):
        input_ids = input_ids.to(self.device)
        with torch.inference_mode():
            # --- prefill ---
            x = F.embedding(input_ids, self._embed_w)
            x = self._forward_layers(x, "prefill layers")
            h_last = self._final_norm(x[:, -1])
            y = sample(F.linear(h_last, self._embed_w), temperature=temperature)
            yield y

            # --- decode loop ---
            while True:
                x = F.embedding(y[:, None], self._embed_w)
                x = self._forward_layers(x, "decode layers")
                h_last = self._final_norm(x[:, -1])
                y = sample(F.linear(h_last, self._embed_w), temperature=temperature)
                yield y
                # optional MTP bonus token: predict the token after y using (h_t, e_y)
                if self.use_mtp and self.mtp is not None:
                    e_y = F.embedding(y[:, None], self._embed_w)
                    h_mtp, self._mtp_cache = self.mtp(h_last, e_y, self._mtp_cache)
                    y_mtp = sample(F.linear(h_mtp[:, -1], self._embed_w), temperature=temperature)
                    yield [int(y_mtp.item())]

    def _final_norm(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.args.norm_eps)
                * (1.0 + self._norm_w.float())).to(self.dtype)

    # ---- vision ---------------------------------------------------------------------------

    def encode_images(self, pixel_values, grid_thw):
        """Run the vision tower on flattened patches; returns merged embeddings
        (N_merged, dim) to be scattered onto the image placeholder positions."""
        with torch.inference_mode():
            return self.visual(pixel_values, grid_thw.to(self.device))
