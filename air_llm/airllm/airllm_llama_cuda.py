"""Manual (hand-written) CUDA implementation of the Llama decoder, mirroring
``airllm_llama_mlx.py``.

The MLX port implements the transformer block itself (no transformers forward pass) and,
per layer: build the block -> load that layer's shard weights -> run -> ``del`` + gc.
This file does the same on CUDA/torch: hand-written RMSNorm / GQA attention / SwiGLU
modules, weights streamed from the per-layer safetensors shards onto the GPU right
before the block runs and evicted (del + gc + empty_cache) right after, so only one
decoder layer is resident on the GPU at a time.

Weight layout is the standard Llama/HF layout (``model.layers.{i}.self_attn.*_proj``,
``mlp.{gate,up,down}_proj``, ``input/post_attention_layernorm``), which Qwen2, Llama and
Mistral checkpoints all use.

Usage::

    from airllm import AirLLMLlamaCuda
    model = AirLLMLlamaCuda("Qwen/Qwen3.5-0.8B")
    print(model.generate(tokenizer(input_text, return_tensors="pt")["input_ids"],
                         max_new_tokens=64))
"""
import gc

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

from transformers import AutoConfig, AutoTokenizer
from tqdm import tqdm

from .persist import ModelPersister
from .utils import clean_memory, load_layer, find_or_create_local_splitted_path, default_device


@dataclass
class ModelArgs:
    dim: int
    n_layers: int
    head_dim: int
    hidden_dim: int
    n_heads: int
    n_kv_heads: int
    norm_eps: float
    vocab_size: int
    rope_theta: float


def get_model_args_from_config(config):
    """Same extraction as the MLX port, without the MLX-only ``sanitize_config`` step."""
    n_heads = config.num_attention_heads
    n_kv_heads = getattr(config, "num_key_value_heads", None) or n_heads
    head_dim = getattr(config, "head_dim", None) or (config.hidden_size // n_heads)
    rope_theta = getattr(config, "rope_theta", None) or 10000.0
    return ModelArgs(
        dim=config.hidden_size,
        n_layers=config.num_hidden_layers,
        head_dim=head_dim,
        hidden_dim=config.intermediate_size,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        norm_eps=config.rms_norm_eps,
        vocab_size=config.vocab_size,
        rope_theta=rope_theta,
    )


class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-5, zero_centered: bool = False):
        super().__init__()
        # Qwen3.5 norms are zero-centered: scale by (1 + w) with w init 0 (Llama/Qwen3 use w init 1).
        self.zero_centered = zero_centered
        self.weight = nn.Parameter(torch.zeros(dims) if zero_centered else torch.ones(dims), requires_grad=False)
        self.eps = eps

    def forward(self, x):
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdims=True) + self.eps)
        if self.zero_centered:
            return (1.0 + self.weight) * normed.to(x.dtype)
        return self.weight * normed.to(x.dtype)


def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """HF non-traditional rotary embedding (matches the ``rope_traditional=False`` MLX port).
    ``rope_dim < head_dim`` rotates only the first ``rope_dim`` dims and passes the rest
    through (Qwen3.5's ``partial_rotary_factor``); the default is full-dim rotation."""

    def __init__(self, head_dim: int, theta: float, rope_dim: int | None = None):
        super().__init__()
        rope_dim = head_dim if rope_dim is None else rope_dim
        assert head_dim % rope_dim == 0, f"rope_dim={rope_dim} must divide head_dim={head_dim}"
        inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.rope_dim = rope_dim

    def forward(self, x, offset=0):
        # x: (B, H, L, D)
        t = torch.arange(offset, offset + x.shape[2], device=x.device, dtype=self.inv_freq.dtype)
        emb = torch.cat((freqs := torch.outer(t, self.inv_freq), freqs), dim=-1).to(x.dtype)
        cos, sin = emb[None, None], emb[None, None]
        xd = x[..., : self.rope_dim]
        rotated = xd * cos.cos() + _rotate_half(xd) * sin.sin()
        if self.rope_dim == x.shape[-1]:
            return rotated
        return torch.cat((rotated, x[..., self.rope_dim:]), dim=-1)


def _zero_bias_linear(in_features, out_features):
    """Linear with a bias that is zero unless the checkpoint provides one.

    Qwen2's sub-3B checkpoints ship attention biases (``attention_bias: true``); Llama and
    Qwen3 do not. Zero-init makes the two cases numerically identical when the shard has no bias.
    """
    lin = nn.Linear(in_features, out_features, bias=True)
    nn.init.zeros_(lin.bias)
    return lin


class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.n_heads
        self.n_kv_heads = args.n_kv_heads
        self.head_dim = args.head_dim
        self.repeats = args.n_heads // args.n_kv_heads
        assert args.n_heads % args.n_kv_heads == 0, (
            f"n_heads={args.n_heads} must be a multiple of n_kv_heads={args.n_kv_heads} "
            f"(KV-head expansion); such checkpoints need the transformers path instead")
        self.q_proj = _zero_bias_linear(args.dim, args.n_heads * args.head_dim)
        self.k_proj = _zero_bias_linear(args.dim, args.n_kv_heads * args.head_dim)
        self.v_proj = _zero_bias_linear(args.dim, args.n_kv_heads * args.head_dim)
        self.o_proj = _zero_bias_linear(args.n_heads * args.head_dim, args.dim)
        # Qwen3 checkpoints carry per-head RMSNorm on q/k (Llama/Qwen2 have none).
        # Default to identity; the flag is flipped when the shard provides the weights.
        self.has_qk_norm = False
        self.q_norm = nn.Parameter(torch.ones(args.head_dim), requires_grad=False)
        self.k_norm = nn.Parameter(torch.ones(args.head_dim), requires_grad=False)
        self.rope = RotaryEmbedding(args.head_dim, args.rope_theta)

    def forward(self, x, kv_cache=None):
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Qwen3-style per-head RMSNorm on q/k, applied before RoPE (fp32 math, cast back).
        if self.has_qk_norm:
            qf, kf = q.float(), k.float()
            q = (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdims=True) + 1e-6) * self.q_norm).to(q.dtype)
            k = (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdims=True) + 1e-6) * self.k_norm).to(k.dtype)

        offset = kv_cache[0].shape[2] if kv_cache is not None else 0
        q, k = self.rope(q, offset), self.rope(k, offset)
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)

        if self.repeats > 1:  # GQA: expand KV heads the way the MLX port does
            k = k.repeat_interleave(self.repeats, dim=1)
            v = v.repeat_interleave(self.repeats, dim=1)

        # Prefill (no cache yet) needs the causal mask; decode steps query a single
        # token against the full cached past, so no mask.
        out = F.scaled_dot_product_attention(q, k, v, is_causal=kv_cache is None)
        return self.o_proj(out.transpose(1, 2).reshape(B, L, -1)), new_cache


class FeedForward(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.gate = _zero_bias_linear(args.dim, args.hidden_dim)
        self.up = _zero_bias_linear(args.dim, args.hidden_dim)
        self.down = _zero_bias_linear(args.hidden_dim, args.dim)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class TransformerBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.attention = Attention(args)
        self.feed_forward = FeedForward(args)
        self.input_layernorm = RMSNorm(args.dim, eps=args.norm_eps)
        self.post_attention_layernorm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(self, x, kv_cache=None):
        r, new_cache = self.attention(self.input_layernorm(x), kv_cache)
        h = x + r
        return h + self.feed_forward(self.post_attention_layernorm(h)), new_cache


# HF shard key (relative to the layer prefix) -> module attribute path in TransformerBlock
_LAYER_WEIGHT_MAP = {
    "self_attn.q_proj.weight": "attention.q_proj.weight",
    "self_attn.k_proj.weight": "attention.k_proj.weight",
    "self_attn.v_proj.weight": "attention.v_proj.weight",
    "self_attn.o_proj.weight": "attention.o_proj.weight",
    "self_attn.q_proj.bias": "attention.q_proj.bias",
    "self_attn.k_proj.bias": "attention.k_proj.bias",
    "self_attn.v_proj.bias": "attention.v_proj.bias",
    "self_attn.o_proj.bias": "attention.o_proj.bias",
    "self_attn.q_norm.weight": "attention.q_norm",
    "self_attn.k_norm.weight": "attention.k_norm",
    "mlp.gate_proj.weight": "feed_forward.gate.weight",
    "mlp.up_proj.weight": "feed_forward.up.weight",
    "mlp.down_proj.weight": "feed_forward.down.weight",
    "mlp.gate_proj.bias": "feed_forward.gate.bias",
    "mlp.up_proj.bias": "feed_forward.up.bias",
    "mlp.down_proj.bias": "feed_forward.down.bias",
    "input_layernorm.weight": "input_layernorm.weight",
    "post_attention_layernorm.weight": "post_attention_layernorm.weight",
}


def _set_weight(module, dotted_path, value, device, dtype):
    *parents, name = dotted_path.split(".")
    for part in parents:
        module = getattr(module, part)
    with torch.no_grad():
        getattr(module, name).copy_(value.to(device=device, dtype=dtype))


def sample(logits, temperature=0):
    if temperature == 0:
        return logits.argmax(dim=-1)
    return torch.multinomial(F.softmax(logits / temperature, dim=-1), num_samples=1).squeeze(-1)


class AirLLMLlamaCuda:
    """Manual Llama decoder on CUDA: per-layer load -> compute -> evict, mirroring
    ``AirLLMLlamaMlx.model_generate`` (which rebuilds each block and ``del``s it per layer)."""

    def set_layer_names_dict(self):
        self.layer_names_dict = {
            "embed": "model.embed_tokens",
            "layer_prefix": "model.layers",
            "norm": "model.norm",
            "lm_head": "lm_head",
        }

    def __init__(self, model_local_path_or_repo_id, device=None, dtype=None, max_seq_len=512,
                 layer_shards_saving_path=None, profiling_mode=False, compression=None,
                 hf_token=None, delete_original=False, show_memory_util=False, layers_per_step=3):
        self.hf_token = hf_token
        self.set_layer_names_dict()
        self.show_memory_util = show_memory_util

        self.model_local_path, self.checkpoint_path = find_or_create_local_splitted_path(
            model_local_path_or_repo_id,
            layer_shards_saving_path,
            compression=compression,
            layer_names=self.layer_names_dict,
            hf_token=hf_token,
            delete_original=delete_original)

        if hf_token is not None:
            self.config = AutoConfig.from_pretrained(self.model_local_path, token=hf_token, trust_remote_code=True)
        else:
            self.config = AutoConfig.from_pretrained(self.model_local_path, trust_remote_code=True)

        self.model_args = get_model_args_from_config(self.config)

        cfg_dtype = getattr(self.config, "torch_dtype", None)
        if isinstance(cfg_dtype, str):
            cfg_dtype = getattr(torch, cfg_dtype, None)
        self.dtype = dtype if dtype is not None else (
            cfg_dtype if isinstance(cfg_dtype, torch.dtype) else torch.float16)

        self.device = torch.device(device if device is not None else default_device())
        self.max_seq_len = max_seq_len
        # Number of layers kept resident and computed together before evicting the chunk.
        # 1 = strictest VRAM (one block at a time); higher = fewer disk reads/evict cycles
        # at the cost of ~layers_per_step blocks of transient VRAM.
        self.layers_per_step = max(1, int(layers_per_step))
        self.tie_word_embeddings = bool(getattr(self.config, "tie_word_embeddings", False))

        self.layer_names = [self.layer_names_dict["embed"]] + \
            [f'{self.layer_names_dict["layer_prefix"]}.{i}' for i in range(self.model_args.n_layers)] + \
            [self.layer_names_dict["norm"], self.layer_names_dict["lm_head"]]

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_local_path, token=hf_token if hf_token is not None else None,
            trust_remote_code=True)

    # ---- weight streaming (the manual load / evict part) ---------------------------------

    def _embed_weight(self):
        state_dict = load_layer(self.checkpoint_path, self.layer_names_dict["embed"])
        try:
            return state_dict[f'{self.layer_names_dict["embed"]}.weight'].to(
                device=self.device, dtype=self.dtype)
        finally:
            del state_dict

    def _lm_head_weight(self, embed_weight=None):
        """lm_head weight; tied-embedding checkpoints have no lm_head shard, so reuse embed."""
        if self.tie_word_embeddings:
            if embed_weight is None:
                embed_weight = self._embed_weight()
            return embed_weight
        state_dict = load_layer(self.checkpoint_path, self.layer_names_dict["lm_head"])
        try:
            return state_dict[f'{self.layer_names_dict["lm_head"]}.weight'].to(
                device=self.device, dtype=self.dtype)
        finally:
            del state_dict

    def _load_block(self, i):
        """Build layer i's block and fill it from its shard. Returns the block; the caller
        must evict it (``_evict``) once the forward is done."""
        block = TransformerBlock(self.model_args).to(device=self.device, dtype=self.dtype)
        layer_name = f'{self.layer_names_dict["layer_prefix"]}.{i}'
        state_dict = load_layer(self.checkpoint_path, layer_name)
        try:
            prefix = f'{layer_name}.'
            for key, value in state_dict.items():
                if not key.startswith(prefix):
                    continue
                path = _LAYER_WEIGHT_MAP.get(key[len(prefix):])
                if path is None:
                    print(f"warning: {layer_name}: unexpected weight '{key}' ignored")
                    continue
                _set_weight(block, path, value, self.device, self.dtype)
                if path in ("attention.q_norm", "attention.k_norm"):
                    block.attention.has_qk_norm = True
        finally:
            del state_dict
        return block

    @staticmethod
    def _evict():
        """MLX's ``del l; gc.collect()`` on CUDA: the caller drops the references, this
        just reclaims (gc for CPU, empty_cache for the CUDA allocator)."""
        gc.collect()
        clean_memory()

    # ---- generation, mirroring AirLLMLlamaMlx.model_generate ------------------------------

    def generate(self, x, temperature=0, max_new_tokens=None, **kwargs):
        x = x.to(self.device) if isinstance(x, torch.Tensor) else torch.tensor(x, device=self.device)
        tokens = []
        for token in self.model_generate(x, temperature=temperature):
            tokens.append(token.item())
            if max_new_tokens is not None and len(tokens) >= max_new_tokens:
                break
        return self.tokenizer.decode(tokens)

    def _forward_layers(self, x, caches, desc):
        """Run ``x`` through all decoder layers, keeping at most ``self.layers_per_step``
        blocks resident: load a chunk, forward it in order (residual order is preserved),
        then evict the whole chunk."""
        n_layers = self.model_args.n_layers
        chunk = self.layers_per_step
        for start in tqdm(range(0, n_layers, chunk), desc=desc):
            end = min(start + chunk, n_layers)
            blocks = {i: self._load_block(i) for i in range(start, end)}
            try:
                for i in range(start, end):
                    x, caches[i] = blocks[i](x, caches[i])
            finally:
                del blocks
            torch.cuda.synchronize()
            self._evict()
        return x

    def model_generate(self, input_ids, temperature=0):
        args = self.model_args
        n_layers = args.n_layers
        input_ids = input_ids.to(self.device)

        # --- prompt (prefill) ---------------------------------------------------------
        # The embed table is needed again for lm_head when embeddings are tied, in which case
        # we keep it instead of evicting it.
        # inference_mode: inference-only path; without it the KV caches' autograd graphs
        # would pin every layer's weights of each forward step (a ~1 block-size VRAM leak
        # per decode step).
        with torch.inference_mode():
            keep_embed = self.tie_word_embeddings
            embed_w = self._embed_weight()
            x = F.embedding(input_ids, embed_w)
            torch.cuda.synchronize()
            if not keep_embed:
                del embed_w
                self._evict()

            caches = [None] * n_layers
            x = self._forward_layers(x, caches, "prefill layers")

            norm_w = load_layer(self.checkpoint_path, self.layer_names_dict["norm"])
            try:
                x = x[:, -1] * torch.rsqrt(x[:, -1].float().pow(2).mean(-1, keepdim=True) + args.norm_eps)
                x = x.to(self.dtype) * norm_w[f'{self.layer_names_dict["norm"]}.weight'].to(
                    device=self.device, dtype=self.dtype)
            finally:
                del norm_w
                self._evict()

            lm_w = self._lm_head_weight(embed_w if keep_embed else None)
            y = sample(F.linear(x, lm_w), temperature=temperature)
            if not keep_embed:
                del lm_w
                self._evict()
            yield y

            # --- decode loop ----------------------------------------------------------------
            while True:
                # re-embed the single new token, mirroring the MLX per-step reload
                embed_w = self._embed_weight()
                x = F.embedding(y[:, None], embed_w)
                torch.cuda.synchronize()

                x = self._forward_layers(x, caches, "decode layers")

                norm_w = load_layer(self.checkpoint_path, self.layer_names_dict["norm"])
                try:
                    x = x[:, -1] * torch.rsqrt(x[:, -1].float().pow(2).mean(-1, keepdim=True) + args.norm_eps)
                    x = x.to(self.dtype) * norm_w[f'{self.layer_names_dict["norm"]}.weight'].to(
                        device=self.device, dtype=self.dtype)
                finally:
                    del norm_w
                    self._evict()

                lm_w = self._lm_head_weight(embed_w if keep_embed else None)
                y = sample(F.linear(x, lm_w), temperature=temperature)
                del embed_w
                if not keep_embed:
                    del lm_w
                self._evict()
                yield y
