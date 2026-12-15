# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NemotronLabsDiffusionAttention for sbd_block_diff diffusion LM training with YARN RoPE."""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from megatron.core import tensor_parallel
from megatron.core.extensions.transformer_engine import TEDotProductAttention
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import divide
from torch import Tensor
from torch.nn.attention.flex_attention import flex_attention
from transformers import ROPE_INIT_FUNCTIONS

from megatron.bridge.diffusion.common.dllm import compute_block_mask


# ---------------------------------------------------------------------------
# Compiled flex_attention kernel
# ---------------------------------------------------------------------------


@torch.compile(fullgraph=True, mode="max-autotune-no-cudagraphs", dynamic=False)
def fused_flex_attention(q, k, v, score_mod=None, block_mask=None, return_lse=False):
    """Thin compiled wrapper around flex_attention."""
    return flex_attention(q, k, v, score_mod=score_mod, block_mask=block_mask, return_lse=return_lse)


# ---------------------------------------------------------------------------
# RoPE helpers
# ---------------------------------------------------------------------------


def rotate_half(x):
    """Rotate the last half of the hidden dimension for RoPE."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Apply rotary position embeddings to query and key tensors."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads to match query heads for GQA."""
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _get_llama_4_attn_scale(position_ids: torch.Tensor, beta: float, max_position_embeddings: int) -> torch.Tensor:
    scaling = 1 + beta * torch.log(1 + torch.floor(position_ids / max_position_embeddings))
    return scaling.unsqueeze(-1)


# ---------------------------------------------------------------------------
# YARN-aware Rotary Embedding (supports default + yarn rope_type)
# ---------------------------------------------------------------------------


class Ministral3RotaryEmbedding(nn.Module):
    """RoPE with YARN support, driven by HF ``rope_parameters`` config."""

    inv_freq: torch.Tensor

    def __init__(self, config, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.config = config

        self.rope_type = config.rope_parameters["rope_type"]
        rope_init_fn = self._compute_default_rope_parameters
        if self.rope_type != "default":
            rp = getattr(config, "rope_parameters", {})
            if not hasattr(config, "rope_theta") and "rope_theta" in rp:
                config.rope_theta = rp["rope_theta"]
            if not hasattr(config, "rope_scaling"):
                config.rope_scaling = {k: v for k, v in rp.items() if k != "rope_type"}
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(config, device)

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = inv_freq

    @staticmethod
    def _compute_default_rope_parameters(config=None, device=None, seq_len=None):
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, 1.0

    @torch.no_grad()
    def forward(self, x, position_ids):
        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# ---------------------------------------------------------------------------
# NemotronLabsDiffusionAttention  (sbd_block_diff only)
# ---------------------------------------------------------------------------


class NemotronLabsDiffusionAttention(MegatronModule):
    """NemotronLabsDiffusionAttention for semi-block-diffusion (sbd_block_diff) training.

    The sequence is doubled to ``[xt | x0]`` where xt are noised tokens and x0
    are clean tokens.  RoPE is applied independently to each half.  Llama-4
    style query-key layer scaling is applied when configured.
    """

    def __init__(
        self,
        config: TransformerConfig,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        attention_dropout: float = None,
        softmax_scale: float = None,
        cp_comm_type: str = None,
        pg_collection: ProcessGroupCollection = None,
    ):
        super().__init__(config=config)
        self.config = config

        self.cp_size = config.context_parallel_size

        self.layer_number = max(1, layer_number)

        projection_size = config.kv_channels * config.num_attention_heads

        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp", "cp"])
        else:
            assert hasattr(pg_collection, "tp"), (
                "NemotronLabsDiffusionAttention pg_collection must have tp process group"
            )

        world_size = pg_collection.tp.size()
        self.hidden_size_per_partition = divide(projection_size, world_size)
        self.hidden_size_per_attention_head = divide(projection_size, config.num_attention_heads)
        self.num_attention_heads_per_partition = divide(config.num_attention_heads, world_size)
        self.num_query_groups_per_partition = divide(config.num_query_groups, world_size)

        if softmax_scale is None:
            self.softmax_scale = 1.0 / math.sqrt(self.hidden_size_per_attention_head)
        else:
            self.softmax_scale = softmax_scale

        if config.apply_query_key_layer_scaling:
            self.softmax_scale /= self.layer_number

        self.attention_dropout = torch.nn.Dropout(
            config.attention_dropout if attention_dropout is None else attention_dropout
        )

        # RoPE setup (always required)
        hf_text_config = getattr(config.hf_config, "text_config", config.hf_config)
        hf_text_config.max_position_embeddings = config.seq_length
        self.rope_embedding_module = Ministral3RotaryEmbedding(hf_text_config)

        # Llama-4 style query scaling (optional)
        self.beta = None
        self.max_position_embeddings = None
        if getattr(config, "apply_llama4_style_query_key_layer_scaling", False):
            self.beta = hf_text_config.rope_parameters["llama_4_scaling_beta"]
            self.max_position_embeddings = hf_text_config.rope_parameters["original_max_position_embeddings"]
            if (
                hasattr(config, "yarn_rotary_scaling_factor")
                and config.yarn_rotary_scaling_factor != hf_text_config.rope_parameters["factor"]
            ):
                hf_text_config.rope_parameters["factor"] = config.yarn_rotary_scaling_factor

        # CP-capable causal attention has no parameters; construct it on first use.
        # Keep the CP=1 SDPA path unchanged.
        self._ar_core_attention = None
        self._ar_core_attention_kwargs = dict(
            config=config,
            layer_number=self.layer_number,
            attn_mask_type=AttnMaskType.causal,
            attention_type=attention_type or "self",
            attention_dropout=0.0,
            softmax_scale=self.softmax_scale,
            cp_comm_type=cp_comm_type,
            pg_collection=pg_collection,
        )

        # Long causal sequences never use the doubled diffusion mask.
        self.mask = None

        import torch._dynamo.config as dcfg

        dcfg.cache_size_limit = 512

        # Inference state
        self._inference_mode = False
        self._inference_causal = True
        self._cache_enabled = False
        self._kv_cache_k = None
        self._kv_cache_v = None
        self._kv_cache_seq_len = 0

    def set_inference_mode(self, enabled: bool):
        """Enable or disable inference mode. Clears cache on disable."""
        self._inference_mode = enabled
        if not enabled:
            self.clear_kv_cache()

    def set_inference_params(self, causal: bool, cache_enabled: bool):
        self._inference_causal = causal
        self._cache_enabled = cache_enabled

    def clear_kv_cache(self):
        self._kv_cache_k = None
        self._kv_cache_v = None
        self._kv_cache_seq_len = 0

    def _get_ar_core_attention(self) -> TEDotProductAttention:
        """Lazily build the CP-capable causal TE core on first use (AR/causal path only).

        Kept out of ``__init__`` so the pure diffusion-training path never constructs it.
        ``TEDotProductAttention`` holds no learnable parameters, so late construction is
        safe (no optimizer/checkpoint/.to() implications).
        """
        if self._ar_core_attention is None:
            self._ar_core_attention = TEDotProductAttention(**self._ar_core_attention_kwargs)
        return self._ar_core_attention

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor = None,
        attn_mask_type: AttnMaskType = None,
        attention_bias: Tensor = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        if self._inference_mode:
            return self._inference_forward(query, key, value, packed_seq_params)

        if self.cp_size > 1:
            raise ValueError("Context parallelism requires causal attention with KV caching disabled")
        assert packed_seq_params is None, "Packed sequence is not supported in diffusion attention mode"

        # Position ids for each half of the doubled sequence
        half_seq_len = query.shape[0] // 2
        position_ids = torch.arange(half_seq_len, device=query.device).unsqueeze(0)
        cos, sin = self.rope_embedding_module(query, position_ids)

        # [sq, b, np, hn] -> [b, np, sq, hn]
        query = query.transpose(0, 1).transpose(1, 2)
        key = key.transpose(0, 1).transpose(1, 2)
        value = value.transpose(0, 1).transpose(1, 2)

        # Apply RoPE independently to each half (xt and x0)
        q1, q2 = query.chunk(2, dim=2)
        k1, k2 = key.chunk(2, dim=2)
        q1, k1 = apply_rotary_pos_emb(q1, k1, cos, sin)
        q2, k2 = apply_rotary_pos_emb(q2, k2, cos, sin)
        query = torch.cat([q1, q2], dim=2)
        key = torch.cat([k1, k2], dim=2)

        # Llama-4 attention scaling
        if self.beta is not None:
            cache_position = torch.arange(query.shape[2], device=query.device)
            query = query * _get_llama_4_attn_scale(cache_position, self.beta, self.max_position_embeddings).to(
                query.dtype
            )

        # GQA: expand KV heads
        n_rep = self.num_attention_heads_per_partition // self.num_query_groups_per_partition
        key = repeat_kv(key, n_rep)
        value = repeat_kv(value, n_rep)

        if self.mask is None:
            self.mask = compute_block_mask(
                block_size=getattr(self.config, "block_size", 16),
                max_seq_length=self.config.seq_length,
            )
        context = fused_flex_attention(query, key, value, block_mask=self.mask)

        # Dropout
        if not self.config.sequence_parallel:
            with tensor_parallel.get_cuda_rng_tracker().fork():
                context = self.attention_dropout(context)
        else:
            context = self.attention_dropout(context)

        # [b, np, sq, hn] -> [sq, b, hp]
        context = context.transpose(1, 2).transpose(0, 1)
        new_context_shape = context.size()[:-2] + (self.hidden_size_per_partition,)
        context = context.contiguous().view(*new_context_shape)

        return context

    def _inference_forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        packed_seq_params: PackedSeqParams | None = None,
    ) -> Tensor:
        """SDPA-based forward for inference with KV cache support.

        Args:
            query, key, value: [seq_len, batch, num_heads, head_dim]  (Megatron layout)

        The method:
          1. Computes position IDs accounting for cached tokens
          2. Applies RoPE (same module as training)
          3. Applies Llama-4 attention scaling
          4. Concatenates new K/V with cached K/V
          5. Applies GQA repeat_kv
          6. Runs SDPA with causal or bidirectional mask
          7. Optionally stores the new K/V in cache
        """
        if packed_seq_params is not None:
            if not self._inference_causal or self._cache_enabled:
                raise ValueError("Packed AR attention requires causal=True and cache_enabled=False")
            if packed_seq_params.qkv_format != "thd":
                raise ValueError("Packed AR attention requires qkv_format='thd'")
            return self._packed_causal_forward(query, key, value, packed_seq_params)
        if self.cp_size > 1 and (not self._inference_causal or self._cache_enabled):
            raise ValueError("Unpacked CP attention requires causal=True and cache_enabled=False")
        sq = query.shape[0]

        # Transpose to [b, np, s, hn]
        query = query.transpose(0, 1).transpose(1, 2)
        key = key.transpose(0, 1).transpose(1, 2)
        value = value.transpose(0, 1).transpose(1, 2)

        # Position IDs: new tokens start after the cached tokens
        offset = self._kv_cache_seq_len
        if self.cp_size > 1:
            if sq % 2:
                raise ValueError("CP-local sequence length must be even for zigzag sharding")
            cp_group = self._ar_core_attention_kwargs["pg_collection"].cp
            cp_rank = cp_group.rank()
            segment = sq // 2
            positions = torch.arange(segment, device=query.device)
            # Each rank owns one early and one late segment of every sample.
            q_position_ids = torch.cat(
                (
                    positions + cp_rank * segment,
                    positions + (2 * self.cp_size - cp_rank - 1) * segment,
                )
            ).unsqueeze(0)
            k_position_ids = q_position_ids
        else:
            q_position_ids = torch.arange(offset, offset + sq, device=query.device).unsqueeze(0)
            k_position_ids = torch.arange(offset, offset + sq, device=key.device).unsqueeze(0)

        cos, sin = self.rope_embedding_module(query, q_position_ids)
        cos_k, sin_k = self.rope_embedding_module(key, k_position_ids)

        # Apply RoPE to new Q and K
        cos_q = cos.unsqueeze(1)
        sin_q = sin.unsqueeze(1)
        cos_k = cos_k.unsqueeze(1)
        sin_k = sin_k.unsqueeze(1)
        query = (query * cos_q) + (rotate_half(query) * sin_q)
        key = (key * cos_k) + (rotate_half(key) * sin_k)

        # Llama-4 attention scaling on query
        if self.beta is not None:
            scale = _get_llama_4_attn_scale(q_position_ids.squeeze(0), self.beta, self.max_position_embeddings).to(
                query.dtype
            )
            query = query * scale  # broadcast [sq, 1] -> [b, np, sq, hn]

        if self.cp_size > 1:
            # Preserve SBHD batches: TE exchanges K/V across the CP group and
            # applies global causal masking without any packed-sequence metadata.
            return self._get_ar_core_attention()(
                query.permute(2, 0, 1, 3).contiguous(),
                key.permute(2, 0, 1, 3).contiguous(),
                value.permute(2, 0, 1, 3).contiguous(),
                attention_mask=None,
                attn_mask_type=AttnMaskType.causal,
            )

        # Concatenate with KV cache
        if self._kv_cache_k is not None:
            full_key = torch.cat([self._kv_cache_k, key], dim=2)
            full_value = torch.cat([self._kv_cache_v, value], dim=2)
        else:
            full_key = key
            full_value = value

        # Update cache if enabled
        if self._cache_enabled:
            self._kv_cache_k = full_key.detach()
            self._kv_cache_v = full_value.detach()
            self._kv_cache_seq_len = full_key.shape[2]

        # GQA: repeat KV heads to match query heads
        n_rep = self.num_attention_heads_per_partition // self.num_query_groups_per_partition
        full_key_expanded = repeat_kv(full_key, n_rep)
        full_value_expanded = repeat_kv(full_value, n_rep)

        sk = full_key_expanded.shape[2]

        # Build attention mask for SDPA
        if not self._inference_causal:
            # Bidirectional: no mask needed
            attn_mask = None
            is_causal = False
        elif sq == sk:
            # Full prefill: use SDPA's built-in causal
            attn_mask = None
            is_causal = True
        else:
            # Decode with KV cache: build explicit causal mask
            q_pos = torch.arange(offset, offset + sq, device=query.device)
            k_pos = torch.arange(sk, device=query.device)
            mask = q_pos[:, None] >= k_pos[None, :]  # [sq, sk]
            attn_mask = torch.zeros(sq, sk, dtype=query.dtype, device=query.device)
            attn_mask.masked_fill_(~mask, float("-inf"))
            attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, sq, sk]
            is_causal = False

        context = F.scaled_dot_product_attention(
            query,
            full_key_expanded,
            full_value_expanded,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=self.softmax_scale,
        )

        # Reshape back to Megatron layout: [sq, b, hp]
        context = context.transpose(1, 2).transpose(0, 1)  # [sq, b, np, hn]
        new_shape = context.size()[:-2] + (self.hidden_size_per_partition,)
        context = context.contiguous().view(*new_shape)
        return context

    @staticmethod
    def _packed_position_ids(
        packed_seq_params: PackedSeqParams,
        total_tokens: int,
        device: torch.device,
        cp_group: "torch.distributed.ProcessGroup | None" = None,
    ) -> Tensor:
        """Per-pack RoPE position ids for THD packing, correct under context parallelism.

        Positions reset to 0 at each packed sub-sequence boundary (so RoPE / Llama-4
        scaling are per-sequence). Under CP, Megatron load-balanced ("zigzag") shards
        each padded pack of length ``Lp`` into ``2*cp`` segments of ``cp_seg = Lp//(2*cp)``;
        this rank holds segments ``[cp_rank]`` (global positions ``cp_rank*cp_seg ...``)
        and ``[2*cp - cp_rank - 1]``. We reproduce that mapping (matching Megatron's
        ``_get_thd_freqs_on_this_cp_rank``) so the local tokens get their true global
        within-pack positions.

        Returns [1, local_total_tokens].
        """
        # Megatron's thd RoPE uses the padded cu_seqlens (full, un-divided by CP).
        cu = (
            packed_seq_params.cu_seqlens_q_padded
            if packed_seq_params.cu_seqlens_q_padded is not None
            else packed_seq_params.cu_seqlens_q
        )
        cp_size = 1 if cp_group is None else cp_group.size()

        if cp_size == 1:
            t = torch.arange(total_tokens, device=device, dtype=cu.dtype)
            pack = (torch.searchsorted(cu, t, right=True) - 1).clamp(min=0)
            return (t - cu[pack]).to(torch.long).unsqueeze(0)

        cp_rank = cp_group.rank()
        chunks = []
        for p in range(cu.numel() - 1):
            lp = int((cu[p + 1] - cu[p]).item())  # full (padded) pack length
            if lp <= 0:
                continue
            if lp % (2 * cp_size) != 0:
                raise ValueError("Packed sequence lengths must be divisible by 2 * context_parallel_size")
            cp_seg = lp // (2 * cp_size)
            fwd = cp_rank * cp_seg
            bwd = (2 * cp_size - cp_rank - 1) * cp_seg
            chunks.append(torch.arange(fwd, fwd + cp_seg, device=device))
            chunks.append(torch.arange(bwd, bwd + cp_seg, device=device))
        pos = (
            torch.cat(chunks).to(torch.long).unsqueeze(0)
            if chunks
            else torch.zeros(1, total_tokens, dtype=torch.long, device=device)
        )
        if pos.numel() != total_tokens:
            raise ValueError("Packed boundaries do not match the CP-local token count")
        return pos

    def _packed_causal_forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        packed_seq_params: PackedSeqParams,
    ) -> Tensor:
        """AR / causal forward for THD-packed (and optionally CP-sharded) sequences.

        Causal attention is `no_bias`, which TE supports with qkv_format="thd" and
        context parallelism, so we apply the model's RoPE + Llama-4 scaling with
        per-pack positions and delegate the attention to the CP-capable causal TE
        core. The CP group (if any) is carried in packed_seq_params.cp_group.

        query, key, value: [total, np, hn] (Megatron squeezes the dummy batch dim
        for thd before calling core_attention). A 4D [total, 1, np, hn] caller (e.g.
        unit tests) is also accepted and squeezed.
        """
        # Normalize to 3D THD layout [total, heads, hn].
        if query.dim() == 4:
            query = query.squeeze(1)
            key = key.squeeze(1)
            value = value.squeeze(1)
        total = query.shape[0]

        # Per-pack RoPE (positions reset at each cu_seqlens boundary). Under CP the
        # local tokens are a zigzag slice of the full sequence, so positions must be
        # the true global within-pack positions (see _packed_position_ids).
        cp_group = packed_seq_params.cp_group
        if cp_group is None and self.cp_size > 1:
            cp_group = self._ar_core_attention_kwargs["pg_collection"].cp
        position_ids = self._packed_position_ids(packed_seq_params, total, query.device, cp_group)  # [1, total]
        cos, sin = self.rope_embedding_module(query, position_ids)
        cos = cos.squeeze(0).unsqueeze(1)
        sin = sin.squeeze(0).unsqueeze(1)
        q = (query * cos) + (rotate_half(query) * sin)  # [total, np, hn]
        k = (key * cos) + (rotate_half(key) * sin)  # [total, n_kv, hn]
        v = value

        # Llama-4 query scaling (per-pack positions); scale [total, 1] -> [total, 1, 1]
        # to broadcast over [total, np, hn].
        if self.beta is not None:
            scale = _get_llama_4_attn_scale(position_ids.squeeze(0), self.beta, self.max_position_embeddings).to(
                q.dtype
            )
            q = q * scale.unsqueeze(-1)

        # q/k/v are already 3D [total, heads, hn] == TE's thd layout. GQA is handled
        # inside TE (num_gqa_groups). TE converts AttnMaskType.causal -> padding_causal
        # for thd and applies per-pack causal masking via cu_seqlens in packed_seq_params.
        context = self._get_ar_core_attention()(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            attention_mask=None,
            attn_mask_type=AttnMaskType.causal,
            packed_seq_params=packed_seq_params,
        )
        # Restore [total, b=1, hidden] (Megatron reshapes thd output to this anyway).
        if context.dim() == 2:
            context = context.unsqueeze(1)
        return context
