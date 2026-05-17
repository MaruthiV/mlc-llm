"""Implementation of EAGLE-3 architecture (multi-layer hidden fusion + draft vocab subset).

Differences from `eagle` (EAGLE-1):
  - `fc`: Linear(3H → H) over CONCAT of (low/mid/late) target hidden states
    (vs EAGLE-1's Linear(2H → H) over (input_embed, single hidden)).
  - Attention input is 2H — the decoder layer normalises `input_embed` and
    `hidden_state` separately (input_layernorm, hidden_norm), concatenates, and
    feeds the 2H tensor to widened q/k/v projections.
  - `lm_head` is a separate trainable Linear(H → draft_vocab_size) (default 32K),
    NOT tied to the target's embedding. A `d2t` int32[draft_vocab_size] buffer
    maps draft indices back to target vocab.

Reference: arXiv 2503.01840 (EAGLE-3); SafeAILab/EAGLE traineagle3/cnets.py;
sgl-project/SpecForge specforge/core/eagle3.py.
"""

import dataclasses
from typing import Optional

from tvm import tirx
from tvm.relax.frontend import nn
from tvm.relax.frontend.nn import Tensor, op

from mlc_llm import op as op_ext
from mlc_llm.model.llama.llama_model import LlamaConfig, LlamaFFN
from mlc_llm.nn import PagedKVCache, RopeMode
from mlc_llm.support import logging
from mlc_llm.support import tensor_parallel as tp

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class Eagle3Config(LlamaConfig):
    """Configuration of the EAGLE-3 draft head."""

    draft_vocab_size: int = 32000
    bias: bool = False  # AngelSlim heads use no bias on attention/MLP projections


class Eagle3Attention(nn.Module):
    """GQA attention with 2H input dim (concat of [input_emb_norm, hidden_norm])."""

    def __init__(self, config: Eagle3Config):
        self.head_dim = config.head_dim
        self.num_q_heads = config.num_attention_heads // config.tensor_parallel_shards
        self.num_kv_heads = config.num_key_value_heads // config.tensor_parallel_shards
        self.hidden_size = config.hidden_size

        in_dim = 2 * config.hidden_size  # widened input (concat of two normed streams)
        self.q_proj = nn.Linear(in_dim, self.num_q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(in_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(in_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(
            self.num_q_heads * self.head_dim, config.hidden_size, bias=False
        )

    def forward(self, x: Tensor, paged_kv_cache: PagedKVCache, layer_id: int):
        # x: (B, T, 2H)
        d = self.head_dim
        h_q = self.num_q_heads
        h_kv = self.num_kv_heads
        b, s = x.shape[0], x.shape[1]
        q = self.q_proj(x)  # (B, T, h_q*d)
        k = self.k_proj(x)  # (B, T, h_kv*d)
        v = self.v_proj(x)  # (B, T, h_kv*d)
        qkv = op.concat([q, k, v], dim=-1)  # (B, T, (h_q+2*h_kv)*d)
        qkv = op.reshape(qkv, (b, s, h_q + 2 * h_kv, d))
        attn_out = op.reshape(
            paged_kv_cache.attention_with_fused_qkv(
                layer_id, qkv, h_q, sm_scale=self.head_dim**-0.5
            ),
            (b, s, h_q * d),
        )
        return self.o_proj(attn_out)


class Eagle3DecoderLayer(nn.Module):
    """EAGLE-3 single decoder layer:
        1. input_emb → input_layernorm
        2. hidden_state → hidden_norm
        3. concat → 2H → attention → +residual_hidden
        4. post_attention_layernorm → MLP → +residual
    """

    def __init__(self, config: Eagle3Config):
        rms_norm_eps = config.rms_norm_eps
        self.self_attn = Eagle3Attention(config)
        self.mlp = LlamaFFN(config)
        # Two separate norms BEFORE the concat-then-attention.
        self.input_layernorm = nn.RMSNorm(config.hidden_size, -1, rms_norm_eps, bias=False)
        self.hidden_norm = nn.RMSNorm(config.hidden_size, -1, rms_norm_eps, bias=False)
        # Standard post-attention norm.
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size, -1, rms_norm_eps, bias=False
        )

        def _set_tp():
            def _set(layer, hint):
                layer.weight.attrs["shard_strategy"] = hint

            hd = config.head_dim
            q = self.self_attn.num_q_heads * hd
            k = self.self_attn.num_kv_heads * hd
            v = self.self_attn.num_kv_heads * hd
            i = self.mlp.intermediate_size
            _set(self.self_attn.q_proj, tp.ShardSingleDim("_shard_q", dim=0))
            _set(self.self_attn.k_proj, tp.ShardSingleDim("_shard_k", dim=0))
            _set(self.self_attn.v_proj, tp.ShardSingleDim("_shard_v", dim=0))
            _set(self.self_attn.o_proj, tp.ShardSingleDim("_shard_o", dim=1))
            _set(
                self.mlp.gate_up_proj,
                tp.ShardSingleDim("_shard_mlp_up", segs=[i, i], dim=0),
            )
            _set(self.mlp.down_proj, tp.ShardSingleDim("_shard_mlp_down", dim=1))
            del q, k, v  # silence linters

        self.tensor_parallel_shards = config.tensor_parallel_shards
        _set_tp()

    def forward(
        self,
        input_emb: Tensor,
        hidden_states: Tensor,
        paged_kv_cache: PagedKVCache,
        layer_id: int,
    ):
        # The two streams: input_emb (B, T, H) + hidden_states (B, T, H), each normed.
        emb_normed = self.input_layernorm(input_emb)
        hid_normed = self.hidden_norm(hidden_states)
        # Concat along feature dim → (B, T, 2H), feed to widened attention.
        x = op.concat([emb_normed, hid_normed], dim=-1)
        attn_out = self.self_attn(x, paged_kv_cache, layer_id)
        # Residual against hidden_states (the carrier stream).
        h = self._apply_residual(attn_out, residual=hidden_states)
        mlp_out = self.mlp(self.post_attention_layernorm(h))
        h = self._apply_residual(mlp_out, residual=h)
        return h

    def _apply_residual(self, out, residual):
        if self.tensor_parallel_shards > 1:
            return op.ccl_allreduce(out, "sum") + residual
        return out + residual


class Eagle3ForCausalLM(nn.Module):
    """EAGLE-3 draft head with multi-layer feature fusion and draft-vocab head."""

    def __init__(self, config: Eagle3Config):
        assert config.hidden_size % config.num_attention_heads == 0
        # Note: NO `embed_tokens` here — input embeddings come from the TARGET model
        # at runtime (tied via target.embed_tokens, frozen). The head only receives
        # the embedded `input_emb` tensor as a forward input.
        # Single decoder layer (EAGLE-3 default).
        self.layers = nn.ModuleList([Eagle3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        # 3H → H projection for multi-layer target hidden concat.
        self.fc = nn.Linear(
            in_features=3 * config.hidden_size,
            out_features=config.hidden_size,
            bias=config.bias,
        )
        # Final norm before lm_head.
        self.norm = nn.RMSNorm(config.hidden_size, -1, config.rms_norm_eps, bias=False)
        # Separate trainable lm_head over the draft vocab subset.
        self.lm_head = nn.Linear(config.hidden_size, config.draft_vocab_size, bias=False)

        self.num_hidden_layers = config.num_hidden_layers
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.vocab_size = config.vocab_size
        self.draft_vocab_size = config.draft_vocab_size
        self.rope_theta = config.position_embedding_base
        self.tensor_parallel_shards = config.tensor_parallel_shards
        self.dtype = "float32"

    def fuse_multi_layer_hidden(self, hidden_concat: Tensor) -> Tensor:
        """Apply fc projection to multi-layer hidden state concatenation.

        Args:
            hidden_concat: (B, T, 3H) — concat of [target_hidden_low, mid, late].
        Returns:
            (B, T, H) — projected hidden state used as the carrier through the decoder.
        """
        return self.fc(hidden_concat)

    def forward_to_last_hidden_states(
        self,
        input_emb: Tensor,
        hidden_states: Tensor,
        paged_kv_cache: PagedKVCache,
    ) -> Tensor:
        for layer_id, layer in enumerate(self.layers):
            hidden_states = layer(input_emb, hidden_states, paged_kv_cache, layer_id)
        return self.norm(hidden_states)

    def forward(
        self,
        input_emb: Tensor,
        hidden_concat: Tensor,
        paged_kv_cache: PagedKVCache,
    ) -> Tensor:
        # hidden_concat is (B, T, 3H) → fc → (B, T, H), then through decoder.
        hidden_states = self.fuse_multi_layer_hidden(hidden_concat)
        return self.forward_to_last_hidden_states(input_emb, hidden_states, paged_kv_cache)

    def to(self, dtype: Optional[str] = None):
        super().to(dtype=dtype)
        if dtype is not None:
            self.dtype = dtype

    def embed(self, input_ids: Tensor) -> Tensor:
        """Stub embed — web-llm's LLMChatPipeline init requires an `embed` PackedFunc
        but Spectra's EAGLE-3 flow never calls it (input_emb is supplied from the
        target side via spectraEagle3Prefill). Returns zeros of the right shape so
        compilation succeeds; if accidentally called the model would produce garbage,
        but that's fine because we never go through web-llm's standard prefill path."""
        seq_len = input_ids.shape[0]
        return op.zeros((seq_len, self.hidden_size), dtype=self.dtype)

    def get_logits(self, hidden_states: Tensor) -> Tensor:
        """Project hidden to draft-vocab logits (size draft_vocab_size, not full vocab)."""
        return self.lm_head(hidden_states)

    def prefill(
        self,
        input_emb: Tensor,
        hidden_concat: Tensor,
        paged_kv_cache: PagedKVCache,
    ):
        op_ext.configure()
        last_hidden = self.forward(input_emb, hidden_concat, paged_kv_cache)
        logits = self.get_logits(last_hidden)
        return logits, paged_kv_cache

    def decode(
        self,
        input_emb: Tensor,
        hidden_concat: Tensor,
        paged_kv_cache: PagedKVCache,
    ):
        op_ext.configure()
        last_hidden = self.forward(input_emb, hidden_concat, paged_kv_cache)
        logits = self.get_logits(last_hidden)
        return logits, paged_kv_cache

    def batch_prefill(
        self,
        input_emb: Tensor,
        hidden_concat: Tensor,
        paged_kv_cache: PagedKVCache,
        logit_positions: Optional[Tensor] = None,
    ):
        op_ext.configure()
        last_hidden = self.forward(input_emb, hidden_concat, paged_kv_cache)
        if logit_positions is not None:
            last_hidden = op.take(last_hidden, logit_positions, axis=1)
        logits = self.get_logits(last_hidden)
        return logits, paged_kv_cache

    def batch_decode(
        self,
        input_emb: Tensor,
        hidden_concat: Tensor,
        paged_kv_cache: PagedKVCache,
    ):
        return self.batch_prefill(input_emb, hidden_concat, paged_kv_cache)

    def create_paged_kv_cache(
        self,
        max_batch_size: tirx.Var,
        max_total_seq_len: tirx.Var,
        prefill_chunk_size: tirx.Var,
        page_size: tirx.Var,
        support_sliding_window: tirx.Var,
    ) -> PagedKVCache:
        return PagedKVCache.create_generic(
            attn_kind="mha",
            max_batch_size=max_batch_size,
            max_total_seq_len=max_total_seq_len,
            prefill_chunk_size=prefill_chunk_size,
            page_size=page_size,
            support_sliding_window=support_sliding_window,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads // self.tensor_parallel_shards,
            num_key_value_heads=self.num_key_value_heads // self.tensor_parallel_shards,
            qk_head_dim=self.head_dim,
            v_head_dim=self.head_dim,
            rope_mode=RopeMode.NORMAL,
            rope_scale=1,
            rope_theta=self.rope_theta,
            dtype=self.dtype,
        )

    def get_default_spec(self):
        H = self.hidden_size
        mod_spec = {
            "embed": {
                "input_ids": nn.spec.Tensor(["seq_len"], "int32"),
                "$": {"param_mode": "packed", "effect_mode": "none"},
            },
            "fuse_multi_layer_hidden": {
                "hidden_concat": nn.spec.Tensor(["seq_len", 3 * H], self.dtype),
                "$": {"param_mode": "packed", "effect_mode": "none"},
            },
            "prefill": {
                "input_emb": nn.spec.Tensor([1, "seq_len", H], self.dtype),
                "hidden_concat": nn.spec.Tensor([1, "seq_len", 3 * H], self.dtype),
                "paged_kv_cache": nn.spec.Object(object_type=PagedKVCache),
                "$": {"param_mode": "packed", "effect_mode": "none"},
            },
            "decode": {
                "input_emb": nn.spec.Tensor([1, 1, H], self.dtype),
                "hidden_concat": nn.spec.Tensor([1, 1, 3 * H], self.dtype),
                "paged_kv_cache": nn.spec.Object(object_type=PagedKVCache),
                "$": {"param_mode": "packed", "effect_mode": "none"},
            },
            "batch_prefill": {
                "input_emb": nn.spec.Tensor([1, "seq_len", H], self.dtype),
                "hidden_concat": nn.spec.Tensor([1, "seq_len", 3 * H], self.dtype),
                "paged_kv_cache": nn.spec.Object(object_type=PagedKVCache),
                "$": {"param_mode": "packed", "effect_mode": "none"},
            },
            "batch_decode": {
                "input_emb": nn.spec.Tensor(["batch_size", 1, H], self.dtype),
                "hidden_concat": nn.spec.Tensor(["batch_size", 1, 3 * H], self.dtype),
                "paged_kv_cache": nn.spec.Object(object_type=PagedKVCache),
                "$": {"param_mode": "packed", "effect_mode": "none"},
            },
            "create_paged_kv_cache": {
                "max_batch_size": int,
                "max_total_seq_len": int,
                "prefill_chunk_size": int,
                "page_size": int,
                "support_sliding_window": int,
                "$": {"param_mode": "none", "effect_mode": "none"},
            },
        }
        return nn.spec.ModuleSpec.from_raw(mod_spec, self)
