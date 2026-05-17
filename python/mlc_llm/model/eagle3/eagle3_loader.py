"""Maps AngelSlim/SpecForge EAGLE-3 checkpoint keys → mlc-llm's Eagle3 parameter names.

Source checkpoint format (e.g. `AngelSlim/Qwen3-1.7B_eagle3/pytorch_model.bin`):
    midlayer.self_attn.{q,k,v,o}_proj.weight
    midlayer.mlp.{gate,up,down}_proj.weight
    midlayer.{hidden_norm, input_layernorm, post_attention_layernorm}.weight
    norm.weight
    fc.weight                       (H, 3H)
    lm_head.weight                  (draft_vocab_size, H)
    d2t                             int64[draft_vocab_size]   — non-parameter buffer
    t2d                             bool[vocab_size]          — non-parameter buffer

Maps to mlc-llm Eagle3 parameter names:
    layers.0.self_attn.{q,k,v,o}_proj.weight
    layers.0.mlp.gate_up_proj.weight   (fusion of gate_proj + up_proj along dim 0)
    layers.0.mlp.down_proj.weight
    layers.0.{hidden_norm, input_layernorm, post_attention_layernorm}.weight
    norm.weight
    fc.weight
    lm_head.weight

d2t / t2d buffers are NOT parameters in mlc-llm — they'll be carried separately
in JSON metadata and consumed by the runtime / TypeScript SpecController.
"""

import functools

import numpy as np

from mlc_llm.loader import ExternMapping
from mlc_llm.quantization import Quantization

from .eagle3_model import Eagle3Config, Eagle3ForCausalLM


def huggingface(model_config: Eagle3Config, quantization: Quantization) -> ExternMapping:
    """Map AngelSlim/SpecForge EAGLE-3 HF pytorch_model.bin keys → mlc-llm parameters."""
    model = Eagle3ForCausalLM(model_config)
    if quantization is not None:
        model.to(quantization.model_dtype)
    _, _named_params, _ = model.export_tvm(
        spec=model.get_default_spec(),
        allow_extern=True,
    )
    named_parameters = dict(_named_params)

    mapping = ExternMapping()

    # ---- midlayer.* → layers.0.* ----
    # (1) Attention projections: 1:1 mapping per q/k/v/o (no fusion).
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        mlc_name = f"layers.0.self_attn.{proj}.weight"
        hf_name = f"midlayer.self_attn.{proj}.weight"
        assert mlc_name in named_parameters, f"missing param {mlc_name}"
        mlc_param = named_parameters[mlc_name]
        mapping.add_mapping(
            mlc_name,
            [hf_name],
            functools.partial(lambda x, dtype: x.astype(dtype), dtype=mlc_param.dtype),
        )

    # (2) MLP: HF has separate gate_proj + up_proj; mlc-llm's LlamaFFN fuses them
    #     into gate_up_proj (concat along dim 0).
    mlc_gateup = "layers.0.mlp.gate_up_proj.weight"
    mlc_param = named_parameters[mlc_gateup]
    mapping.add_mapping(
        mlc_gateup,
        ["midlayer.mlp.gate_proj.weight", "midlayer.mlp.up_proj.weight"],
        functools.partial(
            lambda gate, up, dtype: np.concatenate([gate, up], axis=0).astype(dtype),
            dtype=mlc_param.dtype,
        ),
    )

    # (3) down_proj: 1:1.
    mlc_name = "layers.0.mlp.down_proj.weight"
    mlc_param = named_parameters[mlc_name]
    mapping.add_mapping(
        mlc_name,
        ["midlayer.mlp.down_proj.weight"],
        functools.partial(lambda x, dtype: x.astype(dtype), dtype=mlc_param.dtype),
    )

    # (4) RMSNorms inside the decoder layer.
    for norm in ("hidden_norm", "input_layernorm", "post_attention_layernorm"):
        mlc_name = f"layers.0.{norm}.weight"
        hf_name = f"midlayer.{norm}.weight"
        mlc_param = named_parameters[mlc_name]
        mapping.add_mapping(
            mlc_name,
            [hf_name],
            functools.partial(lambda x, dtype: x.astype(dtype), dtype=mlc_param.dtype),
        )

    # ---- top-level: fc, norm, lm_head ----
    for top in ("fc.weight", "norm.weight", "lm_head.weight"):
        mlc_name = top
        mlc_param = named_parameters[mlc_name]
        mapping.add_mapping(
            mlc_name,
            [top],
            functools.partial(lambda x, dtype: x.astype(dtype), dtype=mlc_param.dtype),
        )

    # ---- d2t / t2d are not parameters in the model graph; they're metadata. ----
    # The compiled wasm doesn't need them; they're consumed JS-side after the
    # head produces draft-vocab logits. Mark as unused so the loader doesn't
    # complain about leftover keys in the source checkpoint.
    mapping.add_unused("d2t")
    mapping.add_unused("t2d")

    # Catch-all for any param the loop above missed.
    for mlc_name, mlc_param in named_parameters.items():
        if mlc_name not in mapping.param_map:
            raise RuntimeError(
                f"Unmapped MLC parameter: {mlc_name} (shape {mlc_param.shape}). "
                "Add an explicit mapping above."
            )
    return mapping
