from .model_config import (
    LAYERNORM_RMS,
    ModelConfig,
)

MODEL_NAME_TO_HF_ARCH_MAP = {
    "chatglm": "ChatGLMForCausalLM",
    "gptj": "GPTJForCausalLM",
    "llama": "LlamaForCausalLM",
    "mpt": "MPTForCausalLM",
    "gemma": "GemmaForCausalLM",
}

VERSION = "0.1.0"


def convert_to_vllm_config(model_config: ModelConfig):
    """Covert to vLLM checkpoint config."""
    decoder_type = model_config.layers[0].decoder_type
    tp_size = model_config.tensor_parallel
    pp_size = model_config.pipeline_parallel
    config = {
        "producer": {
            "name": "quark",
            "version": VERSION,
        },
        "architecture":
        MODEL_NAME_TO_HF_ARCH_MAP[decoder_type],
        "dtype":
        model_config.dtype,
        "num_hidden_layers":
        len(model_config.layers) * pp_size,
        "num_attention_heads":
        model_config.num_attention_heads,
        "num_key_value_heads":
        model_config.num_kv_heads,
        "hidden_size":
        model_config.hidden_size,
        "norm_epsilon":
        model_config.layers[0].input_layernorm.eps,
        "vocab_size":
        model_config.vocab_size,
        "max_position_embeddings":
        model_config.max_position_embeddings,
        "hidden_act":
        model_config.hidden_act,
        "use_parallel_embedding":
        True,
        "embedding_sharding_dim":
        0,
        "quantization": {
            "quant_algo": None,
            "kv_cache_quant_algo": None
        },
        "mapping": {
            "world_size": tp_size * pp_size,
            "tp_size": tp_size,
            "pp_size": pp_size,
        },
        "head_size":
        model_config.layers[0].attention_head_size,
        "intermediate_size":
        model_config.layers[0].ffn_hidden_size_local * tp_size,
    }

    if model_config.quantization == "fp8":
        config["quantization"].update({"quant_algo": "FP8"})
    else:
        config["quantization"].update({
            "quant_algo": model_config.quantization,
        })

    if decoder_type == "chatglm":
        config.update({
            "position_embedding_type":
            "rope_gptj",
            "intermediate_size":
            model_config.layers[0].ffn_hidden_size_local * tp_size // 2,
            "max_position_embeddings":
            model_config.layers[0].seq_length,  # 32768
            "chatglm_version":
            model_config.layers[0].model_name.split("_")[0],
            "add_bias_linear":
            model_config.layers[0].attention.dense.bias is not None,  # False
            "add_qkv_bias":
            model_config.layers[0].attention.qkv.bias is not None,  # True
            "apply_query_key_layer_scaling":
            False,
            "apply_residual_connection_post_layernorm":
            model_config.layers[0].
            apply_residual_connection_post_layernorm,  # False
            "rmsnorm": (model_config.layers[0].input_layernorm.layernorm_type
                        == LAYERNORM_RMS),  # True
            "rope_ratio":
            model_config.layers[0].rope_ratio,
        })
    elif decoder_type == "gptj":
        config.update({
            "position_embedding_type":
            "rope_gptj",
            "rotary_dim":
            model_config.layers[0].attention.rotary_dim,
        })
    elif decoder_type == "llama":
        config.update({
            "position_embedding_type": "rope_gpt_neox",
        })
    elif decoder_type == "gemma":
        config.update({
            "position_embedding_type": "rope_gpt_neox",
        })

    if model_config.layers[0].attention.kv_cache_dtype is not None:
        config["quantization"].update({
            "kv_cache_quant_algo":
            model_config.layers[0].attention.kv_cache_dtype,
        })

    return config
