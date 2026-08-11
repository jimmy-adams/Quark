#!/usr/bin/env python3
# Derive an EAGLE-3 draft-model config (single-layer LlamaForCausalLMEagle3) from a
# target model's Hugging Face config.json, so the example can train a draft for any
# base model without a hand-written per-model JSON.
#
# The draft is a 1-layer Llama-style decoder whose width/heads/vocab must match the
# target; those dimensions are copied straight from the target config. Run inside the
# ROCm image, e.g.:
#   python3 scripts/make_draft_config.py --target /models/Qwen3-8B --out outputs/draft_config.json
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, help="target model dir or its config.json")
    ap.add_argument("--out", required=True, help="where to write the draft config JSON")
    ap.add_argument(
        "--draft-vocab-size", type=int, default=0, help="0 (default) -> full vocab (vLLM-loadable, no d2t/t2d mapping)"
    )
    args = ap.parse_args()

    cfg_path = args.target
    if os.path.isdir(cfg_path):
        cfg_path = os.path.join(cfg_path, "config.json")
    with open(cfg_path) as f:
        c = json.load(f)
    # Multimodal / wrapped configs keep the LM dims under "text_config".
    c = c.get("text_config", c)

    hidden = c["hidden_size"]
    n_heads = c["num_attention_heads"]
    head_dim = c.get("head_dim") or (hidden // n_heads)
    vocab = c["vocab_size"]

    draft = {
        "architectures": ["LlamaForCausalLMEagle3"],
        "model_type": "llama",
        "num_hidden_layers": 1,  # EAGLE-3 draft is a single decoder layer
        "hidden_size": hidden,
        "intermediate_size": c.get("intermediate_size", 4 * hidden),
        "num_attention_heads": n_heads,
        "num_key_value_heads": c.get("num_key_value_heads", n_heads),
        "head_dim": head_dim,
        "hidden_act": c.get("hidden_act", "silu"),
        "attention_bias": c.get("attention_bias", False),
        "attention_dropout": 0.0,
        "rms_norm_eps": c.get("rms_norm_eps", 1e-6),
        "rope_theta": c.get("rope_theta", 10000.0),
        "rope_scaling": c.get("rope_scaling"),
        "max_position_embeddings": c.get("max_position_embeddings", 4096),
        "initializer_range": c.get("initializer_range", 0.02),
        "bos_token_id": c.get("bos_token_id"),
        "eos_token_id": c.get("eos_token_id"),
        "tie_word_embeddings": False,
        "torch_dtype": c.get("torch_dtype", "bfloat16"),
        "use_cache": True,
        "vocab_size": vocab,
        "draft_vocab_size": args.draft_vocab_size or vocab,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(draft, f, indent=2)
    print(
        f"wrote draft config (1L, hidden={hidden}, heads={n_heads}, kv={draft['num_key_value_heads']}, "
        f"vocab={vocab}) -> {args.out}"
    )


if __name__ == "__main__":
    main()
