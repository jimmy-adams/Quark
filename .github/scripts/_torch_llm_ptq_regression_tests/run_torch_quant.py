#!/usr/bin/env python3
import os
import runpy
import sys

from customized_cfg import register_from_params


def main():
    params_str = " ".join(sys.argv[1:])
    if "skip_quantization" in params_str:
        print("[INFO] Skipping quantization registration because --skip_quantization is specified")
    else:
        try:
            register_from_params(params_str)
            print(f"[INFO] Successfully registered scheme using params: {params_str}")
        except Exception as e:
            print(f"[ERROR] Failed to register scheme: {e}")
            exit(1)

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))

    quantize_script = os.path.join(
        repo_root,
        "examples/torch/language_modeling/llm_ptq/quantize_quark.py",
    )

    runpy.run_path(quantize_script, run_name="__main__")


if __name__ == "__main__":
    main()
