# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.

from pathlib import Path

import onnx

import ryzenai_onnx_utils.preprocess


def finalize() -> list[str]:
    return [
        "gemma3_vision.preprocessing.pad_matmulnbits",
        "phi3_5.scan_dpu_subgraph",
    ]


def optimize(
    input_model_path: Path,
    output_model_path: Path,
    save_as_external: bool,
    size_threshold: int,
    external_data_extension: str,
) -> None:
    model = onnx.load_model(input_model_path, load_external_data=True)

    tmp_model = output_model_path.parent / "tmp_optimize.onnx"

    symbolic_model = ryzenai_onnx_utils.preprocess.infer_symbolic_shapes(model)
    onnx.save_model(
        symbolic_model,
        tmp_model,
        save_as_external_data=save_as_external,
        location=f"{output_model_path.stem}.{external_data_extension}",
        size_threshold=size_threshold,
    )

    onnx.save_model(
        onnx.load_model(tmp_model),
        output_model_path,
        save_as_external_data=save_as_external,
        location=f"{output_model_path.stem}.{external_data_extension}",
        size_threshold=size_threshold,
    )

    tmp_model.unlink(missing_ok=True)
    tmp_model.with_suffix(f".{external_data_extension}").unlink(missing_ok=True)
