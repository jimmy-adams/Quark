"""
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import os
import random
import warnings

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.parallel
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import torchvision

from brevitas.export import export_onnx_qcdq
from brevitas.export import export_torch_qcdq
from brevitas.fx.brevitas_tracer import symbolic_trace
from brevitas_examples.imagenet_classification.ptq.utils import get_model_config
from brevitas_examples.imagenet_classification.ptq.utils import get_torchvision_model
from brevitas_examples.imagenet_classification.utils import generate_dataloader
from brevitas_examples.imagenet_classification.utils import SEED
from brevitas_examples.imagenet_classification.utils import validate
from brevitas_examples.imagenet_classification.ptq import ptq_evaluate

import adapter as quark_brevitas

# from . import adapter as quark_brevitas

# Ignore warnings about __torch_function__
warnings.filterwarnings("ignore")


def parse_type(v, default_type):
    if v == "None":
        return None
    else:
        return default_type(v)


model_names = sorted(
    name
    for name in torchvision.models.__dict__
    if name.islower()
    and not name.startswith("__")
    and callable(torchvision.models.__dict__[name])
    and not name.startswith("get_")
)


def main():
    parser = ptq_evaluate.parser
    args = parser.parse_args()
    dtype = getattr(torch, args.dtype)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if args.act_bit_width == 0:
        args.act_bit_width = None

    assert args.target_backend == "fx", "Only FX backend is supported for now."

    # Get model-specific configurations about input shapes and normalization
    model_config = get_model_config(args.model_name)

    # Generate calibration and validation dataloaders
    resize_shape = model_config["resize_shape"]
    center_crop_shape = model_config["center_crop_shape"]
    inception_preprocessing = model_config["inception_preprocessing"]
    calib_loader = generate_dataloader(
        args.calibration_dir,
        args.batch_size_calibration,
        args.workers,
        resize_shape,
        center_crop_shape,
        args.calibration_samples,
        inception_preprocessing,
    )
    val_loader = generate_dataloader(
        args.validation_dir,
        args.batch_size_validation,
        args.workers,
        resize_shape,
        center_crop_shape,
        inception_preprocessing=inception_preprocessing,
    )

    # Get the model from torchvision
    model = get_torchvision_model(args.model_name)
    model = model.to(dtype)

    model = symbolic_trace(model)

    # If available, use the selected GPU
    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
        cudnn.benchmark = False
    device = next(iter(model.parameters())).device

    quark_config = quark_brevitas.BrevitasImageClassificationQuantizationConfig(
        dtype=dtype,
        device=device,
        graph_eq_iterations=args.graph_eq_iterations,
        graph_eq_merge_bias=args.graph_eq_merge_bias,
        merge_bn=args.merge_bn,
        channel_splitting_ratio=args.channel_splitting_ratio,
        channel_splitting_split_input=args.channel_splitting_split_input,
        quantize_config=quark_brevitas.BrevitasGraphModeQuantizationConfig(
            scale_factor_type=args.scale_factor_type,
            bias_bit_width=args.bias_bit_width,
            weight_bit_width=args.weight_bit_width,
            weight_narrow_range=args.weight_narrow_range,
            weight_param_method=args.weight_quant_calibration_type,
            weight_quant_granularity=args.weight_quant_granularity,
            weight_quant_type=args.weight_quant_type,
            layerwise_first_last_bit_width=args.layerwise_first_last_bit_width,
            act_bit_width=args.act_bit_width,
            act_param_method=args.act_quant_calibration_type,
            act_quant_percentile=args.act_quant_percentile,
            act_quant_type=args.act_quant_type,
            quant_format=args.quant_format,
            layerwise_first_last_mantissa_bit_width=args.layerwise_first_last_mantissa_bit_width,
            layerwise_first_last_exponent_bit_width=args.layerwise_first_last_exponent_bit_width,
            weight_mantissa_bit_width=args.weight_mantissa_bit_width,
            weight_exponent_bit_width=args.weight_exponent_bit_width,
            act_mantissa_bit_width=args.act_mantissa_bit_width,
            act_exponent_bit_width=args.act_exponent_bit_width,
            act_scale_computation_type=args.act_scale_computation_type,
            uint_sym_act_for_unsigned_values=args.uint_sym_act_for_unsigned_values,
        ),
        gptq=args.gptq,
        bias_correction=args.bias_corr,
        activation_equalization=args.act_equalization is not None,
    )
    quantizer = quark_brevitas.BrevitasModelQuantizer(quark_config)

    def _calibration_callable(data):
        images, labels = data
        images = images.to(device)
        images = images.to(dtype)
        return model(images)

    model.calibration_callable = _calibration_callable

    quantizer.quantize_model(model, dataloader=calib_loader)

    # Validate the quant_model on the validation dataloader
    print("Starting validation:")
    validate(val_loader, model, stable=dtype != torch.bfloat16)

    if args.export_onnx_qcdq or args.export_torch_qcdq:
        # Generate reference input tensor to drive the export process
        model_config = get_model_config(args.model_name)
        center_crop_shape = model_config["center_crop_shape"]
        img_shape = center_crop_shape
        device, dtype = next(model.parameters()).device, next(model.parameters()).dtype
        ref_input = torch.ones(1, 3, img_shape, img_shape, device=device, dtype=dtype)

        export_name = os.path.join(args.export_dir, args.model_name)
        if args.export_onnx_qcdq:
            export_name = export_name + ".onnx"
            export_onnx_qcdq(
                model, ref_input, export_name, opset_version=args.onnx_opset_version
            )
        if args.export_torch_qcdq:
            export_name = export_name + ".pt"
            export_torch_qcdq(model, ref_input, export_name)


if __name__ == "__main__":
    main()
