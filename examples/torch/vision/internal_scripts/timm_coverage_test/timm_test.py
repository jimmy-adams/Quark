#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import argparse
import torch
import torch.optim
import torch.fx
from PIL import Image
import timm  # version 1.0.7
from quark.torch import ModelQuantizer
from quark.torch.quantization.config.config import QuantizationSpec, QuantizationConfig, Config
from quark.torch.quantization.config.type import Dtype, QSchemeType, ScaleType, RoundType, QuantizationMode
from quark.torch.quantization.observer.observer import PerTensorMinMaxObserver
# from torch._export import capture_pre_autograd_graph
from quark.shares.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument('--gpus', type=str, default='0', help='gpu ids to be used for training, seperated by commas')
parser.add_argument('--model', type=str, default='caformer_b36', help='timm model name')
args, _ = parser.parse_known_args()


def main():
    print('Used arguments:', args)
    device_ids = None if args.gpus == "" else [int(i) for i in args.gpus.split(",")]
    device = f"cuda:{device_ids[0]}" if device_ids is not None and len(device_ids) > 0 else "cpu"
    if device_ids is None:
        device = 'cpu'

    # -------- init config -----
    INT8_PER_TENSOR_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                            qscheme=QSchemeType.per_tensor,
                                            observer_cls=PerTensorMinMaxObserver,
                                            symmetric=True,
                                            scale_type=ScaleType.float,
                                            round_method=RoundType.half_even,
                                            is_dynamic=False)
    quant_config = QuantizationConfig(input_tensors=INT8_PER_TENSOR_SPEC,
                                      output_tensors=INT8_PER_TENSOR_SPEC,
                                      weight=INT8_PER_TENSOR_SPEC,
                                      bias=INT8_PER_TENSOR_SPEC)
    quant_config = Config(global_quant_config=quant_config, quant_mode=QuantizationMode.fx_graph_mode)
    quantizer = ModelQuantizer(quant_config)

    # timm test
    img = Image.new('RGB', (224, 224))
    model_name = args.model
    torch.cuda.empty_cache()
    print("====== start to test model:\t" + model_name, "============================")
    model = timm.models.create_model(model_name, pretrained=False)
    data_config = timm.data.resolve_model_data_config(model)
    transforms = timm.data.create_transform(**data_config, is_training=False)
    input_sample = transforms(img).unsqueeze(0)
    input_sample = input_sample.to(device)
    model = model.to(device).eval()
    output = model(input_sample)

    can_quant = False
    try:
        # graph_model = capture_pre_autograd_graph(model.eval(), (input_sample, ))
        graph_model = torch.export.export_for_training(model.eval(), (input_sample, )).module()
        logger.info("Get graph module successfully." + model_name)
        graph_out = graph_model(input_sample)
        if torch.allclose(output, graph_out, atol=1e-5):
            can_quant = True
            output = None
            torch.cuda.empty_cache()
    except Exception as e:
        graph_model = None
        logger.exception(f"Pytorch internal (capture graph) error: {str(model_name)}")

    if can_quant is True:
        try:
            quantized_model = quantizer.quantize_model(graph_model, [input_sample])
            quantized_model(input_sample)
            logger.info(f"model: {str(model_name)} quant successfully")
        except Exception as e:
            quantized_model = None
            logger.exception(f"Quark model {str(model_name)} quant error: {str(e)}")
    else:
        logger.info("FP32 model {} diff with  fx.graph, so skip quantization.".format(model_name))




if __name__ == '__main__':
    main()
