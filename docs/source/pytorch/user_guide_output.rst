
Quark for Pytorch - Output
==========================

Quark torch not only supports our own torch export format `Quark format`(Json-Pth), 
but also support exporting in popular formats requested by downstream tools, including `ONNX`, `Format for HuggingFace&vLLM (HF format)`, and `GGUF`.


Exporting
---------

.. _quark-torch-onnx-exporting:

Onnx Exporting
~~~~~~~~~~~~~~

PyTorch provides a function to export the ONNX graph at this
`link <https://pytorch.org/docs/stable/onnx_torchscript.html#torch.onnx.export>`__.
Quark supports the export of onnx graph for int4, int8, fp8 , float16 and
bfloat16 quantized models. For int4, int8, and fp8 quantization, the
quantization operators used in onnx graph are
`QuantizerLinear <https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html>`__\ \_\ `DequantizerLinear <https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html>`__
pair. For float16 and bfloat16 quantization, the quantization operators
are the cast_cast pair. Mix quantization of int4/uint4 and int8/uint8 is
not supported currently. In other words, if the model contains both
quantized nodes of uint4/int4 and uint8/int8, this function cannot be
used to export the ONNX graph
Only support weight-only and static quantization for now.

Example of Onnx Exporting
*************************

.. code:: python


   export_path = "./output_dir"
   batch_iter = iter(calib_dataloader)
   input_args = next(batch_iter)
   if args.quant_scheme in ["w_int4_per_channel_sym", "w_uint4_per_group_asym", "w_int4_per_group_sym", "w_uint4_a_bfloat16_per_group_asym"]:
       uint4_int4_flag = True
   else:
       uint4_int4_flag = False

   from quark.torch import ModelExporter
   from quark.torch.export.config.config import ExporterConfig, JsonExporterConfig
   export_config = ExporterConfig(json_export_config=JsonExporterConfig())
   exporter = ModelExporter(config=export_config, export_dir=export_path)
   exporter.export_onnx_model(model, input_args, uint4_int4_flag=uint4_int4_flag)

.. _quark--torch--HuggingFace&vLLM--exporting:

HF Format Exporting
~~~~~~~~~~~~~~~~~~~

HF format is an optional exporting format for
Quark, and the file list of this exporting format is the same as the
file list of the original HuggingFace model, with quantization
information added to these files. Taking the llama2-7b model as an
example, the exported file list and added information are as below:

+------------------------------+--------------------------------------------------------------------------+
| File name                    | Additional Quantization Information                                      |
+------------------------------+--------------------------------------------------------------------------+
| config.json                  | Quantization configurations                                              |
+------------------------------+--------------------------------------------------------------------------+
| generation_config.json       | \-                                                                       |
+------------------------------+--------------------------------------------------------------------------+
| model*.safetensors           | Quantization info (tensors of scaling factor, zero point)                |
+------------------------------+--------------------------------------------------------------------------+
| model.safetensors.index.json | Mapping information of scaling factor and zero point to Safetensors files|
+------------------------------+--------------------------------------------------------------------------+
| special_tokens_map.json      | \-                                                                       |
+------------------------------+--------------------------------------------------------------------------+
| tokenizer_config.json        | \-                                                                       |
+------------------------------+--------------------------------------------------------------------------+
| tokenizer.json               | \-                                                                       |
+------------------------------+--------------------------------------------------------------------------+

Example of HF Format Exporting
******************************

.. code:: python

   export_path = "./output_dir"
   from llm_utils.export_import_hf_model import export_hf_model
   from quark.torch.export.config.config import ExporterConfig, JsonExporterConfig, OnnxExporterConfig
   NO_MERGE_REALQ_CONFIG = JsonExporterConfig(weight_format="real_quantized",
                                              pack_method="reorder")
   export_config = ExporterConfig(json_export_config=NO_MERGE_REALQ_CONFIG, onnx_export_config=OnnxExporterConfig())
   export_hf_model(model, export_config, args.model_dir, args.output_dir, quant_config, custom_mode=args.custom_mode)

By default, ``export_hf_model`` exports models by `model.save_pretrained()` using a Quark-specific format for the checkpoint and ``quantization_config`` format in the ``config.json`` file. This format may not directly be usable by some downstream libraries (AutoAWQ, vLLM).

Until downstream libraries support Quark quantized models, one may export models so that the weight checkpoint and ``config.json`` file targets a specific downstream libraries, using ``custom_mode="awq"`` or ``custom_mode="fp8"``. Example:

.. code:: python

   # `custom_mode="awq"` would e.g. use `qzeros` instead of `weight_zero_point`, `qweight` instead of `weight` in the checkpoint.
   # Moreover, the `quantization_config` in the `config.json` file is custom, and the full quark `Config` is not serialized.
   export_hf_model(model, export_config, args.model_dir, args.output_dir, quant_config, custom_mode="awq")


HF Format Importing
~~~~~~~~~~~~~~~~~~~

Quark provides the importing function for `HF format` export files.
In other words, these files can be reloaded into Quark. After reloading, 
the weights of the quantized operators in the model are stored in the real_quantized format.

Currently, this importing function supports weight-only, static, and dynamic quantization for 
FP8 and AWQ. For other quantization methods, only weight-only and static 
quantization are supported.

Example of HF Format Importing 
******************************

.. code:: python

   from llm_utils.export_import_hf_model import export_hf_model, import_hf_model
   import_model_dir = "./output_dir"
   model = import_hf_model(model, model_info_dir=import_model_dir)

.. _quark-torch-gguf-exporting:

GGUF Exporting
~~~~~~~~~~~~~~

Currently, only support asymmetric int4 per_group weight-only
quantization, and the group_size must be 32.The models supported include
Llama2-7b, Llama2-13b, Llama2-70b, and Llama3-8b.

Example of GGUF Exporting
*************************

.. code:: python

   export_path = "./output_dir"
   from quark.torch import ModelExporter
   from quark.torch.export.config.config import ExporterConfig, JsonExporterConfig
   export_config = ExporterConfig(json_export_config=JsonExporterConfig())
   exporter = ModelExporter(config=export_config, export_dir=export_path)
   exporter.export_gguf_model(model, tokenizer_path, model_type)

After running the code above successfully, there will be a ``.gguf``
file under export_path, ``./output_dir/llama.gguf`` for example.


.. _quark--torch--Quark Format--exporting:

Quark Format Exporting
~~~~~~~~~~~~~~~~~~~~~~

Quark format is a proprietary export format for Quark, and the file list of 
this exporting format contains the quantized parameters (pth) such as weight, scale, and zero point and config.json with quantization  configuration.

Note that this model currently only supports exporting linear parts (which is sufficient for general large language modeling)
For other needs using quark export (e.g., exporting embedding layers, convolutional layers), use `Saving & Loading` below.
In fact, we are gradually migrating the `save and load` functionality to ModelExporter in `quark format`.

Example of Quark Format Exporting
*********************************

.. code:: python

   export_path = "./output_dir"
   from llm_utils.export_import_hf_model import export_hf_model
   from quark.torch.export.config.config import ExporterConfig, JsonExporterConfig, OnnxExporterConfig
   NO_MERGE_REALQ_CONFIG = JsonExporterConfig(weight_format="real_quantized",
                                              pack_method="reorder")
   export_config = ExporterConfig(json_export_config=NO_MERGE_REALQ_CONFIG, onnx_export_config=OnnxExporterConfig())
   exporter = ModelExporter(config=export_config, export_dir=args.output_dir)
   exporter.export_quark_model(model, quant_config=quant_config, custom_mode=args.custom_mode)

By default, ``ModelExporter.export_quark_model`` exports models using a Quark-specific format for the checkpoint and ``quantization_config`` format in the ``config.json`` file. 

This format may not directly be usable by some downstream libraries (vLLM) until downstream libraries support Quark quantized models. But it can be loaded and used by quark itself.

This format supports two forms of weight saving, `fake quantized` will save the high precision weight after quantization , while `real quantized` will save the weights after the real quantization. You can configure this with `weight_format`.

.. code:: python

   NO_MERGE_REALQ_CONFIG = JsonExporterConfig(weight_format="real_quantized", pack_method="reorder")
   export_config = ExporterConfig(json_export_config=NO_MERGE_REALQ_CONFIG, onnx_export_config=OnnxExporterConfig())
   exporter = ModelExporter(config=export_config, export_dir=args.output_dir)
   exporter.export_quark_model(model, quant_config=quant_config, custom_mode=args.custom_mode)


Quark Format Importing
~~~~~~~~~~~~~~~~~~~~~~

Models exported using quark format can be imported directly using quark. Models exported using quark format can be imported directly using quark. quark chooses how to load the weights based on the information in the config.

Example of Quark Format Importing 
*********************************

.. code:: python

   from quark.torch import ModelImporter
   importer = ModelImporter(model_info_dir=args.import_model_dir)
   model = importer.import_model_info(model)


Saving & Loading
----------------

Saving
~~~~~~

Save the network architecture or configurations and parameters of the quantized model.

Support both eager and fx-graph model quantization.

For eager mode quantization, the model's configurations are stored in json file, 
and parameters including weight, bias, scale, and zero_point are stored in safetensors file.

For fx_graph mode quantization, the model's network architecture and parameters are stored in pth file.

Example of Saving in Eager Mode
*******************************

.. code:: python

   from quark.torch import save_params
   save_params(model, model_type=model_type, export_dir="./save_dir")

Example of Saving in FX-graph Mode
**********************************

.. code:: python

   from quark.torch.export.api import save_params
   save_params(model,
               model_type=model_type,
               args=example_inputs,
               export_dir="./save_dir",
               quant_mode=QuantizationMode.fx_graph_mode)

Loading
~~~~~~~

Instantiate a quantized model from saved model files, which is generated 
using the above saving function. 

Support both eager and fx-graph model quantization.

Only support weight-only and static quantization for now.

Example of Loading in Eager Mode
********************************

.. code:: python

   from quark.torch import load_params
   model = load_params(model, json_path=json_path, safetensors_path=safetensors_path)

Example of Loading in FX-graph Mode
***********************************

.. code:: python

   from quark.torch.quantization.api import load_params
   model = load_params(pth_path=model_file_path, quant_mode=QuantizationMode.fx_graph_mode)

.. raw:: html

   <!-- 
   ## License
   Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
   -->
