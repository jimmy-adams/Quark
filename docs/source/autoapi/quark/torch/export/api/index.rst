:py:mod:`quark.torch.export.api`
================================

.. py:module:: quark.torch.export.api

.. autoapi-nested-parse::

   Quark Export API for PyTorch.



Module Contents
---------------

Classes
~~~~~~~

.. autoapisummary::

   quark.torch.export.api.AMDTorchExporter




.. py:class:: AMDTorchExporter(export_dir: Union[pathlib.Path, str] = tempfile.gettempdir())


   The api for LLM quantized model exporting

   .. py:method:: export_model_config(model: torch.nn.Module, decoder_type: str, dtype: torch.dtype = torch.float16, inference_tensor_parallel: int = 0, export_tensorrt_llm_config: bool = False)

      Exports json and safetensors files and save to the export_dir.



