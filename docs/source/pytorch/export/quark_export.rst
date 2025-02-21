Exporting Quantized Models
==========================

Quark torch not only supports our own torch export format `Quark format`(Json-Pth),
but also support exporting in popular formats requested by downstream tools, including `ONNX`, `format for Hugging Face & vLLM (HF format)`, and `GGUF`.

.. toctree::
   :hidden:
   :maxdepth: 1

   ONNX format <quark_export_onnx.rst>
   Hugging Face format (safetensors) <quark_export_hf.rst>
   GGUF format <quark_export_gguf.rst>
   Quark format <quark_export_quark.rst>
   ONNX Runtime Gen AI Model Builder <quark_export_oga.rst>
