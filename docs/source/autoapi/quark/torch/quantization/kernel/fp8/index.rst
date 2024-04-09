:orphan:

:py:mod:`quark.torch.quantization.kernel.fp8`
=============================================

.. py:module:: quark.torch.quantization.kernel.fp8


Module Contents
---------------

Classes
~~~~~~~

.. autoapisummary::

   quark.torch.quantization.kernel.fp8.OFP8




.. py:class:: OFP8


   https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1

   .. py:method:: quantize(tensor: torch.Tensor, to_dtype='e4m3', debug=False) -> torch.Tensor
      :classmethod:

      only supports e4m3 currently
      does not support e5m2 yet


   .. py:method:: dequantize(tensor: torch.Tensor, scale=None, to_dtype=torch.float) -> torch.Tensor
      :classmethod:

      fp8 -> fp32 r bf16 or fp16
      currently only support e4m3 as input



