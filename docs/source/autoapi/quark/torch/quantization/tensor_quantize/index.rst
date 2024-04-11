:orphan:

:py:mod:`quark.torch.quantization.tensor_quantize`
==================================================

.. py:module:: quark.torch.quantization.tensor_quantize


Module Contents
---------------

Classes
~~~~~~~

.. autoapisummary::

   quark.torch.quantization.tensor_quantize.FakeQuantizeBase
   quark.torch.quantization.tensor_quantize.FakeQuantize




.. py:class:: FakeQuantizeBase




   Base fake quantize module.

   Base fake quantize module
   Any fake quantize implementation should derive from this class.

   Concrete fake quantize module should follow the same API. In forward, they will update
   the statistics of the observed Tensor and fake quantize the input. They should also provide a
   `calculate_qparams` function that computes the quantization parameters given
   the collected statistics.



.. py:class:: FakeQuantize(quant_spec: quark.torch.quantization.config.config.QuantizationSpec)




   Base fake quantize module.

   Base fake quantize module
   Any fake quantize implementation should derive from this class.

   Concrete fake quantize module should follow the same API. In forward, they will update
   the statistics of the observed Tensor and fake quantize the input. They should also provide a
   `calculate_qparams` function that computes the quantization parameters given
   the collected statistics.


   .. py:property:: block_sizes

      Return block_sizes for quantization.

   .. py:method:: export_amax()

      Adapter for GPU export



