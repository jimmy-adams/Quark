:orphan:

:py:mod:`quark.torch.quantization.observer.observer`
====================================================

.. py:module:: quark.torch.quantization.observer.observer


Module Contents
---------------

Classes
~~~~~~~

.. autoapisummary::

   quark.torch.quantization.observer.observer.ObserverBase
   quark.torch.quantization.observer.observer.PlaceholderObserver
   quark.torch.quantization.observer.observer.UniformScalingObserver
   quark.torch.quantization.observer.observer.PerTensorMinMaxObserver
   quark.torch.quantization.observer.observer.PerChannelMinMaxObserver




.. py:class:: ObserverBase(qspec: quark.torch.quantization.config.config.QuantizationSpec)




   Helper class that provides a standard way to create an ABC using
   inheritance.


.. py:class:: PlaceholderObserver(qspec: quark.torch.quantization.config.config.QuantizationSpec)




   Observer only passes its configuration to the quantized module's ``.from_float()``.

   Does not have any calculation.

   Only can be used for quantization to float16 and bfloat16 which doesn't require determining
   ranges.

   .. py:method:: extra_repr() -> str

      Set the extra representation of the module

      To print customized extra information, you should re-implement
      this method in your own modules. Both single-line and multi-line
      strings are acceptable.



.. py:class:: UniformScalingObserver(qspec: quark.torch.quantization.config.config.QuantizationSpec, eps: float = torch.finfo(torch.float32).eps)




   Observer for uniform scaling quantizer. For example 'int uniform quantizer' or 'fp8 uniform scaling'.


   .. py:method:: calculate_qparams(min_val: torch.Tensor, max_val: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]

      Calculates the quantization parameters.



.. py:class:: PerTensorMinMaxObserver(qspec: quark.torch.quantization.config.config.QuantizationSpec)




   Observer for uniform scaling quantizer. For example 'int uniform quantizer' or 'fp8 uniform scaling'.


   .. py:method:: forward(x_orig: torch.Tensor) -> torch.Tensor

      Records the running minimum and maximum of ``x``.


   .. py:method:: extra_repr() -> str

      Set the extra representation of the module

      To print customized extra information, you should re-implement
      this method in your own modules. Both single-line and multi-line
      strings are acceptable.


   .. py:method:: reset_min_max_vals() -> None

      Resets the min/max values.



.. py:class:: PerChannelMinMaxObserver(qspec: quark.torch.quantization.config.config.QuantizationSpec, eps: float = torch.finfo(torch.float32).eps)




   Observer for uniform scaling quantizer. For example 'int uniform quantizer' or 'fp8 uniform scaling'.


   .. py:method:: extra_repr() -> str

      Set the extra representation of the module

      To print customized extra information, you should re-implement
      this method in your own modules. Both single-line and multi-line
      strings are acceptable.


   .. py:method:: reset_min_max_vals() -> None

      Resets the min/max values.



