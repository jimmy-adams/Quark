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
   quark.torch.quantization.observer.observer.UniformQuantizationObserverBase
   quark.torch.quantization.observer.observer.PerTensorMinMaxObserver
   quark.torch.quantization.observer.observer.PerChannelMinMaxObserver




.. py:class:: ObserverBase(*args, **kwargs)




   Helper class that provides a standard way to create an ABC using
   inheritance.


.. py:class:: UniformQuantizationObserverBase(*args, **kwargs)




   Helper class that provides a standard way to create an ABC using
   inheritance.


.. py:class:: PerTensorMinMaxObserver(q_params_method: Optional[quark.torch.quantization.config.qparams_method.QParamsMethod] = None, qspec: Optional[quark.torch.quantization.config.config.QuantizationSpec] = None, eps=torch.finfo(torch.float32).eps)




   Helper class that provides a standard way to create an ABC using
   inheritance.

   .. py:method:: forward(x_orig: torch.Tensor) -> torch.Tensor

      Records the running minimum and maximum of ``x``.


   .. py:method:: calculate_qparams() -> Tuple[torch.Tensor, torch.Tensor]

      Calculates the quantization parameters.


   .. py:method:: extra_repr() -> str

      Set the extra representation of the module

      To print customized extra information, you should re-implement
      this method in your own modules. Both single-line and multi-line
      strings are acceptable.


   .. py:method:: reset_min_max_vals() -> None

      Resets the min/max values.



.. py:class:: PerChannelMinMaxObserver(q_params_method: Optional[quark.torch.quantization.config.qparams_method.QParamsMethod] = None, qspec: Optional[quark.torch.quantization.config.config.QuantizationSpec] = None, eps=torch.finfo(torch.float32).eps)




   Helper class that provides a standard way to create an ABC using
   inheritance.

   .. py:method:: calculate_qparams() -> Tuple[torch.Tensor, torch.Tensor]

      Calculates the quantization parameters.


   .. py:method:: extra_repr() -> str

      Set the extra representation of the module

      To print customized extra information, you should re-implement
      this method in your own modules. Both single-line and multi-line
      strings are acceptable.


   .. py:method:: reset_min_max_vals() -> None

      Resets the min/max values.



