:orphan:

:py:mod:`quark.torch.algorithm.processor`
=========================================

.. py:module:: quark.torch.algorithm.processor


Module Contents
---------------

Classes
~~~~~~~

.. autoapisummary::

   quark.torch.algorithm.processor.BaseAlgoProcessor




.. py:class:: BaseAlgoProcessor(q_model: quark.torch.algorithm.models.base.BaseQuantModelForCausalLM, model: transformers.PreTrainedModel, quant_algo_config: Any, calib_data: torch.utils.data.DataLoader)




   Helper class that provides a standard way to create an ABC using
   inheritance.


