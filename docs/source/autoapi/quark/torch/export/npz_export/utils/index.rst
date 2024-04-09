:orphan:

:py:mod:`quark.torch.export.npz_export.utils`
=============================================

.. py:module:: quark.torch.export.npz_export.utils


Module Contents
---------------


Functions
~~~~~~~~~

.. autoapisummary::

   quark.torch.export.npz_export.utils.get_world_size
   quark.torch.export.npz_export.utils.get_rank
   quark.torch.export.npz_export.utils.pad_embedding_lm_head



.. py:function:: get_world_size() -> int

   Safe method to get world size.


.. py:function:: get_rank() -> int

   Safe method to get local rank.


.. py:function:: pad_embedding_lm_head(model_config: quark.torch.export.npz_export.config.ModelConfig, padding_factor: int = 64)

   Pad lm_head and embedding as multiples of 64 for AWQ quantization.


