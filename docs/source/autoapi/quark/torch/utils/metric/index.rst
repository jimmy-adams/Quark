:orphan:

:py:mod:`quark.torch.utils.metric`
==================================

.. py:module:: quark.torch.utils.metric


Module Contents
---------------


Functions
~~~~~~~~~

.. autoapisummary::

   quark.torch.utils.metric.compute_mean_sqnr
   quark.torch.utils.metric.compute_mean_cosine_similarity
   quark.torch.utils.metric.compute_mean_mse
   quark.torch.utils.metric.compute_l1_loss
   quark.torch.utils.metric.compute_smooth_l1_loss
   quark.torch.utils.metric.compute_l2_loss



.. py:function:: compute_mean_sqnr(preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor

   compute signal to quantization noise ratio


.. py:function:: compute_mean_cosine_similarity(preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor

   compute cosine similarity


.. py:function:: compute_mean_mse(preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor

   compute mse error


.. py:function:: compute_l1_loss(preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor

   compute l1 loss


.. py:function:: compute_smooth_l1_loss(preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor

   compute smooth l1 loss


.. py:function:: compute_l2_loss(preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor

   compute mse error


