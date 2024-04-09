:orphan:

:py:mod:`quark.torch.export.npz_export.config`
==============================================

.. py:module:: quark.torch.export.npz_export.config


Module Contents
---------------

Classes
~~~~~~~

.. autoapisummary::

   quark.torch.export.npz_export.config.BaseConfig
   quark.torch.export.npz_export.config.EmbeddingConfig
   quark.torch.export.npz_export.config.LayernormConfig
   quark.torch.export.npz_export.config.LinearConfig
   quark.torch.export.npz_export.config.QKVConfig
   quark.torch.export.npz_export.config.AttentionConfig
   quark.torch.export.npz_export.config.MLPConfig
   quark.torch.export.npz_export.config.DecoderLayerConfig
   quark.torch.export.npz_export.config.ModelConfig




.. py:class:: BaseConfig


   Base class for all configurations.

   .. py:property:: hidden_size

      Returns the hidden size based on the first layer if available.


.. py:class:: EmbeddingConfig




   The embedding layer config.

   .. py:property:: local_vocab_size

      Infers the vocab_size from the embedding layer weights shape.


.. py:class:: LayernormConfig




   The layernorm layer config.


.. py:class:: LinearConfig




   The linear layer config.


.. py:class:: QKVConfig




   The QKV layer config.

   .. py:property:: weight

      The generated linear layer weight.

      The Q, K, V weights are concat together.

   .. py:property:: bias

      The generated linear layer bias.

      The Q, K, V bias are concat together.

   .. py:property:: activation_scaling_factor

      Returns the merged activation_scaling_factor across Q, K and V.

      The max of the Q, K, V activation scaling factors is returned.

   .. py:property:: weights_scaling_factor

      Returns the merged weights_scaling_factor across Q, K and V.

      If the quantization is FP8, the max of the Q, K, V weight scaling factors is returned.
      If the quanitzation is INT8_SQ, the concat value is returned.


.. py:class:: AttentionConfig




   The attention layer config.


.. py:class:: MLPConfig




   The MLP layer config.


.. py:class:: DecoderLayerConfig




   The decoder layer config.

   .. py:property:: hidden_size

      Returns the hidden size of the transformer model.


.. py:class:: ModelConfig




   The full LLM model config.

   .. py:property:: vocab_size_padded

      Returns the padded vocab_size of the model rounds to the tensor_parallel.

   .. py:property:: hidden_size

      Returns the hidden_size of the model.

   .. py:property:: max_position_embeddings

      Returns the max_position_embedding of the model.

   .. py:property:: num_attention_heads

      Returns the num_attention_heads of the model.

   .. py:property:: num_kv_heads

      Returns the num_key_value_heads of the model.

   .. py:property:: hidden_act

      Returns the hidden_act of the model.


