:orphan:

:py:mod:`quark.torch.export.npz_export.layer_builder`
=====================================================

.. py:module:: quark.torch.export.npz_export.layer_builder


Module Contents
---------------


Functions
~~~~~~~~~

.. autoapisummary::

   quark.torch.export.npz_export.layer_builder.is_linear
   quark.torch.export.npz_export.layer_builder.is_embedding
   quark.torch.export.npz_export.layer_builder.is_layernorm
   quark.torch.export.npz_export.layer_builder.is_decoder_list
   quark.torch.export.npz_export.layer_builder.is_attention
   quark.torch.export.npz_export.layer_builder.is_mlp
   quark.torch.export.npz_export.layer_builder.get_transformer_layers
   quark.torch.export.npz_export.layer_builder.get_scaling_factor
   quark.torch.export.npz_export.layer_builder.get_activation_scaling_factor
   quark.torch.export.npz_export.layer_builder.get_weight_scaling_factor
   quark.torch.export.npz_export.layer_builder.get_kv_cache_scaling_factor
   quark.torch.export.npz_export.layer_builder.get_kv_cache_dtype
   quark.torch.export.npz_export.layer_builder.build_qkv
   quark.torch.export.npz_export.layer_builder.build_linear_config
   quark.torch.export.npz_export.layer_builder.build_attention_config
   quark.torch.export.npz_export.layer_builder.build_mlp_config
   quark.torch.export.npz_export.layer_builder.build_decoder_config



.. py:function:: is_linear(module: torch.nn.Module) -> bool

   Returns whether the module is a linear layer.


.. py:function:: is_embedding(module: torch.nn.Module) -> bool

   Returns whether the module is an embedding layer.


.. py:function:: is_layernorm(module: torch.nn.Module) -> bool

   Returns whether the module is a layernorm layer.


.. py:function:: is_decoder_list(module: torch.nn.Module) -> bool

   Returns whether the module is a decoder list.


.. py:function:: is_attention(module: torch.nn.Module) -> bool

   Returns whether the module is an attention layer.


.. py:function:: is_mlp(module: torch.nn.Module) -> bool

   Returns whether the module is an MLP layer.


.. py:function:: get_transformer_layers(model: torch.nn.Module) -> List[torch.nn.Module]

   Returns the root module of the transformer model.


.. py:function:: get_scaling_factor(quantizer) -> torch.Tensor

   Returns scaling factor from the quantizer as torch.Tensor.


.. py:function:: get_activation_scaling_factor(module: torch.nn.Module) -> torch.Tensor

   Returns the activation scaling factor.


.. py:function:: get_weight_scaling_factor(module: torch.nn.Module) -> torch.Tensor

   Returns the weight scaling factor.


.. py:function:: get_kv_cache_scaling_factor(qkv_modules: List[torch.nn.Module]) -> torch.Tensor

   Returns the kv_cache scaling factor if output quantizer is set. Else returns None by default.


.. py:function:: get_kv_cache_dtype(qkv_modules: List[torch.nn.Module]) -> str

   Returns the kv_cache dtype.

   If num_bits of output_quantizer is (4, 3) then returns FP8; if it is 8, returns int8,
   otherwise returns None.


.. py:function:: build_qkv(qkv_modules: List[torch.nn.Module], model_metadata_config, dtype: torch.dtype, ext_config: quark.torch.export.npz_export.config.DecoderLayerConfig = None) -> quark.torch.export.npz_export.config.QKVConfig

   Converts the qkv modules to the config.


.. py:function:: build_linear_config(module: torch.nn.Module, linear_type: str, dtype: torch.dtype) -> quark.torch.export.npz_export.config.LinearConfig

   Builds the linear config for the module.


.. py:function:: build_attention_config(module: torch.nn.Module, model_metadata_config, dtype: torch.dtype, ext_config: quark.torch.export.npz_export.config.DecoderLayerConfig = None) -> quark.torch.export.npz_export.config.AttentionConfig

   Builds the attention config from the module.


.. py:function:: build_mlp_config(module: torch.nn.Module, decoder_type, dtype: torch.dtype) -> quark.torch.export.npz_export.config.MLPConfig

   Builds the MLP config for the module.


.. py:function:: build_decoder_config(module: torch.nn.Module, model_metadata_config, decoder_type: str, dtype: torch.dtype) -> quark.torch.export.npz_export.config.DecoderLayerConfig

   Builds the full decoder config from the module.


