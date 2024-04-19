:py:mod:`quark.torch.quantization.api`
======================================

.. py:module:: quark.torch.quantization.api

.. autoapi-nested-parse::

   Quark Quantization API for PyTorch.



Module Contents
---------------

Classes
~~~~~~~

.. autoapisummary::

   quark.torch.quantization.api.AMDTorchQuantizer




.. py:class:: AMDTorchQuantizer(config: quark.torch.quantization.config.config.Config)


   Provides an API for quantizing deep learning models using PyTorch. This class handles the
   configuration and processing of the model for quantization based on user-defined parameters.

   :param config: Configuration object containing settings for quantization.
   :type config: Config

   .. note::

      It is essential to ensure that the 'config' provided has all necessary quantization parameters defined.
      This class assumes that the model is compatible with the quantization settings specified in 'config'.

   .. py:method:: quantize_model(model: torch.nn.Module, dataloader: Union[torch.utils.data.DataLoader[torch.Tensor], torch.utils.data.DataLoader[List[Dict[str, torch.Tensor]]], torch.utils.data.DataLoader[Dict[str, torch.Tensor]]]) -> torch.nn.Module

      This function aims to quantize the given PyTorch model to optimize its performance and reduce its size. This function accepts a model and a torch dataloader.
      The dataloader is used to provide data necessary for calibration during the quantization process.
      Depending on the type of data provided (either tensors directly or structured as lists or dictionaries of tensors), the function will adapt
      the quantization approach accordingly.

      :param model: The PyTorch model to be quantized. This model should be already trained and ready for quantization.
      :type model: nn.Module
      :param dataloader: The DataLoader providing data that the quantization process will use for calibration. This can be a simple DataLoader returning
                         tensors, or a more complex structure returning either a list of dictionaries or a dictionary of tensors.
      :type dataloader: Union[DataLoader[torch.Tensor], DataLoader[List[Dict[str, torch.Tensor]]], DataLoader[Dict[str, torch.Tensor]]]

      :returns: The quantized version of the input model. This model is now optimized for inference with reduced size and potentially improved
                performance on targeted devices.
      :rtype: nn.Module

      **Examples**:

          .. code-block:: python

              quantized_model = self.quantize_model(model, dataloader)

      .. note::

         It's important that the model and dataloader are compatible in terms of the data they expect and produce. Misalignment in data handling
         between the model and the dataloader can lead to errors during the quantization process.



