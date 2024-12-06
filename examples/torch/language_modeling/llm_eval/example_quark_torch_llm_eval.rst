Language Model Evaluation in Quark
==================================

.. note::

   For information on accessing Quark PyTorch examples, refer to :doc:`Accessing PyTorch Examples <../pytorch_examples>`.
   This example and the relevant files are available at ``/torch/language_modeling/llm_eval``.

This topic provides examples of evaluating large language models using the Quark evaluation API. Evaluate models either by calculating perplexity (PPL) on WikiText2 or `benchmark tasks <https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks>`_. The evaluated models can be either pre-trained or quantized, and evaluation can be performed after the model is exported from Quark or during the quantization pipeline. Use the PTQ method for evaluation as an example. For QAT or pruning, employ the evaluation APIs in a similar way.

Quick Start
-----------

.. code-block:: bash

    pip install -r requirements.txt

.. note::

   Perplexity evaluation is enabled via the --ppl flag.
   Task evaluation requires adding new tasks to the evaluation list.

This example demonstrates evaluating a pretrained model without quantization on perplexity and OpenLLM tasks.

Evaluate Pre-trained Model without Quantization: PPL and openllm
----------------------------------------------------------------

.. code-block:: bash

    python llm_eval.py \
        --model hf \
        --model_args pretrained=[llm checkpoint] \
        --tasks openllm \
        --ppl \
        --trust_remote_code \
        --batch_size 1 \
        --device cuda

Evaluate Multimodal models using multi_gpus: PPL and MMMU_VAL
-------------------------------------------------------------

.. code-block:: bash

    python llm_eval.py \
        --model hf-multimodal \
        --model_args pretrained=[multimodal model checkpoint] \
        --tasks mmmu_val \
        --ppl \
        --trust_remote_code \
        --batch_size 1 \
        --multi_gpu \
        --device cuda

Evaluate Quantized Model Exported by Quark using single GPU: PPL and OpenLLM
----------------------------------------------------------------------------

.. code-block:: bash

    python llm_eval.py \
    --model hf \
    --model_args pretrained=[llm checkpoint] \
    --model_reload \
    --import_file_format hf_format \
    --import_model_dir [quantized_model_dir] \
    --tasks openllm \
    --ppl \
    --trust_remote_code \
    --batch_size 1 \
    --device cuda

Evaluate Quantized Multimodal Model Exported by Quark using multiple GPUs: PPL and MMMU_VAL
-------------------------------------------------------------------------------------------

.. code-block:: bash

    python llm_eval.py \
    --model hf-multimodal \
    --model_args pretrained=[multimodal model checkpoint] \
    --model_reload \
    --import_file_format hf_format \
    --import_model_dir [quantized_model_dir] \
    --tasks mmmu_val \
    --ppl \
    --trust_remote_code \
    --batch_size 1 \
    --multi_gpu \
    --device cuda
