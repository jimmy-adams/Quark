Language Model Evaluation in Quark
==================================

.. note::

   For information on accessing Quark PyTorch examples, refer to :doc:`Accessing PyTorch Examples <pytorch_examples>`.
   This example and the relevant files are available at ``/torch/language_modeling/llm_eval``.

provides comprehensive guidelines for evaluating large language models (LLMs) and multimodal models. The evaluation process supports both pre-trained (unquantized) and Quark quantized models, and evaluation metrics includes perplexity (PPL) on WikiText2, Rouge and Meteor on specified list of datasets, and accuracy on various [LLM EVAL Harness benchmark tasks](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks). This guide uses the llm_eval.py script as an example for model evaluation.

Quick Start
-----------

.. code-block:: bash

    pip install -r requirements.txt

.. note::

   Perplexity evaluation is enabled via the --ppl flag.
   Meteor and Rouge evaluation are enabled via the --rouge and --meteor flag, respectively. Need to specify --datasets flag and provide comma separated list from the following list: xsum, cnn_dm, samsum. Can specify --num_eval_data for number of eval samples.
   LLM EVAL HARNESS Task evaluation requires adding new tasks to the evaluation list.


Evaluate Pre-trained Model without Quantization
-----------------------------------------------

This example demonstrates evaluating a pretrained model without quantization on perplexity, rouge and OpenLLM tasks.

Evaluate LLMs: ppl on wikitext2, rouge on samsum and cnn_dm, and openllm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

    python llm_eval.py \
        --model hf \
        --model_args pretrained=[llm checkpoint] \
        --tasks openllm \
        --ppl \
        --rouge \
        --datasets samsum,cnn_dm \
        --num_eval_data 20 \
        --trust_remote_code \
        --batch_size 1 \
        --device cuda

Evaluate Multimodal models using multi_gpus: PPL and MMMU_VAL
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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

Evaluate Quantized Model Exported by Quark
------------------------------------------

This example demonstrates evaluating a Quark quantized model on perplexity, rouge and OpenLLM tasks.

Evaluate LLMs: ppl on wikitext2, rouge on samsum and cnn_dm, and openllm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

    python llm_eval.py \
        --model hf \
        --model_args pretrained=[llm checkpoint] \
        --model_reload \
        --import_file_format hf_format \
        --import_model_dir [quantized_model_dir] \
        --tasks openllm \
        --ppl \
        --rouge \
        --datasets samsum,cnn_dm \
        --num_eval_data 20 \
        --trust_remote_code \
        --batch_size 1 \
        --device cuda

Evaluate multimodal models using multi_gpus: ppl and mmmu_val
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
