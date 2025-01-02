LM-Evaluation Harness (Offline)
====================================================

We provide a two-step flow to run LM-Evaluation Harness metrics offline.
The offline mode requires that model predictions are already generated a priori from model-of-interest, and
LM-Evaluation Harness is only being used to report evaluation scores between
these model predictions and dataset gold standard, references.

The offline mode is invoked through ``llm_eval.py --mode offline``.
Currently, only the below generation tasks are supported in offline mode.

Supported Tasks
--------------
[``gsm8k``, ``tinyGSM8k``]

Recipes
-------

-  The ``--retrieve_dataset`` retrieves the inputs and references for a particular task.
-  The ``--eval_mode`` uses the provided model-generated predictions, and evaluates LM-Eval-Harness metrics for the specified task.


Retrieve a dataset from LM-Eval-Harness
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In order to perform downstream model predictions, use ``--retrieve_dataset`` to save corresponding inputs.json and references.json.
Example with 20 samples of GSM8k:

.. code:: bash

     python llm_eval.py \
         --mode offline \
         --retrieve_dataset \
         --tasks GSM8k \
         --limit 20

LM-Evaluation-Harness on Provided Predictions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Providing the model generated predictions, run evaluation.
Note, if only a subset of a task was utilized for predictions, specify via `--limit`.
Please specify the end-of-response delimiter through `--eor`, the default is set to "<EOR>".
The `--eor` is important and allows LM-Evaluation-Harness to understand the start and end of a model prediction.
Therefore, ensure that predictions.txt has an end-of-response delimiter between each prediction.

.. code:: bash

     python llm_eval.py \
         --mode offline \
         --eval_mode \
         --predictions_path [path to predictions.txt] \
         --tasks GSM8k \
         --limit 20 \
         --eor "<EOR>"

Important Details
---------------

1. Set ``--num_fewshot`` to change the number of fewshot examples. Please not that tasks in LM-Evaluation-Harness may come with a default ``num_fewshot`` in its task config file.
For example, ``--num_fewshot`` for GSM8k is defaulted to 5 (see here). If you don't set ``--num_fewshot``, the default will remain 5.
Please explicitly set ``--num_fewshot`` if wanting to override the default values set in each task's config file.

1. If you set ``--limit`` when retrieving the dataset (inputs.json and references.json), you must set ``--limit`` when in evaluation mode as well.



.. raw:: html

   <!--
   ## License
   Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
   -->
