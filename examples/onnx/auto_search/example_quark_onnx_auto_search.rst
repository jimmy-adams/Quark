.. Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.

.. raw:: html

   <!-- omit in toc -->

Auto-Search for General Yolov8 ONNX Quantization
================================================

This folder contains an example of Auto search for quantizing a yolov8 model based on the ONNX quantizer of Quark. The example has the following parts:

-  `Pip requirements <#pip-requirements>`__
-  `Prepare model <#prepare-model>`__
-  `Prepare data <#prepare-data>`__
-  `Quantization with auto_search <#quantization-with-auto_search>`__

Pip requirements
----------------

Install the necessary python packages:

::

   python -m pip install -r requirements.txt

Prepare model
-------------

To download the YOLOv8 model from Ultralytics, run the following commands:

.. code-block:: python

   # We use yolov8n for this demo. Feel free to change to other YOLO models
   model = YOLO("yolov8n.pt")
   model.export(format="onnx")

Prepare data
------------

COCO 2017 — commonly known simply as “COCO” — contains 5,000 validation images.
Organize your data folder as follows:

.. code-block::

   -  val_data
         -  sample_1.jpg
         -  sample_2.jpg
         -  …

we use this dataset as evaluation dataset and calibration dataset at the same time.


Quantization Search
-------------------

Similar usage as quantization with auto-search, you can easily start auto_search_pro in one minute.
To start the auto-search_pro, run the following Python script:

.. code-block:: bash

   python auto_search_pro_model.py --input_model_path yolov8n.onnx --dataset_path val_data

Notes:

1. Directory Setup:

Before starting the auto-search process, make sure to create and clean the `output_dir`` and `temp_dir`. These directories should be empty at the start.

2. Configuration Simplicity:

Unlike the auto-search API, we don't need separate configurations for auto-search and base quantization. Instead, we set all the necessary parameters directly within the auto-search configuration's search_space. This simplifies the process, but it also means we must include every required parameter in the search_space.

3. Search Space Parameter Types:

The parameters in the search_space must be of the following types: `string`, `int`, `float`, `bool`, or `dict/list` containing these types. Please ensure all parameters conform to this requirement before starting the auto-search.

4. Parameter Naming:

The parameter names in the search_space should match the expected names (e.g., `weight_params`, `algorithms`, `num_iterations`, `learning_rate`, etc.). Double-check for typos or incorrect spellings before beginning the search. While we can revise them during the auto-search process, it's better to ensure accuracy upfront.

5. `Grid`` Sampler and Discrete Parameters:

If using the `Grid` sampler algorithm, all parameters in the search_space need to be defined as lists. This is because the `Grid` algorithm requires discrete values to build the search space. Without this, the search space will not be parsed correctly.

6. `Grid` Sampler Execution Limitations:

When using the `Grid` sampler, be aware that all discrete parameter combinations will be executed. As a result, avoid creating a very large search space, as it will significantly increase computation time.

7. Limitations of `Grid` Sampler:

With the `Grid` sampler, the search process cannot be saved or resumed, and the visualization functionality will not work. Please keep this in mind during your workflow planning.

8. Search Space Size:

The example provided uses a small search space to run the entire auto-search process. You can adjust the parameters based on your experience, but be mindful of the impact a larger search space might have on computational resources.

9. Output and Logs:

After running the auto-search, you should check the `output_dir` for the following: the quantized models, logs detailing the searched configurations and evaluation metrics etc.


License
-------

Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
SPDX-License-Identifier: MIT
