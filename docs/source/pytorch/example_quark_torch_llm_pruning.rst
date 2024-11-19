Language Model Pruning Using Quark
==================================

This document provides examples of pruning the language models(OPT, Llama…) using Quark.


Table of Contents
=================

.. contents::
  :local:
  :depth: 1

Supported Models
----------------


+---------------------------------------+------------+--------------+-------------------+-----------------------------+----------------------------+
| Model Name                            | Model Size | Pruning Rate | Pruned Model Size | Before Pruning PPL On Wiki2 | After Pruning PPL On Wiki2 |
+=======================================+============+==============+===================+=============================+============================+
| mistralai/Mixtral-8x7B-Instruct-v0.1  | 46.7B      | 9.4838%      | 42.2B             | 4.1370                      | 5.1195                     |
+---------------------------------------+------------+--------------+-------------------+-----------------------------+----------------------------+
| CohereForAI/c4ai-command-r-08-2024    | 32.3B      | 7.4025%      | 29.9B             | 4.5081                      | 6.3794                     |
+---------------------------------------+------------+--------------+-------------------+-----------------------------+----------------------------+
| Qwen/Qwen2.5-14B-Instruct             | 14.8B      | 7.0284%      | 13.7B             | 5.6986                      | 7.5994                     |
+---------------------------------------+------------+--------------+-------------------+-----------------------------+----------------------------+
| meta-llama/Meta-Llama-3-8B            | 8.0B       | 6.8945%      | 7.5B              | 6.1382                      | 8.0755                     |
+---------------------------------------+------------+--------------+-------------------+-----------------------------+----------------------------+
| meta-llama/Llama-2-7b-hf              | 6.7B       | 6.7224%      | 6.2B              | 5.4721                      | 6.2462                     |
+---------------------------------------+------------+--------------+-------------------+-----------------------------+----------------------------+
| facebook/opt-6.7b                     | 6.7B       | 7.5651%      | 6.2B              | 10.8602                     | 11.8958                    |
+---------------------------------------+------------+--------------+-------------------+-----------------------------+----------------------------+
| THUDM/chatglm3-6b                     | 6.2B       | 7.7590%      | 5.6B              | 29.9560                     | 36.0010                    |
+---------------------------------------+------------+--------------+-------------------+-----------------------------+----------------------------+
| microsoft/Phi-3.5-mini-instruct       | 3.8B       | 5.9274%      | 3.6B              | 6.1959                      | 7.8074                     |
+---------------------------------------+------------+--------------+-------------------+-----------------------------+----------------------------+

.. note::
   - Experiments for all models using 128 samples of pile val dataset as a calibration dataset. 
   - More calibration samples are used and higher pruning results are obtained.


How to get the example code and script
--------------------------------------

Users can get the example code after downloading and unzipping ``quark_amd.zip`` (referring to :doc:`Installation Guide <install>`).
The example folder is in quark_amd.zip.

   Directory Structure of the ZIP File:

   ::

         + quark_amd.zip
            + examples
               + torch
                  + language_modeling
                     + llm_pruning
                        + main.py               <--- Main function of example
                     + llm_utils
                        + data_preparation.py
                        + model_preparation.py
                        + evaluation.py

.. raw:: html

   <!--
   ## License
   Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
   -->
