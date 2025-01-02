# DLRM Model Quantization Using Quark

This document provides examples of quantizing and exporting the DLRM models using Quark. Please refer to [DLRM](https://github.com/mlcommons/inference/tree/master/recommendation/dlrm_v2/pytorch) for more details about the model.

## Preparation

Run the prepare_env.sh to prepare the environment at first

```bash
bash prepare_env.sh
```

For DLRM model, refer to the [README.md](https://github.com/mlcommons/inference/blob/master/recommendation/dlrm_v2/pytorch/README.md) to download the model weights and datasets for calibration. The model weights have multiple files, you need to pack them in a single pt file. Please run the script to get the single pt file

```python3
python utils/dumpy_torch_model.py \
    --model_path=/path/to/model_dir \
    --dataset=/path/to/data/Criteo1TBMultiHotPreprocessed
```

## Quantization & Export Scripts

Run the python script as follows

```python3
# The compressed quantized model
python quark_dlrm.py \
    --max-batchsize=64000 \
    --model-path=/path/to/dlrm-multihot-pytorch.pt \
    --int8-model-dir /dir/to/dlrm_quark \
    --int8-model-name DLRM_INT
    --dataset-path=/path/to/data/Criteo1TBMultiHotPreprocessed \
    --use-int8 \
    --calibration \
    --compressed

# The QDQ model
python quark_dlrm.py \
    --max-batchsize=64000 \
    --model-path=/path/to/dlrm-multihot-pytorch.pt \
    --int8-model-dir /dir/to/dlrm_quark \
    --int8-model-name DLRM_INT
    --dataset-path=/path/to/data/Criteo1TBMultiHotPreprocessed \
    --use-int8 \
    --calibration
```

## Evaluation

Quark currently uses Area Under the Curve(AUC) as the evaluation metric of dlrm for accuracy loss before and after quantization.The specific AUC algorithm can be referenced [roc_auc_score](https://scikit-learn.org/dev/modules/generated/sklearn.metrics.roc_auc_score.html).

Run the python script as follows to calculate the AUC(Area Under Curve) for the quantized model

```python3
# evaluate the compressed quantized model
python quark_dlrm_eva.py \
    --max-batchsize=64000 \
    --model-path=/path/to/dlrm-multihot-pytorch.pt \
    --int8-model-dir /dir/to/dlrm_quark \
    --int8-model-name DLRM_INT
    --dataset-path=/path/to/data/Criteo1TBMultiHotPreprocessed \
    --use-int8 \
    --calibration \
    --compressed

# evaluate the QDQ model
python quark_dlrm_eva.py \
    --max-batchsize=64000 \
    --model-path=/path/to/dlrm-multihot-pytorch.pt \
    --int8-model-dir /dir/to/dlrm_quark \
    --int8-model-name DLRM_INT
    --dataset-path=/path/to/data/Criteo1TBMultiHotPreprocessed \
    --use-int8 \
    --calibration
```

The quantization evaluation results are conducted in pseudo-quantization mode, which may slightly differ from the actual quantized inference accuracy. These results are provided for reference only.

### Evaluation scores

<table>
  <tr>
   <td><strong>Benchmark</strong>
   </td>
   <td><strong>dlrm </strong>
   </td>
   <td><strong>dlrm-embeddingbag-uint4-weight-int8(this model)</strong>
   </td>
  </tr>
  <tr>
   <td>AUC-MultihotCriteo
   </td>
   <td>0.8031
   </td>
   <td>0.8027
   </td>
  </tr>
</table>

<!--
## License
Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT
-->
