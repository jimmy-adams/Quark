# Quark for PyTorch

The Quark-PyTorch aims to provide developers with a flexible, efficient, and easy-to-use toolkit for quantizing deep learning models from PyTorch. The current quantization method is based on PyTorch in-place operation replacement.

## Installation

#### Install from source code

1. Install Anaconda by following this [guide](https://www.anaconda.com/). Then create and activate a conda environment using the command below:
    ```
        conda create -n quark python=3.9
        conda activate quark
    ```

2. Install torch and torchvision for the compute platform(CUDA, ROCM, CPU...) by following this [guide](https://pytorch.org/). Version of torch >= 2.2.0.

3. Download and open repository 
    ```
    git clone https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark.git
    cd Quark
    ```

4. Install other dependencies.
    ```
        pip install -r requirements.txt
    ```

5. Install the main component.
    ```
        python setup.py install
    ```

6. Verify the installation.
If the following command line does not report error, the installation is done.

    ```
        python -c "import quark"
    ```

Note: Further installation methods can be found under [Installation Guide](../../docs/source/md_sources/install.md).

## Supported Features

| Feature Name           | Feature Value                                        |
| ---------------------- | ---------------------------------------------------- |
| Data Type              | Float16 / Bfloat16 / Int4 / Uint4 / Int8/ FP8(e4m3fn)| 
| Quant Type             | Static quant / Dynamic quant / Weight only quant     |
| Quant Scheme           | Per tensor / Per channel / Per group                 |
| Symmetric              | Symmetric / Asymmetric                               |
| Calibration method     | Maxmin                                               |
| Scale Type             | Float32                                              |
| KV-Cache Quant         | FP8 KV-Cache Quant                                   |
| In-Place Replace OP    | nn.Linear                                            |
| Pre-Quant Optimization | SmoothQuant                                          |
| Quant Algorithm        | AWQ / GPTQ                                           |
| Export Format          | ONNX / SafeTensors                                   |
| Computing platform     | ROCm / CUDA / CPU                                    |
| Operating Systems      | Windows / Linux                                      |

## Documentation

- [Examples](../../docs/source/md_sources/example.md)

## Supported Model

#### LLM Model List
| Model Family | Model Name              | Script                                                   | Benchmark                                                             | FP16    | BFP16   | FP8(+FP8_KV_CACHE) | W_UIN4(Per group)+A_BF16(+AWQ/GPTQ) | INT8    | SmoothQuant | FP8 SafeTensors Export | INT8 ONNX Export |
| ------------ | ----------------------- | -------------------------------------------------------- | --------------------------------------------------------------------- | ------- | ------- | ------------------ | ----------------------------------- | ------- | ----------- | ---------------------- | ---------------- |
| LLAMA        | meta-llama/Llama-2-*-hf | [link](../../examples/torch/language_modeling/README.md) | [link](../../examples/torch/language_modeling/models/llama/README.md) | &check; | &check; | &check;            | &check;                             | &check; | &check;     | &check;                | &check;          |
| OPT          | facebook/opt-*          | [link](../../examples/torch/language_modeling/README.md) | [link](../../examples/torch/language_modeling/models/opt/README.md)   | &check; | &check; | &check;            | &check;                             | &check; | &check;     | &times;                | &check;          |
| Qwen 1.5     | Qwen/Qwen1.5-*          | [link](../../examples/torch/language_modeling/README.md) | [link](../../examples/torch/language_modeling/models/qwen2/README.md) | &check; | &check; | &check;            | &check;                             | &check; | &check;     | &times;                | &check;          |


