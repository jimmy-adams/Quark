# Quark

## Introduction
Quark is a deep learning model quantization toolkit for quantizing models from PyTorch, ONNX and other frameworks. It provides easy-to-use APIs for quantization and more advanced features than native frameworks, in support for multiple HW backends. 

## Installation

Installation with Anaconda is suggested.

### Step 1: Install dependencies
    pip install -r requirements.txt

### Step 2: Install the main component
For user NOT change the code frequently, install with commands:

    python setup.py install

For user WILL change the code frequently, install with commands:

    python setup.py develop

### Verify the installation
If the following command line does not report error, the installation is done.

    python -c "import quark"

## Examples

### Quark Pytorch

1. [Language Model Quantization & Export](examples/torch/language_modeling/README.md)
