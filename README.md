# Quark

## Introduction
Quark is a platform for neural network model optimization which aims to unify various ML frameworks and hardware.
  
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

1. [Llama2 FP8 Quantization](examples/torch/language_modeling/README.md)