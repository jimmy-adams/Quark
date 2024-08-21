#!/bin/bash

set -x

# conda create -yn quark-onnx-py3.9 python==3.9 && conda activate quark-onnx-py3.9 && cd ../../..  && python -m pip install -r requirements.txt && python setup.py install && cd -
# conda create -yn quark-onnx-py3.9 python==3.9 && conda activate quark-onnx-py3.9
# conda create -yn quark-onnx-py3.9 python==3.9
# conda init
# conda activate quark-onnx-py3.9
#
# cd ../../..
# python setup.py install
# pip list
# cd -
# conda env list
# conda deactivate
# conda remove -n quark-onnx-py3.9 --all -y
MAX_EXECUTION_TIME=$((3600 * 3))

onnx_example_scripts=("test_image_classification.sh" "test_accuracy_improvement_cle.sh" "test_accuracy_improvement_adaround.sh" "test_accuracy_improvement_adaquant.sh" "test_accuracy_improvement_mixed_precision.sh")

for script in "${onnx_example_scripts[@]}"; do
    echo "Starting $script ..."

    if ! timeout $MAX_EXECUTION_TIME ./$script; then
        echo "Execution of $script failed due to timeout. Please investigate the issue."
    else
        echo "$script ran successfully."
    fi

    echo "--------------------------------------"
done
