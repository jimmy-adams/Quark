#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

[ -n "$1" ] && WKSPACE_ROOT_DIR="$1" || WKSPACE_ROOT_DIR="/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/"
[ -n "$2" ] && HUGGINGFACE_HUB_CACHE="$2" || HUGGINGFACE_HUB_CACHE="~/"
[ -n "$3" ] && HF_DATASETS_CACHE="$3" || HF_DATASETS_CACHE="~/"
[ -n "$4" ] && CUDA_VISIBLE_DEVICES="$4" || CUDA_VISIBLE_DEVICES="0"
[ -n "$5" ] && PRETRAINED_MODEL_DIR="$5" || PRETRAINED_MODEL_DIR="/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/"

# set conda
export HOME=/scratch
conda create -y -n py3.9 python=3.9
conda init
source ~/.bashrc
conda activate py3.9
pip install torch==2.3.0+rocm6.0 -f https://download.pytorch.org/whl/torch_stable.html
pip install -r ${WKSPACE_ROOT_DIR}/requirements.txt
pip install -r ${WKSPACE_ROOT_DIR}/test/requirements.txt
url="https://xcoartifactory/artifactory/uai-pip-local/com/amd/quark/main/nightly/"
# install whl from xcoartifactory
# whlname=$(curl -s "$url" --insecure https://xcoartifactory | grep -o 'quark-.*"' | sed 's/"$//')
# whlname_newestdate=$(echo "$whlname" | grep -o 'dev[^+]*'| awk -F'dev' '{print $2}' | sort -r | head -n 1)
# whlname=$(echo "$whlname" | grep -m 1 -o "quark-.*${whlname_newestdate}.*\.whl")
# whl_with_url="${url}${whlname}"
# pip install --trusted-host xcoartifactory $whl_with_url
# download .gz from xcoartifactory then install whl
whlname=$(curl -s "$url" --insecure https://xcoartifactory | grep -o 'quark-.*\.gz"'| sed 's/"$//')
whlname_newestdate=$(echo "$whlname" | grep -o 'dev[^+]*'| awk -F'dev' '{print $2}' | sort -r | head -n 1)
whlname=$(echo "$whlname" | grep -m 1 -o "quark-.*${whlname_newestdate}.*\.gz")
whl_with_url="${url}${whlname}"
wget --no-check-certificate $whl_with_url
tar -zxvf $whl_with_url
tar_name=$(echo "$whl_with_url" | sed 's/\.tar\.gz$//')
pip install  --trusted-host xcoartifactory  ${tar_name}/*.whl

python -c 'import torch;print(torch.cuda.is_available())'
python -c 'import quark'
echo "HUGGINGFACE_HUB_CACHE in test.sh is: $HUGGINGFACE_HUB_CACHE"
echo "HF_DATASETS_CACHE in test.sh is: $HF_DATASETS_CACHE"
echo "CUDA_VISIBLE_DEVICES in test.sh is: $CUDA_VISIBLE_DEVICES"
echo "WKSPACE_ROOT_DIR in test.sh is: $WKSPACE_ROOT_DIR"
echo "PRETRAINED_MODEL_DIR in test.sh is: $PRETRAINED_MODEL_DIR"


cd ${WKSPACE_ROOT_DIR}/examples/torch/language_modeling/internal_scripts/
chmod a+x run_regression_testing.sh
HUGGINGFACE_HUB_CACHE=$HUGGINGFACE_HUB_CACHE HF_DATASETS_CACHE=$HF_DATASETS_CACHE CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES ./run_regression_testing.sh $PRETRAINED_MODEL_DIR $WKSPACE_ROOT_DIR

# generate sum result
cd ${WKSPACE_ROOT_DIR}/logs_regression_test
cp ${WKSPACE_ROOT_DIR}/tools/ci/sum.py ./
python sum.py
rm sum.py
# backup logs
cp -r ${WKSPACE_ROOT_DIR}/logs_regression_test /scratch/yuzho/logs_bak/$(date +"%y%m%d_%H%M%S")_logs_regression_test
# sphinx
pip install -r ${WKSPACE_ROOT_DIR}/docs/requirements.txt
cd ${WKSPACE_ROOT_DIR}/tools/ci/
cp -r ${WKSPACE_ROOT_DIR}/logs_regression_test/* ./sphinx_reg_result/
sphinx-build -M html sphinx_reg_result ./_docs_build/
# root
chmod -R 777 /scratch/yuzho/logs_bak
chmod -R 777 ${WKSPACE_ROOT_DIR}
