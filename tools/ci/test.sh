#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

[ -n "$1" ] && WKSPACE_ROOT_DIR="$1" || WKSPACE_ROOT_DIR="${SCRIPT_DIR}/../../"
[ -n "$2" ] && HUGGINGFACE_HUB_CACHE="$2" || HUGGINGFACE_HUB_CACHE="~/"
[ -n "$3" ] && HF_DATASETS_CACHE="$3" || HF_DATASETS_CACHE="~/"
[ -n "$4" ] && CUDA_VISIBLE_DEVICES="$4" || CUDA_VISIBLE_DEVICES="0"
[ -n "$5" ] && PRETRAINED_MODEL_DIR="$5" || PRETRAINED_MODEL_DIR="/group/ossmodelzoo/quark_torch/huggingface_pretrained_models/"
[ -n "$6" ] && BRANCH="$6" || BRANCH="main"

record_env() {
    log_dir=$1
    [ ! -d ${log_dir} ] && mkdir -p ${log_dir}
    hostname=$(hostname)
    gcc_version=$(gcc --version | head -n1)
    # cuda_version=$(nvcc --version | grep "Cuda compilation tools")
    quark_version=$(python -c 'import quark; print(quark.__version__)')
    torch_version=$(python -c 'import torch; print(torch.__version__)')
    echo -e "hostname: ${hostname} \ngcc_version: ${gcc_version} \nquark_version: ${quark_version} \ntorch_version: ${torch_version}" > ${log_dir}/quant_env.md
    conda env export >> ${log_dir}/quant_env.md
    pip freeze >> ${log_dir}/quant_env.md
}

# set conda
export HOME=/scratch
conda create -y -n py3.9 python=3.9
conda init
source ~/.bashrc
conda activate py3.9
pip install torch==2.3.0+rocm6.0 -f https://download.pytorch.org/whl/torch_stable.html
pip install -r ${WKSPACE_ROOT_DIR}/requirements.txt
pip install -r ${WKSPACE_ROOT_DIR}/test/requirements.txt
# install whl from xcoartifactory
base_url="https://xcoartifactory/artifactory"
search_url="/api/storage"
base_part_url="/uai-pip-local/com/amd/quark"
if echo "$BRANCH" | grep -q "release"; then
    part_url="/${BRANCH}"
else
    part_url="/main/nightly"
fi
whlname=$(curl -s "${base_url}${search_url}${base_part_url}${part_url}?lastModified" --insecure https://xcoartifactory | grep -o 'quark-.*\.zip"'| sed 's/"$//')
whl_with_url="${base_url}${base_part_url}${part_url}/${whlname}"
wget --no-check-certificate $whl_with_url
unzip $whlname
zip_name=$(echo "$whlname" | sed 's/\.zip$//')
pip install  --trusted-host xcoartifactory  ${zip_name}/*.whl

python -c 'import torch;print(torch.cuda.is_available())'
python -c 'import quark'
echo "HUGGINGFACE_HUB_CACHE in test.sh is: $HUGGINGFACE_HUB_CACHE"
echo "HF_DATASETS_CACHE in test.sh is: $HF_DATASETS_CACHE"
echo "CUDA_VISIBLE_DEVICES in test.sh is: $CUDA_VISIBLE_DEVICES"
echo "WKSPACE_ROOT_DIR in test.sh is: $WKSPACE_ROOT_DIR"
echo "PRETRAINED_MODEL_DIR in test.sh is: $PRETRAINED_MODEL_DIR"

# clear compile path
COMPILE_DIR="/scratch/.cache/torch_extensions/py39_cpu/kernel_ext"
if [ -d "$COMPILE_DIR" ]; then
    echo "clean the compile dir: ${COMPILE_DIR}"
    rm -rf ${COMPILE_DIR}/
fi

cd ${WKSPACE_ROOT_DIR}/examples/torch/language_modeling/internal_scripts/
chmod a+x run_regression_testing_export.sh
HUGGINGFACE_HUB_CACHE=$HUGGINGFACE_HUB_CACHE HF_DATASETS_CACHE=$HF_DATASETS_CACHE CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES ./run_regression_testing_export.sh $PRETRAINED_MODEL_DIR $WKSPACE_ROOT_DIR
record_env ${WKSPACE_ROOT_DIR}/logs_regression_test

# compare result
cd ${WKSPACE_ROOT_DIR}/tools/ci/
pip install -r  requirements.txt
python extract_data_from_log.py  ${WKSPACE_ROOT_DIR}/logs_regression_test   ${WKSPACE_ROOT_DIR}/logs_regression_test/result.csv
python data_cmp.py MI210_accs.csv ${WKSPACE_ROOT_DIR}/logs_regression_test/result.csv ${WKSPACE_ROOT_DIR}/logs_regression_test ${WKSPACE_ROOT_DIR}/logs_regression_test/compared_result.md
python get_export_stat_from_log.py ${WKSPACE_ROOT_DIR}/logs_regression_test ${WKSPACE_ROOT_DIR}/logs_regression_test/export_result.md

# sphinx
pip install -r ${WKSPACE_ROOT_DIR}/docs/requirements.txt
cp -r ${WKSPACE_ROOT_DIR}/logs_regression_test/* ./sphinx_reg_result/
sphinx-build -M html sphinx_reg_result ./_docs_build/
# root
if [ "$(id -u)" -eq 0 ]; then
    chown -R 95777:10115 ${WKSPACE_ROOT_DIR}/tools/ci/_docs_build/
    chmod -R 777 ${WKSPACE_ROOT_DIR}
fi
