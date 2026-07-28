#!/bin/bash
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Procyon ONNX weekly regression driver.
#
# Mirrors run_onnx_regression_test.sh for the notebook-based weekly suite, but
# instead of executing a Jupyter notebook it invokes the vendored procyon
# quantize_*.py + run_*.py scripts under tools/ci/procyon/<model>/.
#
# Per quantization stage the driver wraps the python invocation with
# /usr/bin/time -v (peak RSS) and a poll-based du watcher (peak disk usage of
# the stage work + output directories) and emits two markers:
#
#   PROCYON_METRIC <stage> memory_gb   <value>
#   PROCYON_METRIC <stage> peak_disk_gb <value>
#
# analyze_onnx_reg_results.py picks these up alongside the accuracy metric
# printed by run_<model>.py.

apt update -y
apt install -y time

set -eo pipefail

NOTEBOOK_NAME="$1"
NOTEBOOK_PATH="$2"
PROCYON_MODEL="$3"
WORKSPACE_ROOT_DIR="$4"
PYTHON_VERSION="$5"
ONNXRUNTIME_VERSION="$6"
PYTORCH_VERSION="$7"
ACCELERATOR_VERSION="$8"
TRANSFORMERS_VERSION="$9"
PATH_OR_URL_TO_QUARK_WHEEL=${10:-"${QUARK_WHEEL_PATH_OR_URL:-}"}
FREQUENCY="${FREQUENCY:-""}"
EVAL_N_SAMPLES="${EVAL_N_SAMPLES:-""}"
CALIB_N_SAMPLES="${CALIB_N_SAMPLES:-""}"

echo "Procyon Regression Test args: $@"
echo "Procyon Regression Test FREQUENCY: ${FREQUENCY}"
echo "Procyon Regression Test EVAL_N_SAMPLES: ${EVAL_N_SAMPLES}"
echo "Procyon Regression Test CALIB_N_SAMPLES: ${CALIB_N_SAMPLES}"
echo "Procyon model: ${PROCYON_MODEL}"

LOG_DIR="${WORKSPACE_ROOT_DIR}/logs_regression_test"
mkdir -p "$LOG_DIR"

source ${WORKSPACE_ROOT_DIR}/tools/ci/utils.sh
source ${WORKSPACE_ROOT_DIR}/tools/ci/install_quark.sh ${PYTHON_VERSION} ${WORKSPACE_ROOT_DIR} ${ACCELERATOR_VERSION}
conda_env_name="quark-env"

if [ "$GITHUB_ACTIONS" = "True" ]; then
    echo "Running on GitHub Actions"
    MIN_SLEEP=10
    MAX_SLEEP=600
    RANDOM_SLEEP=$(( ( RANDOM % (MAX_SLEEP - MIN_SLEEP + 1) ) + MIN_SLEEP ))
    echo "Sleeping for $RANDOM_SLEEP seconds..."
    sleep "$RANDOM_SLEEP"
    echo "Awake!"
else
    echo "Not running on GitHub Actions"
fi

set_conda ${PYTHON_VERSION} ${conda_env_name} ${WORKSPACE_ROOT_DIR} ${ONNXRUNTIME_VERSION} ${PYTORCH_VERSION} ${ACCELERATOR_VERSION} ${TRANSFORMERS_VERSION} "activate"
install_quark

verify_quark_basic_import
verify_quark_import_with_kernel_build

LOG_FILE="${LOG_DIR}/${NOTEBOOK_NAME}.log"

# ---------------------------------------------------------------------------
# Path resolution from the existing workflow env vars (LOCAL_MODEL_CACHE /
# LOCAL_DATA_CACHE are exported by docker_run_with_gpu in the weekly
# workflow, mirroring the ResNet50 ryzen_ai tutorial pattern).
# ---------------------------------------------------------------------------
MODEL_DIR="${LOCAL_MODEL_CACHE:-/group/amdneuralopt}/huggingface/pretrained_models/procyon2_models"

case "${PROCYON_MODEL}" in
    sam2)
        CALIB_DIR="${LOCAL_DATA_CACHE:-/group/amdneuralopt/datasets}/procyon_dataset/calibration_dataset/sam2"
        TEST_DIR="${LOCAL_DATA_CACHE:-/group/amdneuralopt/datasets}/procyon_dataset/test_dataset/sam2.1"
        # Decoder calibration needs the bounding boxes npy that the upstream
        # procyon script reads from a hard-coded relative path.
        export PROCYON_SAM2_BOXES_NPY="${TEST_DIR}/test_bbs.npy"
        ;;
    *)
        CALIB_DIR="${LOCAL_DATA_CACHE:-/group/amdneuralopt/datasets}/procyon_dataset/calibration_dataset/${PROCYON_MODEL}"
        TEST_DIR="${LOCAL_DATA_CACHE:-/group/amdneuralopt/datasets}/procyon_dataset/test_dataset/${PROCYON_MODEL}"
        ;;
esac

CALIB_SIZE="${PROCYON_CALIB_SIZE:-200}"
if [[ -n "${CALIB_N_SAMPLES}" ]]; then
    CALIB_SIZE="${CALIB_N_SAMPLES}"
fi

echo "MODEL_DIR=${MODEL_DIR}"
echo "CALIB_DIR=${CALIB_DIR}"
echo "TEST_DIR=${TEST_DIR}"
echo "Log is: ${LOG_FILE}"

cd "${WORKSPACE_ROOT_DIR}/tools/ci/procyon/${PROCYON_MODEL}"
pip install -r requirements.txt 2>&1 | tee -a "${LOG_FILE}"

# ---------------------------------------------------------------------------
# Resource-metric helpers
# ---------------------------------------------------------------------------
# start_disk_watcher <watch_dir> <peak_kb_outfile>
# Polls `du -sk` every 5s and writes the running max into peak_kb_outfile.
# Returns the watcher PID so the caller can kill it after the wrapped command
# finishes.
# ---------------------------------------------------------------------------
start_disk_watcher() {
    local watch_dir="$1"
    local out_file="$2"
    mkdir -p "${watch_dir}"
    echo 0 > "${out_file}"
    (
        while true; do
            local cur_kb
            cur_kb=$(du -sk "${watch_dir}" 2>/dev/null | awk '{print $1}')
            cur_kb=${cur_kb:-0}
            local prev_kb
            prev_kb=$(cat "${out_file}" 2>/dev/null || echo 0)
            if [ "${cur_kb}" -gt "${prev_kb}" ]; then
                echo "${cur_kb}" > "${out_file}"
            fi
            sleep 5
        done
    ) >/dev/null 2>&1 &
    echo $!
}

# emit_stage_metrics <stage> <time_log> <peak_kb_file>
emit_stage_metrics() {
    local stage="$1"
    local time_log="$2"
    local peak_kb_file="$3"

    local mem_kb
    mem_kb=$(grep "Maximum resident set size" "${time_log}" 2>/dev/null | tail -1 | awk '{print $NF}')
    mem_kb=${mem_kb:-0}
    awk "BEGIN{printf \"PROCYON_METRIC ${stage} memory_gb %.5f\\n\", ${mem_kb}/1024/1024}" \
        | tee -a "${LOG_FILE}"

    local peak_kb
    peak_kb=$(cat "${peak_kb_file}" 2>/dev/null || echo 0)
    awk "BEGIN{printf \"PROCYON_METRIC ${stage} peak_disk_gb %.5f\\n\", ${peak_kb}/1024/1024}" \
        | tee -a "${LOG_FILE}"
}

# run_quantize_stage <stage> <watch_dir> <python> <args...>
# Runs the quantize step under /usr/bin/time -v with a peak-disk watcher
# attached to <watch_dir>, then emits PROCYON_METRIC markers for the stage.
run_quantize_stage() {
    local stage="$1"; shift
    local watch_dir="$1"; shift

    local time_log="${LOG_DIR}/${NOTEBOOK_NAME}_${stage}_time.txt"
    local peak_kb_file="${LOG_DIR}/${NOTEBOOK_NAME}_${stage}_peak_kb.txt"

    local watcher_pid
    watcher_pid=$(start_disk_watcher "${watch_dir}" "${peak_kb_file}")

    set +e
    /usr/bin/time -v -o "${time_log}" "$@" 2>&1 | tee -a "${LOG_FILE}"
    local rc=${PIPESTATUS[0]}
    set -e

    pkill -P "${watcher_pid}" 2>/dev/null || true
    kill "${watcher_pid}" 2>/dev/null || true
    wait "${watcher_pid}" 2>/dev/null || true

    emit_stage_metrics "${stage}" "${time_log}" "${peak_kb_file}"

    if [ "${rc}" -ne 0 ]; then
        echo "Quantize stage ${stage} exited with rc=${rc}" | tee -a "${LOG_FILE}"
        exit "${rc}"
    fi
}

# ---------------------------------------------------------------------------
# Per-model dispatch
# ---------------------------------------------------------------------------
mkdir -p output

EVAL_EXTRA_ARGS=()
if [[ -n "${EVAL_N_SAMPLES}" ]]; then
    EVAL_EXTRA_ARGS+=("--eval_n_samples" "${EVAL_N_SAMPLES}")
fi

start=$(date +%s)

case "${PROCYON_MODEL}" in
    detr)
        run_quantize_stage detr_resnet50 tmp_quantize_detr \
            python quantize_detr.py \
                --input_model  "${MODEL_DIR}/detr_resnet50_fp32.onnx" \
                --output_model output/detr_resnet50_quant.onnx \
                --calib_data   "${CALIB_DIR}" \
                --calib_size   "${CALIB_SIZE}" \
                --work_dir     tmp_quantize_detr
        python run_detr.py \
            --ep CPU \
            --model         output/detr_resnet50_quant.onnx \
            --test_data_dir "${TEST_DIR}" \
            --workspace_dir "${WORKSPACE_ROOT_DIR}" \
            "${EVAL_EXTRA_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
        ;;

    convnext)
        run_quantize_stage convnext output \
            python quantize_convnext.py \
                --input_model  "${MODEL_DIR}/convnext_fp32.onnx" \
                --output_model output/convnext_quant.onnx \
                --calib_data   "${CALIB_DIR}" \
                --calib_size   "${CALIB_SIZE}"
        python run_convnext.py \
            --ep CPU \
            --model         output/convnext_quant.onnx \
            --test_data_dir "${TEST_DIR}" \
            --workspace_dir "${WORKSPACE_ROOT_DIR}" \
            "${EVAL_EXTRA_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
        ;;

    esrgan)
        run_quantize_stage esrgan output \
            python quantize_esrgan.py \
                --input_model  "${MODEL_DIR}/esrgan_fp32.onnx" \
                --output_model output/esrgan_quant.onnx \
                --calib_data   "${CALIB_DIR}" \
                --calib_size   "${CALIB_SIZE}"
        python run_esrgan.py \
            --ep CPU \
            --model     output/esrgan_quant.onnx \
            --test_data "${TEST_DIR}/test_inputs.npy" \
            --workspace_dir "${WORKSPACE_ROOT_DIR}" \
            "${EVAL_EXTRA_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
        ;;

    sam2)
        run_quantize_stage sam2_image_encoder output \
            python quantize_sam2_encoder.py \
                --input_model  "${MODEL_DIR}/sam2_image_encoder_fp32.onnx" \
                --output_model output/sam2_image_encoder_quant.onnx \
                --calib_data   "${CALIB_DIR}" \
                --calib_size   "${CALIB_SIZE}"
        run_quantize_stage sam2_image_decoder output \
            python quantize_sam2_decoder.py \
                --input_model   "${MODEL_DIR}/sam2_image_decoder_fp32.onnx" \
                --encoder_model "${MODEL_DIR}/sam2_image_encoder_fp32.onnx" \
                --output_model  output/sam2_image_decoder_quant.onnx \
                --calib_data    "${CALIB_DIR}" \
                --calib_size    "${CALIB_SIZE}"
        # --all-nhwc: encoder is quantized with ConvertNCHWToNHWC=True so the
        # downstream decoder I/O is NHWC.
        python run_sam2.py \
            --ep CPU --all-nhwc \
            --encoder_model output/sam2_image_encoder_quant.onnx \
            --decoder_model output/sam2_image_decoder_quant.onnx \
            --test_data_dir "${TEST_DIR}" \
            --workspace_dir "${WORKSPACE_ROOT_DIR}" \
            "${EVAL_EXTRA_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
        ;;

    blip)
        # --transpose: the encoder model expects CHW input; default HWC layout
        # would mismatch (ORT: "Got: 3 Expected: 384" on the H/W dim).
        run_quantize_stage blip_image_encoder output \
            python quantize_blip_encoder.py \
                --input_model  "${MODEL_DIR}/blip_image_encoder_fp32.onnx" \
                --output_model output/blip_image_encoder_quant.onnx \
                --calib_data   "${CALIB_DIR}" \
                --calib_size   "${CALIB_SIZE}" \
                --transpose
        run_quantize_stage blip_text_decoder output \
            python quantize_blip_decoder.py \
                --input_model   "${MODEL_DIR}/blip_text_decoder_fp32.onnx" \
                --encoder_model "${MODEL_DIR}/blip_image_encoder_fp32.onnx" \
                --output_model  output/blip_text_decoder_quant.onnx \
                --calib_data    "${CALIB_DIR}" \
                --calib_size    "${CALIB_SIZE}"
        python run_blip.py \
            --ep CPU \
            --encoder_model output/blip_image_encoder_quant.onnx \
            --decoder_model output/blip_text_decoder_quant.onnx \
            --test_data_dir "${TEST_DIR}" \
            --workspace_dir "${WORKSPACE_ROOT_DIR}" \
            "${EVAL_EXTRA_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
        ;;

    *)
        echo "Unknown PROCYON_MODEL: ${PROCYON_MODEL}" | tee -a "${LOG_FILE}"
        exit 2
        ;;
esac

end=$(date +%s)
elapsed=$((end - start))
echo "Timestamp: $end" | tee -a "${LOG_FILE}"
date -ud "@$elapsed" "+Time elapsed: %H:%M:%S" | tee -a "${LOG_FILE}"

echo "Procyon test finished."
