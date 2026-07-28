import argparse
import json
import os
from datetime import datetime

import numpy as np
import onnxruntime as ort
from scipy.special import softmax
from tqdm import tqdm


def deserialize_config(raw: str) -> dict:
    """
    Accepts JSON String: '{"foo":1,"bar":true}'
    Returns dict with typed values.
    """
    cfg = {}
    if not raw:
        return cfg
    raw = raw.strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
        return {}
    except json.JSONDecodeError:
        return {}


def main():
    start_exe_time = datetime.now().replace(second=0, microsecond=0)

    parser = argparse.ArgumentParser(description="Test the quality of an ONNX ConvNeXt model")
    parser.add_argument("--ep", type=str, help="EP to use. Options: CPU, QNN, OV, RYZEN, RTX", default="CPU")
    parser.add_argument("--model", type=str, help="Path to the ONNX model file")
    parser.add_argument("--input_order", type=str, help="Input order for the model", default="NHWC")
    parser.add_argument("--ep_config", type=str, help="Json string of EP config", default="")
    parser.add_argument(
        "--test_data_dir",
        type=str,
        help="Directory containing test_inputs.npy and test_labels.npy",
        default="../datasets/convnext",
    )
    parser.add_argument("--workspace_dir", type=str, help="Workspace dir for regression JSON output", default="")
    parser.add_argument("--eval_n_samples", type=int, default=0, help="Max evaluation samples (0 = all).")

    args = parser.parse_args()
    ep_name = args.ep
    model_path = args.model
    input_order = args.input_order
    print("EP requested:", ep_name)

    transpose = True
    if input_order == "NHWC":
        transpose = False

    ep_map = {
        "CPU": "CPUExecutionProvider",
        "OV": "OpenVINOExecutionProvider",
        "RYZEN": "VitisAIExecutionProvider",
        "QNN": "QNNExecutionProvider",
        "RTX": "NvTensorRTRTXExecutionProvider",
    }
    ExecutionProvider = ep_map.get(ep_name.upper(), "CPUExecutionProvider")
    print(f"Setting {ExecutionProvider}")

    available = ort.get_available_providers()
    if ExecutionProvider not in available:
        print(f"WARNING: {ExecutionProvider} not available on this system. Available: {available}")
        print("Falling back to CPUExecutionProvider")
        ExecutionProvider = "CPUExecutionProvider"

    session_options = ort.SessionOptions()

    config = deserialize_config(args.ep_config)
    print(f"config: {config}")

    provider = (ExecutionProvider, config) if config else ExecutionProvider

    session = ort.InferenceSession(
        model_path,
        sess_options=session_options,
        providers=[provider, "CPUExecutionProvider"],
    )

    print("Available providers:", session.get_providers())
    print("Current provider:", session.get_provider_options())

    model_inputs = session.get_inputs()
    input_names = [model_inputs[i].name for i in range(len(model_inputs))]
    model_outputs = session.get_outputs()
    output_names = [model_outputs[i].name for i in range(len(model_outputs))]
    print(input_names)
    print(output_names)

    test_inputs = np.load(os.path.join(args.test_data_dir, "test_inputs.npy"))
    test_labels = np.load(os.path.join(args.test_data_dir, "test_labels.npy"))

    if args.eval_n_samples > 0:
        test_inputs = test_inputs[: args.eval_n_samples]
        test_labels = test_labels[: args.eval_n_samples]

    top1_accuracy = 0
    total_samples = test_inputs.shape[0]
    correct_predictions = 0

    batch_size = model_inputs[0].shape[0]
    input_batches = []

    # print('total inputs:', total_samples)

    for i in range(total_samples):
        if i == 0:
            input_batches.append(test_inputs[0:batch_size])
        elif i % batch_size == 0 and i + batch_size <= test_inputs.shape[0]:
            input_batches.append(test_inputs[i : i + batch_size])

    # print('total batches:', len(input_batches))

    for i in tqdm(range(len(input_batches))):
        batch = []

        for img in input_batches[i]:
            img = np.squeeze(img, axis=0)
            if not transpose:
                img = np.transpose(img, axes=[1, 2, 0])
            batch.append(img)

        onnx_result = session.run(None, {input_names[0]: np.array(batch)})[0]

        for j in range(onnx_result.shape[0]):
            prediction = softmax(np.squeeze(onnx_result[j]))
            class_id = prediction.argmax().item()
            sample_index = i * batch_size + j
            if class_id == test_labels[sample_index]:
                correct_predictions += 1

    top1_accuracy = (correct_predictions / (len(input_batches) * batch_size)) * 100
    print(f"Tested Model Top-1 Accuracy: {top1_accuracy:.5f}")

    save_regression_json(
        workspace_dir=args.workspace_dir,
        model_name="procyon_convnext",
        current={"top1": round(top1_accuracy, 5)},
        benchmark={"top1": 76.86035},
        settings={"quantization_scheme": "INT8", "quantization_algorithm": ""},
        start_exe_time=start_exe_time,
    )


def compare_result(golden, current):
    diff = "no change"
    if golden > current:
        diff = f"drops by {current - golden:.5f}"
    elif golden < current:
        diff = f"rises by {current - golden:.5f}"
    return diff


def save_regression_json(workspace_dir, model_name, current, benchmark, settings, start_exe_time):
    if not workspace_dir:
        print("workspace_dir not provided; skipping regression JSON output.")
        return

    metrics = []
    for name, value in current.items():
        golden_val = benchmark.get(name)
        if golden_val is None or value == "ERROR":
            meta = {"golden": golden_val, "difference": "ERROR"}
        else:
            meta = {"golden": golden_val, "difference": compare_result(golden_val, value)}
        metrics.append({"name": name, "value": value, "metadata": str(meta)})

    result = {
        "version": 1,
        "data": [
            {
                "experiment": {
                    "name": model_name,
                    "model": model_name.split(".")[0].title(),
                    "timestamp": str(start_exe_time),
                    "settings": settings,
                },
                "metrics": metrics,
                "metadata": {"duration": str(datetime.now().replace(second=0, microsecond=0) - start_exe_time)},
            }
        ],
    }

    root_path = f"{workspace_dir}/logs_regression_test/"
    os.makedirs(root_path, exist_ok=True)
    file_path = f"{root_path}/{model_name}.json"
    with open(file_path, "w") as json_file:
        json.dump(result, json_file)
    print(f"Saved regression JSON to: {file_path}")


if __name__ == "__main__":
    main()
