import argparse
import json
import os
from datetime import datetime

import cv2
import numpy as np
import onnxruntime as ort
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm


def deserialize_config(raw: str) -> dict:
    """
    Accepts JSON String: '{"foo":1,"bar":true}'
    Returns dict with typed values.
    """
    if not raw:
        return {}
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

    parser = argparse.ArgumentParser(description="Test the quality of an ONNX Real-ESRGAN model")
    parser.add_argument("--ep", type=str, help="EP to use. Options: CPU, OV, RYZEN, CUDA, RTX, QNN", default="CPU")
    parser.add_argument("--model", type=str, help="Path to the ONNX model file")
    parser.add_argument("--input_order", type=str, help="Input order for the model", default="NHWC")
    parser.add_argument("--ep_config", type=str, help="Json string of EP config", default="")
    parser.add_argument(
        "--test_data", type=str, help="Path to test_inputs.npy", default="../datasets/esrgan/test_inputs.npy"
    )
    parser.add_argument("--workspace_dir", type=str, help="Workspace dir for regression JSON output", default="")
    parser.add_argument("--eval_n_samples", type=int, default=0, help="Max evaluation samples (0 = all).")

    args = parser.parse_args()
    ep_name = args.ep
    model_path = args.model
    input_order = args.input_order

    print("ep_name:", ep_name)

    transpose = True
    if input_order == "NHWC":
        transpose = False

    # Map short EP names to ONNX Runtime provider strings.
    # DmlExecutionProvider (DirectML) is Windows-only and therefore omitted.
    EP_MAP = {
        "CPU": "CPUExecutionProvider",
        "OV": "OpenVINOExecutionProvider",
        "RYZEN": "VitisAIExecutionProvider",
        "CUDA": "CUDAExecutionProvider",
        "RTX": "NvTensorRTRTXExecutionProvider",
        "QNN": "QNNExecutionProvider",
    }
    if ep_name not in EP_MAP:
        raise ValueError(f"Unknown EP '{ep_name}'. Choose from: {list(EP_MAP)}")
    execution_provider = EP_MAP[ep_name]
    print(f"Setting {execution_provider}")

    # Build provider list: requested EP (with optional config) + CPU fallback.
    provider_options = deserialize_config(args.ep_config)
    print(f"provider_options: {provider_options}")
    if provider_options:
        providers = [(execution_provider, provider_options), "CPUExecutionProvider"]
    else:
        providers = [execution_provider, "CPUExecutionProvider"]

    session_options = ort.SessionOptions()
    session = ort.InferenceSession(
        model_path,
        sess_options=session_options,
        providers=providers,
    )

    print("Available providers:", session.get_providers())
    print("Current provider:", session.get_provider_options())

    model_inputs = session.get_inputs()
    input_names = [model_inputs[i].name for i in range(len(model_inputs))]
    model_outputs = session.get_outputs()
    output_names = [model_outputs[i].name for i in range(len(model_outputs))]
    print(input_names)
    print(output_names)

    test_inputs = np.load(args.test_data).astype(np.float32)

    if args.eval_n_samples > 0:
        test_inputs = test_inputs[: args.eval_n_samples]

    psnr_list = []
    ssim_list = []
    for i in tqdm(range(len(test_inputs))):
        test_input = test_inputs[i]
        hr_img = cv2.cvtColor(test_input, cv2.COLOR_BGR2RGB).astype(np.float32)
        hr_img = hr_img / 255.0
        test_input = preprocess_input(test_input, transpose)

        onnx_result = session.run(None, {input_names[0]: test_input})[0][0]
        if onnx_result.ndim == 3 and onnx_result.shape[1] == onnx_result.shape[2]:
            # transpose CHW -> HWC
            output_img = np.transpose(onnx_result, axes=[1, 2, 0])
        else:
            output_img = onnx_result
        output_img = np.clip(output_img, 0, 1)

        psnr = cv2.PSNR(hr_img, output_img)
        psnr_list.append(psnr)
        output_ssim = ssim(hr_img, output_img, data_range=output_img.max() - output_img.min(), channel_axis=2)
        ssim_list.append(output_ssim)

    avg_psnr = float(np.mean(np.array(psnr_list)))
    avg_ssim = float(np.mean(np.array(ssim_list)))
    print(f"Tested Model Average PSNR: {avg_psnr:.5f}")
    print(f"Tested Model Average SSIM: {avg_ssim:.5f}")

    save_regression_json(
        workspace_dir=args.workspace_dir,
        model_name="procyon_esrgan",
        current={"psnr": round(avg_psnr, 5), "ssim": round(avg_ssim, 5)},
        benchmark={"psnr": 76.44531, "ssim": 0.81204},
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


def preprocess_input(img, transpose):
    img = cv2.resize(img, (250, 250))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0

    if transpose:
        img = np.transpose(img, axes=[2, 0, 1])

    img = np.expand_dims(img, axis=0)
    return img


if __name__ == "__main__":
    main()
