import argparse
import json
import os
from datetime import datetime

import cv2
import dotsi
import fiftyone as fo
import numpy as np
import onnxruntime as ort
import torch
from torch import nn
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

    parser = argparse.ArgumentParser(description="Test the quality of an ONNX DETR model")
    parser.add_argument("--ep", type=str, help="EP to use. Options: CPU, QNN, OV, RYZEN, RTX", default="CPU")
    parser.add_argument("--model", type=str, help="Path to the ONNX model file")
    parser.add_argument("--input_order", type=str, help="Input order for the model", default="NHWC")
    parser.add_argument("--ep_config", type=str, help="Json string of EP config", default="")
    parser.add_argument(
        "--test_data_dir",
        type=str,
        help="Directory containing test_inputs.npy, test_target_sizes.npy, test_detections.npy, and coco.91.txt",
        default="../datasets/detr",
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
    test_input_sizes = np.load(os.path.join(args.test_data_dir, "test_target_sizes.npy"))
    test_detections = np.load(os.path.join(args.test_data_dir, "test_detections.npy"), allow_pickle=True)

    if args.eval_n_samples > 0:
        test_inputs = test_inputs[: args.eval_n_samples]
        test_input_sizes = test_input_sizes[: args.eval_n_samples]
        test_detections = test_detections[: args.eval_n_samples]

    samples = []
    class_names = read_class_names(os.path.join(args.test_data_dir, "coco.91.txt"))

    for i in tqdm(range(len(test_detections))):
        sample = fo.Sample(filepath=str(i))

        example_input = test_inputs[i]
        processed_input = preprocess_input(np.array(example_input), transpose)
        processed_input = np.expand_dims(processed_input, axis=0)
        target_sizes = test_input_sizes[i]
        h, w = target_sizes[0]

        onnx_result = session.run(None, {input_names[0]: processed_input})
        results = process_torch_outputs(onnx_result, target_sizes)

        labels = results["labels"]
        scores = results["scores"]
        boxes = results["boxes"]

        # Convert detections to FiftyOne format
        detections = []
        for label, score, box in zip(labels, scores, boxes, strict=False):
            # Convert to [top-left-x, top-left-y, width, height]
            # in relative coordinates in [0, 1] x [0, 1]
            x1, y1, x2, y2 = box
            rel_box = [x1 / w, y1 / h, (x2 - x1) / w, (y2 - y1) / h]

            detections.append(fo.Detection(label=class_names[label.item()], bounding_box=rel_box, confidence=score))

        sample["predictions"] = fo.Detections(detections=detections)

        temp_detections = test_detections[i]
        boxes = temp_detections["boxes"]
        labels = temp_detections["labels"]
        # Convert detections to FiftyOne format

        detections = []
        for j in range(len(labels)):
            label = labels[j]
            bounding_box = boxes[j]
            detections.append(fo.Detection(label=label, bounding_box=bounding_box))

        # Store detections in a field name of your choice
        sample["ground_truth"] = fo.Detections(detections=detections)
        samples.append(sample)

    # print(fo.list_datasets())
    new_dataset = fo.Dataset("dataset-detr")
    new_dataset.add_samples(samples)

    results = new_dataset.evaluate_detections(
        "predictions",
        gt_field="ground_truth",
        eval_key="eval",
        compute_mAP=True,
    )

    map_value = float(results.mAP())
    print(f"Tested model Mean Average Precision (mAP): {map_value:.5f}")

    save_regression_json(
        workspace_dir=args.workspace_dir,
        model_name="procyon_detr",
        current={"map": round(map_value, 5)},
        benchmark={"map": 0.23882},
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


def process_torch_outputs(result, target_sizes, threshold=0.75):
    modified_result = dotsi.Dict({"logits": torch.Tensor(result[0]), "pred_boxes": torch.Tensor(result[1])})
    # convert outputs (bounding boxes and class logits) to COCO API
    # let's only keep detections with score > 0.75
    out_logits, out_bbox = modified_result.logits, modified_result.pred_boxes
    prob = nn.functional.softmax(out_logits, -1)
    scores, labels = prob[..., :-1].max(-1)
    center_x, center_y, width, height = out_bbox.unbind(-1)

    boxes = torch.stack(
        # top left x, top left y, bottom right x, bottom right y
        [(center_x - 0.5 * width), (center_y - 0.5 * height), (center_x + 0.5 * width), (center_y + 0.5 * height)],
        dim=-1,
    )

    # Convert from relative [0, 1] to absolute [0, height] coordinates
    if target_sizes is not None:
        if isinstance(target_sizes, list):
            img_h = torch.Tensor([i[0] for i in target_sizes])
            img_w = torch.Tensor([i[1] for i in target_sizes])
        else:
            img_h, img_w = torch.Tensor(target_sizes).unbind(1)

        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1).to(boxes.device)
        boxes = boxes * scale_fct[:, None, :]

    results = []
    for s, lbl, b in zip(scores, labels, boxes, strict=False):
        score = s[s > threshold]
        label = lbl[s > threshold]
        box = b[s > threshold]
        results.append({"scores": score, "labels": label, "boxes": box})

    results = results[0]
    return results


def read_class_names(class_file_name):
    """loads class name from a file"""
    names = {}
    with open(class_file_name) as data:
        for ID, name in enumerate(data):
            names[ID] = name.strip("\n")
    return names


def preprocess_input(img, transpose):
    img = cv2.resize(img, (800, 800))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mean_vec = np.array([0.485, 0.456, 0.406])
    stddev_vec = np.array([0.229, 0.224, 0.225])

    if transpose:
        img = np.transpose(img, axes=[2, 0, 1])
        norm_img_data = np.zeros(img.shape).astype("float32")
        for i in range(img.shape[0]):
            # for each pixel in each channel, divide the value by 255 to get value between[0, 1] and then normalize
            norm_img_data[i, :, :] = (img[i, :, :] / 255 - mean_vec[i]) / stddev_vec[i]
    else:
        norm_img_data = np.zeros(img.shape).astype("float32")
        # If transpose is False, keep the image in HWC format
        for i in range(img.shape[2]):
            # for each pixel in each channel, divide the value by 255 to get value between[0, 1] and then normalize
            norm_img_data[:, :, i] = (img[:, :, i] / 255 - mean_vec[i]) / stddev_vec[i]

    return norm_img_data


if __name__ == "__main__":
    # print(fo.list_datasets())
    main()
