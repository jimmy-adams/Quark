"""
nohup python run_sam2.1.py \
--encoder_model ../../conversion_scripts/onnx/sam2/output/sam2_encoder_ryzen/sam2_image_encoder_au8w8.onnx \
--decoder_model ../../conversion_scripts/onnx/sam2/output/sam2_decoder_ryzen/sam2_image_decoder_au8w8.onnx \
--all-nhwc > test_output_quantized_sam2.log 2>&1 &
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np
import onnxruntime as ort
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

    parser = argparse.ArgumentParser(description="Test the quality of an ONNX SAM2.1 model")
    parser.add_argument("--ep", type=str, help="EP to use. Options: CPU, QNN, OV, RYZEN, RTX, DML", default="CPU")
    parser.add_argument("--encoder_model", type=str, help="Path to the encoder ONNX model file")
    parser.add_argument("--decoder_model", type=str, help="Path to the decoder ONNX model file")
    parser.add_argument("--input_order", type=str, help="Input order for the model", default="NHWC")
    parser.add_argument(
        "--all-nhwc", action="store_true", help="Not only encoder input, but all i/o are nhwc", default=False
    )
    parser.add_argument("--ep_config", type=str, help="Json string of EP config", default="")
    parser.add_argument(
        "--test_data_dir",
        type=str,
        help="Directory containing test_inputs.npy, test_bbs.npy, test_masks.npy",
        default="../datasets/sam2.1",
    )
    parser.add_argument("--workspace_dir", type=str, help="Workspace dir for regression JSON output", default="")
    parser.add_argument("--eval_n_samples", type=int, default=0, help="Max evaluation samples (0 = all).")

    args = parser.parse_args()
    ep_name = args.ep
    encoder_model_path = args.encoder_model
    decoder_model_path = args.decoder_model
    input_order = args.input_order.upper()

    print("ep_name:", ep_name)

    nhwc_input = input_order == "NHWC"
    all_nhwc = args.all_nhwc

    ep_map = {
        "CPU": "CPUExecutionProvider",
        "OV": "OpenVINOExecutionProvider",
        "RYZEN": "VitisAIExecutionProvider",
        "QNN": "QNNExecutionProvider",
        "RTX": "NvTensorRTRTXExecutionProvider",
        "DML": "DmlExecutionProvider",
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

    image_encoder_sess = ort.InferenceSession(
        encoder_model_path, sess_options=session_options, providers=[provider, "CPUExecutionProvider"]
    )
    image_decoder_sess = ort.InferenceSession(
        decoder_model_path, sess_options=session_options, providers=[provider, "CPUExecutionProvider"]
    )

    print("Current provider:", image_encoder_sess.get_provider_options())

    encoder_model_inputs = image_encoder_sess.get_inputs()
    encoder_input_names = [encoder_model_inputs[i].name for i in range(len(encoder_model_inputs))]
    encoder_model_outputs = image_encoder_sess.get_outputs()
    encoder_output_names = [encoder_model_outputs[i].name for i in range(len(encoder_model_outputs))]
    print(encoder_input_names)
    print(encoder_output_names)

    decoder_model_inputs = image_decoder_sess.get_inputs()
    decoder_input_names = [decoder_model_inputs[i].name for i in range(len(decoder_model_inputs))]
    decoder_model_outputs = image_decoder_sess.get_outputs()
    decoder_output_names = [decoder_model_outputs[i].name for i in range(len(decoder_model_outputs))]
    print(decoder_input_names)
    print(decoder_output_names)

    test_inputs = np.load(os.path.join(args.test_data_dir, "test_inputs.npy"))
    test_bbs = np.load(os.path.join(args.test_data_dir, "test_bbs.npy"))
    test_masks = np.load(os.path.join(args.test_data_dir, "test_masks.npy"))

    if args.eval_n_samples > 0:
        test_inputs = test_inputs[: args.eval_n_samples]
        test_bbs = test_bbs[: args.eval_n_samples]
        test_masks = test_masks[: args.eval_n_samples]

    ious = []

    for i in tqdm(range(len(test_inputs))):
        input = test_inputs[i]

        if nhwc_input:
            input = np.squeeze(input, axis=0)
            input = np.transpose(input, axes=[1, 2, 0])
            input = np.expand_dims(input, axis=0)

        # Run inference
        image_embedding, high_res_features1, high_res_features2 = image_encoder_sess.run(
            None, {encoder_input_names[0]: input}
        )

        input_box = test_bbs[i]
        # print("Input box:", input_box)

        input_point = np.array([[0.0, 0.0]])
        input_label = np.array([-1])

        box_coords = input_box.reshape(2, 2)
        box_labels = np.array([2, 3])

        onnx_coord = np.concatenate([input_point, input_point, input_point, box_coords], axis=0)[None, :, :]
        onnx_label = np.concatenate([input_label, input_label, input_label, box_labels], axis=0)[None, :].astype(
            np.float32
        )

        coords = np.copy(onnx_coord)
        coords[..., 0] = coords[..., 0] / 1024
        coords[..., 1] = coords[..., 1] / 1024

        coords = coords * 1024  # unnormalize coords
        onnx_mask_input = np.zeros((1, 1, 256, 256), dtype=np.float32)
        if nhwc_input and all_nhwc:
            onnx_mask_input = np.transpose(onnx_mask_input, (0, 2, 3, 1))
        onnx_has_mask_input = np.zeros(1, dtype=np.float32)

        ort_inputs = {
            "image_embeddings": image_embedding,
            "high_res_features1": high_res_features1,
            "high_res_features2": high_res_features2,
            "point_coords": coords.astype(np.float32),
            "point_labels": onnx_label.astype(np.float32),
            "mask_input": onnx_mask_input,
            "has_mask_input": onnx_has_mask_input,
        }

        # start = time.perf_counter()
        ort_masks, ort_scores, ort_low_res_masks = image_decoder_sess.run(decoder_output_names, ort_inputs)
        # print(f"infer time: {(time.perf_counter() - start) * 1000:.2f} ms")

        if nhwc_input and all_nhwc:
            ort_masks = np.transpose(ort_masks, (0, 3, 1, 2))
            ort_low_res_masks = np.transpose(ort_low_res_masks, (0, 3, 1, 2))

        ort_masks = ort_masks > 0.0
        ort_masks = np.squeeze(ort_masks)  # .astype(np.float32)
        ort_scores = np.squeeze(ort_scores)  # .astype(np.float32)
        ort_low_res_masks = np.squeeze(ort_low_res_masks)  # .astype(np.float32)

        sorted_ind = np.argsort(ort_scores)[::-1]
        ort_masks = ort_masks[sorted_ind]
        ort_scores = ort_scores[sorted_ind]
        ort_low_res_masks = ort_low_res_masks[sorted_ind]

        ground_truth_mask = test_masks[i]
        # plt.figure(figsize=(10,10))
        # plt.imshow(ground_truth_mask)
        # plt.axis('on')
        # plt.show()

        for i, (mask, score) in enumerate(zip(ort_masks, ort_scores, strict=False)):
            # plt.figure(figsize=(10, 10))
            color = np.array([255, 255, 255])
            h, w = mask.shape[-2:]
            mask = mask.astype(np.uint8)
            mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
            # plt.imshow(mask_image)
            break

        # plt.figure(figsize=(10,10))
        # plt.imshow(mask_image)
        # plt.axis('on')
        # plt.show()

        iou = calculate_iou(mask_image, ground_truth_mask)
        # print(f"IoU: {iou}")
        ious.append(iou)

    # Calculate mean IoU across all classes
    mean_iou = float(sum(ious) / len(ious))
    print(f"Mean IoU: {mean_iou:.5f}")

    save_regression_json(
        workspace_dir=args.workspace_dir,
        model_name="procyon_sam2",
        current={"iou": round(mean_iou, 5)},
        benchmark={"iou": 0.80481},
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


def calculate_iou(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    iou = intersection / union if union > 0 else 0
    return iou


if __name__ == "__main__":
    main()
