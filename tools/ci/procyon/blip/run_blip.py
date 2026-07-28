import argparse
import collections
import json
import os
import re
import shutil
from datetime import datetime

import numpy as np
import onnxruntime as ort
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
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


class PyCocoEvaluator:
    def __init__(self) -> None:
        self.tokenizer = PTBTokenizer() if shutil.which("java") else None
        self.scorer_list = [
            (Bleu(4), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]),
            (Cider(), "CIDEr"),
        ]
        self.evaluation_report = {}

    def _fallback_tokenize(self, references):
        tokenized_references = {}
        for sample_id, captions in references.items():
            tokenized_references[sample_id] = []
            for caption_entry in captions:
                normalized = re.sub(r"[^a-z0-9]+", " ", caption_entry["caption"].lower()).strip()
                tokenized_references[sample_id].append(normalized)
        return tokenized_references

    def evaluate(self, golden_reference, candidate_reference):
        if self.tokenizer is not None:
            golden_reference = self.tokenizer.tokenize(golden_reference)
            candidate_reference = self.tokenizer.tokenize(candidate_reference)
        else:
            print("WARNING: java not found; using a basic tokenizer fallback for BLEU/CIDEr scoring.")
            golden_reference = self._fallback_tokenize(golden_reference)
            candidate_reference = self._fallback_tokenize(candidate_reference)

        for scorer, method in self.scorer_list:
            # print("tokenized golden_reference:", golden_reference)
            # print("tokenized candidate_reference:", candidate_reference)
            score, scores = scorer.compute_score(golden_reference, candidate_reference)
            if isinstance(method, list):
                for sc, scs, m in zip(score, scores, method, strict=False):
                    self.evaluation_report[m] = format(sc, ".5f")
            else:
                self.evaluation_report[method] = format(score, ".5f")


def main():
    start_exe_time = datetime.now().replace(second=0, microsecond=0)

    parser = argparse.ArgumentParser(description="Test the quality of an ONNX BLIP model")
    parser.add_argument("--ep", type=str, help="EP to use. Options: CPU, QNN, OV, RYZEN, RTX", default="CPU")
    parser.add_argument("--encoder_model", type=str, help="Path to the encoder ONNX model file")
    parser.add_argument("--decoder_model", type=str, help="Path to the decoder ONNX model file")
    parser.add_argument("--input_order", type=str, help="Input order for the model", default="NCHW")
    parser.add_argument("--ep_config", type=str, help="Json string of EP config", default="")
    parser.add_argument(
        "--test_data_dir",
        type=str,
        help="Directory containing test_inputs.npy, test_captions.npy, blip_vocab.txt",
        default="../datasets/blip",
    )
    parser.add_argument("--workspace_dir", type=str, help="Workspace dir for regression JSON output", default="")
    parser.add_argument("--eval_n_samples", type=int, default=0, help="Max evaluation samples (0 = all).")

    args = parser.parse_args()
    ep_name = args.ep
    encoder_model_path = args.encoder_model
    decoder_model_path = args.decoder_model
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
    session_options_de = ort.SessionOptions()

    config = deserialize_config(args.ep_config)
    print(f"config: {config}")
    config_encoder = config.get("encoder_config", {})
    config_decoder = config.get("decoder_config") if config.get("decoder_config", {}) else config_encoder.copy()

    provider_encoder = (ExecutionProvider, config_encoder) if config_encoder else ExecutionProvider
    provider_decoder = (ExecutionProvider, config_decoder) if config_decoder else ExecutionProvider

    vision_model_sess = ort.InferenceSession(
        encoder_model_path, sess_options=session_options, providers=[provider_encoder, "CPUExecutionProvider"]
    )
    text_model_sess = ort.InferenceSession(
        decoder_model_path, sess_options=session_options_de, providers=[provider_decoder, "CPUExecutionProvider"]
    )

    print("Available providers:", vision_model_sess.get_providers())
    print("Current provider:", vision_model_sess.get_provider_options())

    model_inputs = vision_model_sess.get_inputs()
    input_names = [model_inputs[i].name for i in range(len(model_inputs))]
    model_outputs = vision_model_sess.get_outputs()
    output_names = [model_outputs[i].name for i in range(len(model_outputs))]
    print(input_names)
    print(output_names)

    test_inputs = np.load(os.path.join(args.test_data_dir, "test_inputs.npy"))
    test_captions = np.load(os.path.join(args.test_data_dir, "test_captions.npy"))

    if args.eval_n_samples > 0:
        test_inputs = test_inputs[: args.eval_n_samples]
        test_captions = test_captions[: args.eval_n_samples]

    vocab = load_vocab(os.path.join(args.test_data_dir, "blip_vocab.txt"))

    candidate_reference = []
    golden_reference = []

    for i in tqdm(range(len(test_inputs))):
        img = test_inputs[i]

        if not transpose:
            img = np.transpose(img, axes=[1, 2, 0])

        img = np.expand_dims(img, axis=0)

        processed_captions = test_captions[i].split("|")
        processed_captions = [x for x in processed_captions if x]
        golden_reference.append(processed_captions)
        # print("Ground Truth:", processed_captions)
        predictions = perform_inference(vision_model_sess, text_model_sess, img, vocab)
        # print("Predicted:", predictions)
        candidate_reference.append(predictions)

    candidate_reference = {k: [{"caption": v}] for k, v in enumerate(candidate_reference)}

    pred_dict = {}
    for k, v in enumerate(golden_reference):
        pred_dict[k] = []
        for caption in v:
            pred_dict[k].append({"caption": caption})

    # print("candidate_reference:", candidate_reference)
    # print("pred_dict:", pred_dict)

    evaluator = PyCocoEvaluator()
    evaluator.evaluate(pred_dict, candidate_reference)
    print(evaluator.evaluation_report)
    for metric_name, metric_value in evaluator.evaluation_report.items():
        print(f"{metric_name}: {metric_value}")

    bleu4 = round(float(evaluator.evaluation_report.get("Bleu_4", 0.0)), 5)
    cider = round(float(evaluator.evaluation_report.get("CIDEr", 0.0)), 5)
    save_regression_json(
        workspace_dir=args.workspace_dir,
        model_name="procyon_blip",
        current={"bleu4": bleu4, "cider": cider},
        benchmark={"bleu4": 0.31136, "cider": 0.98564},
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


def perform_inference(vision_model_sess, text_model_sess, input_data, vocab):
    input_name = vision_model_sess.get_inputs()[0].name
    inputs_val = {input_name: input_data}

    # Encode input image
    output_name = vision_model_sess.get_outputs()[0].name
    result = vision_model_sess.run([output_name], inputs_val)
    output_data = result[0]

    image_attention_mask = np.ones(output_data.shape[:-1], dtype=np.int32)
    input_ids = np.random.randint(0, 100, size=(1, 30), dtype=np.int32)
    # print(input_ids.shape)
    input_id_attention = np.ones(input_ids.shape).astype(np.int32)

    for i in range(30):
        input_dict = {
            "input_ids": input_ids,
            "attention_mask": input_id_attention,
            "encoder_hidden_states": output_data,
            "encoder_attention_mask": image_attention_mask,
        }
        # for x in inputs_val:
        #     print(x, inputs_val[x].shape, inputs_val[x].dtype)
        result = text_model_sess.run(None, input_dict)
        output_logits = result[0]
        # print(output_logits.shape)

        # Example: Convert logits to probabilities or decode output
        probabilities = np.exp(output_logits) / np.sum(np.exp(output_logits), axis=-1, keepdims=True)
        pred_class = np.argmax(probabilities, axis=-1)
        # print("Predicted class at step", i, ":", pred_class[0][i - 1])
        input_ids[0][i] = pred_class[0][i - 1]

    # Print the caption
    caption = decode_tokens(input_ids[0], vocab)
    # print(processor.decode(input_ids[0], skip_special_tokens=True))
    return caption


def load_vocab(vocab_file):
    """Loads a vocabulary file into a dictionary."""
    vocab = collections.OrderedDict()
    with open(vocab_file, encoding="utf-8") as reader:
        tokens = reader.readlines()
    for index, token in enumerate(tokens):
        token = token.rstrip("\n")
        vocab[token] = index
    return vocab


def decode_tokens(tokens, vocab):
    ids_to_tokens = collections.OrderedDict([(ids, tok) for tok, ids in vocab.items()])

    # SPECIAL_TOKENS_ATTRIBUTES = [
    #     "bos_token",
    #     "eos_token",
    #     "unk_token",
    #     "sep_token",
    #     "pad_token",
    #     "cls_token",
    #     "mask_token",
    #     "additional_special_tokens",
    # ]

    all_special_ids = [
        0,  # [PAD]
        100,  # [UNK]
        101,  # [CLS]
        102,  # [SEP]
        103,  # [MASK]
    ]

    decoded_tokens = []
    for index in tokens:
        index = int(index)
        if len(decoded_tokens) != 0 and index == 102:
            break
        if index in all_special_ids:
            continue
        decoded_tokens.append(ids_to_tokens[index])

    out_string = " ".join(decoded_tokens).replace(" ##", "").strip()
    return out_string


if __name__ == "__main__":
    main()
