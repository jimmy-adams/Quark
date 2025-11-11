#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse
import copy
import os
import sys
from pathlib import Path
from typing import Any

import datasets
import numpy as np
import safetensors
import torch
from datasets import Dataset
from transformers import TrainerCallback
from transformers.integrations.integration_utils import TensorBoardCallback

from quark.torch import ModelQuantizer, export_safetensors
from quark.torch.algorithm.rotation.cayley import SGDG
from quark.torch.algorithm.rotation.rotation import RotationLinear, RotationProcessor
from quark.torch.quantization.config.config import RotationConfig

# TODO: Using sys.path.append is bad practice.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from configuration_preparation import get_config
from customized_configuration import SUPPORTED_QUANT_SCHEME

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import torch.nn as nn
import torch.nn.functional as F
import transformers
from llm_eval.evaluation import eval_model
from llm_utils.data_preparation import get_calib_dataloader, get_wikitext2
from llm_utils.model_preparation import get_model, get_tokenizer, prepare_for_moe_quant
from transformers import TrainingArguments, default_data_collator
from transformers.loss.loss_utils import fixed_cross_entropy

transformers.logging.set_verbosity_info()


class MyTrainer(transformers.Trainer):
    def __init__(self, *args, **kwargs):
        if "original_model" not in kwargs:
            raise ValueError("Expected original_model")

        if "loss_type" not in kwargs:
            raise ValueError("Expected loss_type")

        self.loss_type = kwargs["loss_type"]
        kwargs.pop("loss_type")

        self.original_model = kwargs["original_model"]
        kwargs.pop("original_model")

        super().__init__(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.loss_type == "origin":
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        elif "r_kl_top" in self.loss_type:
            _ = inputs.pop("labels", None)
            if self.loss_type == "k_top":
                k = 1000
            else:
                k = int(self.loss_type.split("_")[-1])

            with torch.no_grad():
                ori_logits = self.original_model(**inputs).logits

            outputs = model(**inputs)
            logits = outputs.logits
            top_logits, indices = logits.topk(k, dim=-1, sorted=False)
            top_ori_logits = ori_logits.gather(-1, indices)
            loss = F.kl_div(
                F.log_softmax(top_ori_logits.flatten(0, -2), dim=-1),
                F.softmax(top_logits.flatten(0, -2), dim=-1),
                reduction="batchmean",
            )
            return (loss, outputs) if return_outputs else loss

        elif "kl_top" in self.loss_type:
            _ = inputs.pop("labels", None)
            if self.loss_type == "kl_top":
                k = 1000
            else:
                k = int(self.loss_type.split("_")[-1])

            with torch.no_grad():
                ori_logits = self.original_model(**inputs).logits

            outputs = model(**inputs)
            logits = outputs.logits
            top_ori_logits, indices = ori_logits.topk(k, dim=-1, sorted=False)

            # TODO: add post_attn case from OSTQuant repo.
            top_logits = logits.gather(-1, indices)
            loss = F.kl_div(
                F.log_softmax(top_logits, dim=-1).flatten(0, -2),
                F.softmax(top_ori_logits, dim=-1).flatten(0, -2),
                reduction="batchmean",
            )

            return (loss, outputs) if return_outputs else loss
        else:
            raise ValueError("wrong loss")


class OrthogonalTrainingCallback(TrainerCallback):
    def __init__(self, tensorboard_callback: TensorBoardCallback, model, rotation_config: RotationConfig):
        self.model = model
        self.tensorboard_callback = tensorboard_callback

        start_rotations = {}

        with torch.no_grad():
            if rotation_config.r1:
                if not rotation_config.online_r1_rotation:
                    start_rotations["shared_r1_rotation"] = model.shared_r1_rotation.data.clone()
                else:
                    for name, submodule in model.named_modules():
                        if isinstance(submodule, RotationLinear) and submodule.hint_in == "r1":
                            start_rotations[name + ".rotation_in"] = submodule.rotation_in.data.clone()

            if rotation_config.r2:
                for name, submodule in model.named_modules():
                    if isinstance(submodule, RotationLinear) and submodule.hint_out == "r2":
                        start_rotations[name + ".rotation_out"] = submodule.rotation_out.data.clone()

        self.start_rotations = start_rotations

    def on_step_begin(self, args, state, control, **kwargs):
        print("", flush=True)  # For some reason HF's trainer does not always flush.

        tb_writer = self.tensorboard_callback.tb_writer
        assert tb_writer is not None

        global_maxdiff_from_start = 0
        mean_absdiffs_from_start = []
        params_dict = dict(self.model.named_parameters())
        for name, start_param in self.start_rotations.items():
            param = params_dict[name]
            absdiff = (param - start_param).abs()

            maxabsdiff = absdiff.max().item()
            global_maxdiff_from_start = max(global_maxdiff_from_start, maxabsdiff)

            meanabsdiff = absdiff.mean().item()
            mean_absdiffs_from_start.append(meanabsdiff)

            tb_writer.add_scalar(f"{name}_maxdiff_from_start", maxabsdiff, state.global_step)

        global_mean_absdiff_from_start = np.mean(mean_absdiffs_from_start)

        tb_writer.add_scalar("global_maxdiff_from_start", global_maxdiff_from_start, state.global_step)
        tb_writer.add_scalar("global_mean_absdiff_from_start", global_mean_absdiff_from_start, state.global_step)

        global_maxdiff_from_eye = 0
        mean_absdiffs_from_eye = []
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                with torch.no_grad():
                    reference_eye = torch.eye(param.shape[-1], device=param.device, dtype=param.dtype)
                    absdiff = (param @ param.T - reference_eye).abs()

                    absdiff_mean = absdiff.mean().item()
                    mean_absdiffs_from_eye.append(absdiff_mean)
                    absdiff_max = absdiff.max().item()

                    global_maxdiff_from_eye = max(global_maxdiff_from_eye, absdiff_max)

        global_mean_absdiff_from_eye = np.mean(mean_absdiffs_from_eye)

        tb_writer.add_scalar("global_maxdiff_from_eye", global_maxdiff_from_eye, state.global_step)
        tb_writer.add_scalar("global_mean_absdiff_from_eye", global_mean_absdiff_from_eye, state.global_step)

        tb_writer.flush()


def compute_loss(logits, inp):
    labels = inp["input_ids"].clone()
    labels = nn.functional.pad(labels, (0, 1), value=-100)
    labels = labels[..., 1:].contiguous()
    labels = labels.view(-1)

    logits = logits.view(-1, logits.shape[-1])

    logits = logits.float()
    loss = fixed_cross_entropy(logits, labels, num_items_in_batch=labels.numel())

    return loss


class CustomJsonDataset(torch.utils.data.IterableDataset):
    def __init__(self, dataset, tokenizer, add_special_tokens: bool, block_size: int = 1024) -> None:
        raw_data = dataset
        self.tokenizer = tokenizer
        self.block_size = block_size

        self.add_special_tokens = add_special_tokens
        tokenized_datasets = []

        for d in raw_data:
            tokenized_datasets.append(self.tokenize_function(d))

        grouped_dataset, total_length = self.group_texts(tokenized_datasets)
        self.input_ids = grouped_dataset["input_ids"]
        self.labels = grouped_dataset["labels"]

        print(f"Training orthogonal matrices over num_tokens={total_length} tokens.")
        print("self.input_ids", len(self.input_ids), len(self.input_ids[0]))

        self.data = [dict(input_ids=self.input_ids[i], labels=self.labels[i]) for i in range(len(self.input_ids))]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i) -> dict[str, Any]:
        return dict(input_ids=self.input_ids[i], labels=self.labels[i])

    def __iter__(self):
        return iter(self.data)

    def tokenize_function(self, examples):
        return self.tokenizer(examples, add_special_tokens=self.add_special_tokens)

    def group_texts(self, examples):
        # Concatenate all texts.
        # Initialize an empty dictionary
        concatenated_examples = {}

        # Loop through the list of dictionaries
        for d in examples:
            # Loop through the keys in each dictionary
            for key in d:
                # If the key is not already a key in the dict_of_lists, create a new list
                if key not in concatenated_examples:
                    concatenated_examples[key] = []
                # Append the value to the list associated with the key in dict_of_lists
                concatenated_examples[key].extend(d[key])
        total_length = len(concatenated_examples["input_ids"])

        # We drop the small remainder, we could add padding if the model supported it instead of this drop, you can
        # customize this part to your needs.
        if total_length >= self.block_size:
            total_length = (total_length // self.block_size) * self.block_size

        # Split by chunks of max_len.
        result = {
            k: [t[i : i + self.block_size] for i in range(0, total_length, self.block_size)]
            for k, t in concatenated_examples.items()
        }

        result["labels"] = result["input_ids"].copy()
        return result, total_length


def main(args: argparse.Namespace) -> None:
    # 1. Define original model
    print("\n[INFO]: Loading model ...")

    device = args.device

    print("args.device", args.device)

    model, _ = get_model(
        args.model_dir,
        args.data_type,
        device,
        args.multi_gpu,
        args.multi_device,
        args.model_attn_implementation,
        trust_remote_code=False,
    )
    model = model.eval()

    if args.loss_type != "origin":
        original_model, _ = get_model(
            args.model_dir,
            args.data_type,
            device,
            args.multi_gpu,
            args.multi_device,
            args.model_attn_implementation,
            trust_remote_code=False,
        )
    else:
        original_model = None

    prepare_for_moe_quant(model)

    model_type = model.config.model_type

    if model_type != "llama" and not args.force_custom_architecture:
        raise ValueError(
            f"The requested model uses the architecture model_type='{model_type}', but this script has only been validated for llama. You can force-enable arbitrary architectures with `--force_custom_architecture`. Use at your own risk."
        )

    assert not args.multi_gpu
    assert not args.multi_device
    assert args.kv_cache_dtype is None

    if args.quant_algo is None:
        args.quant_algo = ["rotation"]
        args.quant_algo_config_file = [args.rotation_algo_config_file]
    else:
        # TODO: relax.
        assert len(args.quant_algo) == 1
        assert len(args.quant_algo_config_file) == 1
        assert args.quant_algo[0] == "gptq"

        args.quant_algo = ["rotation"] + args.quant_algo
        args.quant_algo_config_file = [args.rotation_algo_config_file] + args.quant_algo_config_file

    tokenizer = get_tokenizer(args.model_dir, model_type=model_type, trust_remote_code=False)

    # Define the training and validation datasets.
    print("\n[INFO]: Loading dataset ...")

    DATASET_TO_PARAMS = {
        "pileval": {"path": "mit-han-lab/pile-val-backup", "split": "validation"},
        "wikitext": {"path": "wikitext", "name": "wikitext-2-raw-v1", "split": "train"},
    }

    dataset = datasets.load_dataset(**DATASET_TO_PARAMS[args.training_dataset])
    dataset = dataset.shuffle(seed=42)
    dataset = dataset["text"]
    dataset = dataset[: args.num_samples]

    train_data = CustomJsonDataset(dataset, tokenizer, block_size=2048, add_special_tokens=args.add_special_tokens)

    validation_data = get_wikitext2(tokenizer, nsamples=256, seqlen=1024, device="cuda")
    eval_dataset = Dataset.from_dict(dict(input_ids=validation_data))

    def f(examples):
        examples["labels"] = examples["input_ids"]
        return examples

    eval_dataset = eval_dataset.map(f)

    quant_config = get_config(args, model_type)

    algo_config = copy.deepcopy(quant_config.algo_config)

    # Prepare the quantization config used for learning rotations only.
    quant_config_rotation = copy.deepcopy(quant_config)
    quant_config_rotation.algo_config = quant_config_rotation.algo_config[:1]

    input_tensors_dynamic = False
    if quant_config_rotation.global_quant_config.input_tensors is not None:
        input_tensors_dynamic = True
        quant_config_rotation.global_quant_config.input_tensors.is_dynamic = True

    if quant_config_rotation.global_quant_config.weight is not None:
        quant_config_rotation.global_quant_config.weight.is_dynamic = True

    # TODO: relax this.
    assert quant_config.global_quant_config.bias is None
    assert quant_config.global_quant_config.output_tensors is None

    # Prepare the quantization config used for actual quantization.
    quant_config_no_rotation = quant_config
    quant_config_no_rotation.algo_config = quant_config_no_rotation.algo_config[1:]

    requires_calibration_data = input_tensors_dynamic or len(quant_config.algo_config) > 1

    quantizer = ModelQuantizer(quant_config_rotation, args.multi_device)

    with torch.no_grad():
        model = quantizer.quantize_model(model)

    args.exclude_layers = quantizer.config.exclude
    model.use_cache = False

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    rotation_config = quant_config_rotation.algo_config[0]

    trainable_parameters = RotationProcessor.get_trainable_parameters(model, rotation_config=rotation_config)

    # TODO: stiefel=False is not stable.
    # Other options are geoopt.optim.RiemannianSGD and geoopt.optim.RiemannianAdam
    # as used in OSTQuant, but they seem to be not very stable on the orthogonal group.
    optimizer = SGDG(trainable_parameters, lr=args.learning_rate, stiefel=True)

    # TODO: why is meta-llama/Llama-2-7b-hf using dtype="fp16" in its config.json?
    fp16 = False
    bf16 = False
    if args.train_dtype == "bf16":
        bf16 = True
    elif args.train_dtype == "fp16":
        fp16 = True

    training_args = TrainingArguments(
        output_dir=args.output_dir + "_train",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        fp16=fp16,
        bf16=bf16,
        log_on_each_node=False,
        logging_steps=1.0,
        learning_rate=args.learning_rate,
        logging_dir=args.output_dir,
        do_eval=True,
        eval_strategy="steps",
        eval_steps=15,
        eval_on_start=True,
        do_train=True,
        overwrite_output_dir=True,
        # weight_decay=0.,  # TODO: does it really have in influence as we use our own optimizer?
        gradient_checkpointing=True,
        # gradient_checkpointing_kwargs={"use_reentrant": False},
        max_steps=args.max_steps,
        lr_scheduler_type="cosine",  # scheduler used in spinquant.
        save_strategy="no",  # do not save intermediary checkpoints.
    )
    training_args.model_max_length = (2048,)  # passed in bash in spinquant?

    print("training_args:", training_args)

    print("Trainable parameters summary:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(name, param.dtype, param.shape, param.device)

    print("Model:", model)

    trainer = MyTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=eval_dataset,
        data_collator=default_data_collator,
        optimizers=(optimizer, None),
        original_model=original_model,
        loss_type=args.loss_type,
    )

    for callback in trainer.callback_handler.callbacks:
        if isinstance(callback, TensorBoardCallback):
            tensorboard_callback = callback
            break
    else:
        raise RuntimeError(
            f"Could not find a TensorBoardCallback among {trainer.callback_handler.callbacks}. Please install tensorboard with `pip install tensorboard`."
        )

    custom_callback = OrthogonalTrainingCallback(tensorboard_callback, trainer.model, rotation_config)

    trainer.add_callback(custom_callback)

    if not args.skip_training:
        trainer.train()

    if args.export_rotation:
        rotations = {}

        if rotation_config.r1:
            if not rotation_config.online_r1_rotation:
                rotations["r1"] = model.shared_r1_rotation.data
            else:
                for name, submodule in model.named_modules():
                    if isinstance(submodule, RotationLinear) and submodule.hint_in == "r1":
                        rotations[name + "_r1"] = submodule.rotation_in.data.clone()

        if rotation_config.r2:
            for name, submodule in model.named_modules():
                if isinstance(submodule, RotationLinear) and submodule.hint_out == "r2":
                    rotations[name + "_r2"] = submodule.rotation_out.data.clone()

        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        safetensors.torch.save_file(rotations, Path(args.output_dir, "rotations.safetensors"))

    model = model.eval()
    model = RotationProcessor.post_process_trained_rotation(model, quantization_config=quant_config_no_rotation)

    # Quantize the pre-processed (rotated) model.
    calibration_dataloader = None
    if requires_calibration_data:
        calibration_dataloader = get_calib_dataloader(
            dataset_name=args.dataset,
            tokenizer=tokenizer,
            batch_size=args.batch_size,
            num_calib_data=args.num_calib_data,
            seqlen=args.seq_len,
            device=device,
        )

    quantizer = ModelQuantizer(quant_config_no_rotation, args.multi_device)

    with torch.no_grad():
        model = quantizer.quantize_model(model, calibration_dataloader)
        model.quant_config.algo_config = algo_config

    model = quantizer.freeze(model)

    # Export the model.
    if args.model_export is not None:
        print("\n[INFO]: Exporting hugging face format safetensors...")
        with torch.no_grad():
            export_safetensors(
                model=model,
                output_dir=args.output_dir,
                weight_format=args.export_weight_format,
                pack_method=args.pack_method,
            )
            tokenizer.save_pretrained(args.output_dir)

    # Evaluate the model.
    if not args.skip_evaluation:
        print("\n[INFO]: Evaluating ...")
        args.use_ppl_eval_model = True
        eval_model(
            args=args,
            model=model,
            main_device=device,
            save_metrics_to_csv=args.save_metrics_to_csv,
            output_dir=args.metrics_output_dir,
            multimodal=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    # Argument for model
    parser.add_argument(
        "--model_dir",
        help="Specify where the HuggingFace model is. This example support Llama, OPT models",
        required=True,
    )
    parser.add_argument(
        "--force_custom_architecture",
        action="store_true",
        help="Allow training other architectures than llama. Only llama has been validated. Use at your own risk.",
    )

    parser.add_argument("--device", help="Device for running the quantizer", default="cuda:0")
    parser.add_argument("--multi_gpu", action="store_true")
    parser.add_argument(
        "--model_attn_implementation",
        help="The attention implementation to use in the model",
        default="eager",
        choices=["eager", "sdpa", "flash_attention_2"],
    )
    parser.add_argument(
        "--multi_device",
        action="store_true",
        help="we allow you to use this mode to run a model quantization that exceeds the size of your gpu memory if you use args.multi_gpu and still run into OOM "
        "now it only supports thr common quantization without algorithms, please note that this can lead to very slow quantization.",
    )

    # Argument for training & calibration datasets.
    parser.add_argument(
        "--training_dataset",
        help="Dataset for training.",
        default="pileval",
        choices=[
            "pileval",
            "wikitext",
        ],
    )
    parser.add_argument(
        "--dataset",
        help="Dataset for calibration (optional).",
        default="pileval_for_awq_benchmark",
        choices=[
            "pileval",
            "wikitext",
            "pileval_for_awq_benchmark",
            "wikitext_for_gptq_benchmark",
        ],
    )
    parser.add_argument(
        "--data_type", help="Datatype of the model", default="auto", choices=["auto", "float16", "bfloat16", "float32"]
    )
    parser.add_argument("--seq_len", type=int, help="Sequence length of training  and calibration data.", default=512)
    parser.add_argument("--batch_size", help="Batch size for training and calibration.", type=int, default=1)
    parser.add_argument("--num_samples", help="Number of samples for training.", type=int, default=1000)
    parser.add_argument("--num_calib_data", help="Number of samples for calibration.", type=int, default=512)

    parser.add_argument(
        "--add_special_tokens",
        help="Whether to add special tokens (BOS, etc.) in the training data.",
        action="store_true",
    )

    parser.add_argument("--skip_training", action="store_true")
    parser.add_argument("--learning_rate", type=float, default=1.5)

    parser.add_argument("--loss_type", type=str, default="origin")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)

    parser.add_argument("--max_steps", type=int, default=100)

    parser.add_argument(
        "--train_dtype",
        type=str,
        default="bf16",
        help="Whether to set HF's TrainingArguments.bf16 or TrainingArguments.fp16 to True.",
        choices=["fp32", "bf16", "fp16"],
    )

    # Argument for quantization
    parser.add_argument("--group_size", help="Group size for per_group quantization.", type=int, default=128)
    parser.add_argument(
        "--group_size_per_layer",
        action="append",
        nargs=2,
        metavar=("PATTERN", "GROUP_SIZE"),
        help="Set a specific group size for layers matching the given pattern. This argument can be repeated for multiple patterns. "
        "Usage: `--group_size_per_layer lm_head 32`.",
    )
    parser.add_argument(
        "--quant_scheme",
        help="Supported quant_scheme in the script. If there is no suitable quantization strategy among the options, users can customize the quantization configuration according to their own needs.",
        choices=SUPPORTED_QUANT_SCHEME,
        required=True,
    )
    parser.add_argument(
        "--kv_cache_dtype",
        "--kv_cache_quant_scheme",
        help="KV Cache dtype.",
        default=None,
        choices=[
            "fp8",
            "fp8_dynamic",
            "int8_per_tensor_static",
            "int8_per_tensor_dynamic",
            "int8_per_token",
            "mxfp8",
            "fp6e2m3_per_group",
            "mxfp6_e2m3",
            "fp6e3m2_per_group",
            "mxfp6_e3m2",
            "fp4_per_group",
            "mxfp4",
            None,
        ],
    )
    parser.add_argument("--min_kv_scale", help="Minimum value of KV Cache scale.", type=float, default=0.0)
    parser.add_argument(
        "--rotation_algo_config_file", type=str, help="The JSON file path for the rotation algo.", required=True
    )
    parser.add_argument(
        "--quant_algo",
        default=None,
        type=lambda s: s.split(","),
        metavar="alg1,alg2",
        help="Comma-separated list of algorithms. These are algorithms to apply **ON TOP** of rotation.",
    )
    parser.add_argument(
        "--quant_algo_config_file",
        default=None,
        type=lambda s: s.split(","),
        metavar="file1,file2",
        help="The JSON file path for the corresponding `--quant_algo`.",
    )
    parser.add_argument(
        "--exclude_layers",
        type=str,
        nargs="*",  # Allows to pass a list of strings
        default=None,  # Default is None to allow model-specific layer exclusion
        help='List of layers to exclude from quantization. Default depends on model type. Usage: `--exclude_layers "*down_proj*" "*31.fc*" "*k_proj"`. To avoid excluding layers at all, simply use `--exclude_layers` without any argument.',
    )
    parser.add_argument("--scale_format", help="Scale format", default="e4m3", choices=["e4m3", "float32"])
    parser.add_argument(
        "--scale_calculation_mode", help="Scale calculation mode", default="even", choices=["even", "floor", "ceil"]
    )

    # Argument for custom quantization
    parser.add_argument(
        "--attention_dtype", help="The dtype of attention quantization.", type=str, default=None, choices=["fp8"]
    )
    parser.add_argument(
        "--moe_experts_second_step_config",
        help="The second step quantization config for MoE experts weights.",
        type=str,
        default=None,
        choices=["w_int4_per_channel_sym"],
    )

    # Argument for export
    parser.add_argument(
        "--model_export",
        help="Model export format",
        default=None,
        type=str,
        choices=[None, "hf_format"],
    )
    parser.add_argument("--export_rotation", action="store_true")

    parser.add_argument("--output_dir", default="exported_model")

    parser.add_argument(
        "--export_weight_format",
        type=str,
        help="Whether to export weights compressed or uncompressed",
        default="real_quantized",
        choices=["fake_quantized", "real_quantized"],
    )

    parser.add_argument(
        "--weight_matrix_merge",
        help="Whether to merge weight matrix when dump llm-specific quantized model",
        action="store_true",
    )
    parser.add_argument(
        "--pack_method", type=str, help="Pack method for awq_export", default="reorder", choices=["order", "reorder"]
    )

    # Argument for evaluation
    parser.add_argument("--skip_evaluation", action="store_true")
    parser.add_argument("--use_ppl_eval_model", action="store_true")
    parser.add_argument("--save_metrics_to_csv", action="store_true")
    parser.add_argument("--metrics_output_dir", default="metrics_output_dir", help="Output path of csv with metrics.")
    parser.add_argument(
        "--tasks",
        default=None,
        type=str,
        metavar="task1,task2",
        help="Comma-separated list of task names or task groupings to evaluate on.",
    )
    parser.add_argument("--use_ppl_eval_for_kv_cache", action="store_true")
    parser.add_argument(
        "--ppl_eval_for_kv_cache_context_size",
        type=int,
        help="Context size used in PPL evaluation for KV cache.",
        default=1024,
    )
    parser.add_argument(
        "--ppl_eval_for_kv_cache_sample_size",
        type=int,
        help="Sample size used in PPL evaluation for KV cache.",
        default=512,
    )
    parser.add_argument(
        "--ppl_eval_for_kv_cache_patch_size",
        type=int,
        help="Patch size used in PPL evaluation for KV cache.",
        default=None,
    )
    parser.add_argument(
        "--eval_batch_size",
        type=str,
        default=8,
        metavar="auto|auto:N|N",
        help="Batch size for evaluation. Acceptable values are 'auto', 'auto:N' or N, where N is an integer. Default 1.",
    )
    parser.add_argument(
        "--max_eval_batch_size",
        type=int,
        default=None,
        metavar="N",
        help="Maximal batch size to try with --batch_size auto.",
    )
    parser.add_argument(
        "--num_eval_data",
        help="Number of samples for evaluation. The default value is -1, which means the entire dataset is used for evaluation.",
        type=int,
        default=-1,
    )
    parser.add_argument(
        "--num_fewshot", type=int, default=None, metavar="N", help="Number of examples in few-shot context"
    )
    parser.add_argument(
        "--apply_chat_template",
        action="store_true",
        help="Providing `--apply_chat_template` without an argument will apply the default chat template to the prompt.",
    )
    parser.add_argument("--use_mlperf_rouge", action="store_true")
    parser.add_argument("--eval_data_dir", help="Dataset for evaluation", type=str, default=None)
    args = parser.parse_args()

    main(args)
