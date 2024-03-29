import torch
import argparse
from tqdm import tqdm
from dataclasses import replace
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from quark.torch.quantization.config.config import QuantizationConfig, Config, AWQConfig, SmoothQuantConfig
from quark.torch.quantization.config.custom_config import FP8_PER_TENSOR_SPEC, \
                                                        DEFAULT_WFP8_AFP8_PER_TENSOR_CONFIG, \
                                                        DEFAULT_WINT4_PER_TENSOR_CONFIG, \
                                                        DEFAULT_WINT8_AINT8_PER_TENSOR_CONFIG, \
                                                        DEFAULT_WINT4_ABFLOAT16_PER_TENSOR_CONFIG, \
                                                        DEFAULT_WBFLOAT16_ABFLOAT16_PER_TENSOR_CONFIG, \
                                                        DEFAULT_WINT8_AINT8_PER_TENSOR_DYNAMIC_CONFIG, \
                                                        DEFAULT_WINT4_PER_CHANNEL_CONFIG, \
                                                        DEFAULT_WINT8_AINT8_PER_CHANNEL_CONFIG, \
                                                        DEFAULT_WINT8_PER_CHANNEL_CONFIG, \
                                                        DEFAULT_WINT8_PER_TENSOR_CONFIG

MAX_SEQ_LEN = 2048
ARGS = None


def get_config(args, model_type=None):

    if args.qscheme == 'per_tensor':
        if args.w_dtype == 'fp8' and args.a_dtype == 'fp8':
            quant_config = Config(
                global_quant_config=DEFAULT_WFP8_AFP8_PER_TENSOR_CONFIG, )
        elif args.w_dtype == 'int4' and args.a_dtype is None:
            quant_config = Config(
                global_quant_config=DEFAULT_WINT4_PER_TENSOR_CONFIG, )
        elif args.w_dtype == 'int8' and args.a_dtype == "int8":
            if args.dynamic_quantization:
                quant_config = Config(
                    global_quant_config=
                    DEFAULT_WINT8_AINT8_PER_TENSOR_DYNAMIC_CONFIG, )
            else:
                quant_config = Config(
                    global_quant_config=DEFAULT_WINT8_AINT8_PER_TENSOR_CONFIG,
                )
        elif args.w_dtype == 'int8' and args.a_dtype is None:
            quant_config = Config(
                global_quant_config=DEFAULT_WINT8_PER_TENSOR_CONFIG, )
        elif args.w_dtype == 'int4' and args.a_dtype == "bfloat16":
            quant_config = Config(
                global_quant_config=DEFAULT_WINT4_ABFLOAT16_PER_TENSOR_CONFIG,
            )
        elif args.w_dtype == 'bfloat16' and args.a_dtype == 'bfloat16':
            quant_config = Config(
                global_quant_config=
                DEFAULT_WBFLOAT16_ABFLOAT16_PER_TENSOR_CONFIG, )
        else:
            raise NotImplementedError(
                "Current quant config combo is not supported. Need to set quant config manually!"
            )

        if args.kv_cache_dtype is not None:
            if args.kv_cache_dtype == "fp8":
                KV_CACHE_CFG = {
                    "*.v_proj":
                    QuantizationConfig(input_tensors=FP8_PER_TENSOR_SPEC,
                                       output_tensors=FP8_PER_TENSOR_SPEC,
                                       weight=FP8_PER_TENSOR_SPEC),
                    "*.k_proj":
                    QuantizationConfig(input_tensors=FP8_PER_TENSOR_SPEC,
                                       output_tensors=FP8_PER_TENSOR_SPEC,
                                       weight=FP8_PER_TENSOR_SPEC),
                }
                quant_config = replace(quant_config,
                                       layer_quant_config=KV_CACHE_CFG)
    elif args.qscheme == 'per_channel':
        if args.w_dtype == 'int8' and args.a_dtype == "int8":
            quant_config = Config(
                global_quant_config=DEFAULT_WINT8_AINT8_PER_CHANNEL_CONFIG, )
        elif args.w_dtype == 'int8' and args.a_dtype is None:
            quant_config = Config(
                global_quant_config=DEFAULT_WINT8_PER_CHANNEL_CONFIG, )
        elif args.w_dtype == 'int4' and args.a_dtype is None:
            quant_config = Config(
                global_quant_config=DEFAULT_WINT4_PER_CHANNEL_CONFIG, )
        if args.group_size > 1:
            if quant_config.global_quant_config.weight:
                quant_config.global_quant_config.weight = replace(
                    quant_config.global_quant_config.weight,
                    group_size=args.group_size)
            if quant_config.global_quant_config.input_tensors:
                quant_config.global_quant_config.input_tensors = replace(
                    quant_config.global_quant_config.input_tensors,
                    group_size=args.group_size)

        if args.quant_algo in ['awq', 'smoothquant'
                               ] and args.w_dtype == 'int4':
            if args.quant_algo == 'awq':
                quant_config.algo_config = AWQConfig
            elif args.quant_algo == 'smoothquant':
                quant_config.algo_config = SmoothQuantConfig
            from quark.torch.quantization.api import set_tokenizer
            set_tokenizer(args.model_dir)
    else:
        raise ValueError(
            "No matching config, please set quant config manually")

    if model_type == "llama":
        EXCLUDE_LAYERS = ["lm_head"]
        quant_config = replace(quant_config, exclude=EXCLUDE_LAYERS)

    return quant_config


MODEL_NAME_PATTERN_MAP = {
    "Llama": "llama",
}


def get_tokenizer(ckpt_path, max_seq_len=MAX_SEQ_LEN, model_type=None):
    print(f"Initializing tokenizer from {ckpt_path}")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path,
                                              model_max_length=max_seq_len,
                                              padding_side="left",
                                              trust_remote_code=True,
                                              use_fast=False)

    if tokenizer.pad_token != "<unk>":
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    assert tokenizer.pad_token is not None, f"Pad token for {model_type} cannot be set!"

    return tokenizer


def get_model(ckpt_path, dtype="fp16", device="cuda"):
    print(f"Initializing model from {ckpt_path}")
    if dtype == "bf16" or dtype == "bfloat16":
        dtype = torch.bfloat16
    elif dtype == "fp16" or dtype == "float16":
        dtype = torch.float16
    elif dtype == "fp32" or dtype == "float32":
        dtype = torch.float32
    else:
        raise NotImplementedError(f"Unknown dtype {dtype}")

    model_kwargs = {"torch_dtype": "auto"}
    model = AutoModelForCausalLM.from_pretrained(ckpt_path,
                                                 device_map="auto",
                                                 **model_kwargs,
                                                 trust_remote_code=True)
    model.eval()

    model_dtype = next(model.parameters()).dtype
    if dtype != model_dtype:
        print(f"[WARNING] The manually set model data type is {dtype}, "
              f"but the data type of the HuggingFace model is {model_dtype}.")

    return model


def get_model_type(model):
    for k, v in MODEL_NAME_PATTERN_MAP.items():
        if k.lower() in type(model).__name__.lower():
            return v
    return None


def get_wikitext2(tokenizer, nsamples, seed, seqlen):
    traindata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')

    trainenc = tokenizer("\n\n".join(traindata['text']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    import random
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc


@torch.no_grad()
def ppl_eval_wikitext2_for_algo(model, testenc, dev):
    model.seqlen = 2048
    testenc = testenc.input_ids
    nsamples = testenc.numel() // model.seqlen

    testenc = testenc.to(dev)
    nlls = []
    for i in range(nsamples):
        batch = testenc[:, (i * model.seqlen):((i + 1) * model.seqlen)].to(dev)
        lm_logits = model(batch)['logits']
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = testenc[:,
                               (i * model.seqlen):((i + 1) * model.seqlen)][:,
                                                                            1:]
        loss_fct = torch.nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1))
        neg_log_likelihood = loss.float() * model.seqlen
        nlls.append(neg_log_likelihood)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
    print("\nPerplexity: {}".format(ppl.item()))


@torch.no_grad()
def ppl_eval(model, dataloader, device=None):
    if device == 'auto':
        device = "cuda"
    nlls = []
    model.seqlen = MAX_SEQ_LEN
    nsamples = len(dataloader)
    for data in tqdm(dataloader):
        model(data)
        lm_logits = model(data)['logits']
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = data[:, 1:]
        loss_fct = torch.nn.CrossEntropyLoss()

        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.contiguous().view(-1))
        neg_log_likelihood = loss.float() * model.seqlen
        nlls.append(neg_log_likelihood)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
    print("\nPerplexity: {}".format(ppl.item()))


def get_calib_dataloader(data="cnn_dailymail",
                         tokenizer=None,
                         batch_size=1,
                         calib_size=512,
                         block_size=512,
                         device=None):
    if data == "pileval":
        dataset = load_dataset("mit-han-lab/pile-val-backup",
                               split="validation")
        dataset = dataset["text"][:calib_size]
    elif data == "cnn_dailymail":
        dataset = load_dataset("cnn_dailymail", name="3.0.0", split="train")
        dataset = dataset["article"][:calib_size]
    elif data == "wikitext":
        dataset = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
        dataset = dataset["text"][:calib_size]
    else:
        raise NotImplementedError

    batch_encoded = tokenizer.batch_encode_plus(dataset,
                                                return_tensors="pt",
                                                padding=True,
                                                truncation=True,
                                                max_length=block_size)
    if device == 'auto':
        batch_encoded = batch_encoded.to("cuda")
    elif device:
        batch_encoded = batch_encoded.to(device)
    batch_encoded = batch_encoded["input_ids"]

    calib_dataloader = DataLoader(batch_encoded,
                                  batch_size=batch_size,
                                  shuffle=False)

    return calib_dataloader


def main(args):

    # 1. Define original model
    print("\nLoading model ...")
    model = get_model(args.model_dir, args.dtype, args.device)
    model_type = get_model_type(model)
    tokenizer = get_tokenizer(args.model_dir, model_type=model_type)

    # 2. Set quantization configuration
    if args.do_quantize:
        quant_config = get_config(args, model_type=model_type)

    # 3. Define calibration dataloader
    print("\nLoading dataset ...")
    calib_dataloader = get_calib_dataloader(
        data=args.dataset,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        calib_size=args.calib_size,
        device=args.device,
    )

    # 4. In-place replacement with quantized modules in model
    if args.do_quantize:
        from quark.torch import AMDTorchQuantizer
        quantizer = AMDTorchQuantizer(quant_config)
        model = quantizer.quantize_model(model, calib_dataloader)

    # 5. Export .json and .safetensors
    if args.export_safetensors and args.w_dtype == 'fp8':
        print("\nExporting json and safetensors...")
        with torch.inference_mode():
            export_path = args.output_dir

            from quark.torch import AMDTorchExporter
            exporter = AMDTorchExporter(export_path)
            exporter.export_model_config(
                model,
                model_type,
                getattr(torch, args.dtype),
                inference_tensor_parallel=args.tp_size,
                inference_pipeline_parallel=args.pp_size,
                export_vllm_config=False)

    if args.export_onnx:
        print("\nExporting onnx graph...")
        with torch.inference_mode():
            export_path = args.output_dir
            batch_iter = iter(calib_dataloader)
            input_args = next(batch_iter)

            from quark.torch import AMDTorchExporter
            exporter = AMDTorchExporter(export_path)
            exporter.export_onnx_model(model, input_args)

    # 6. (Optional) Model Evaluation
    if args.do_eval:
        print("\nEvaluating ...")
        if args.quant_algo is None:
            ppl_eval(model, calib_dataloader, device=args.device)
        else:
            tokenizer = AutoTokenizer.from_pretrained(args.model_dir,
                                                      use_fast=False)
            _, testenc = get_wikitext2(
                tokenizer,
                nsamples=128,
                seed=10,
                seqlen=2048,
            )
            ppl_eval_wikitext2_for_algo(model, testenc, args.device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_dir",
                        help="Specify where the HuggingFace model is",
                        required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", help="Model data type.", default="float16")
    parser.add_argument("--dataset",
                        help="Dataset for calibration",
                        default="cnn_dailymail",
                        choices=["cnn_dailymail", "pileval", "wikitext"])
    parser.add_argument("--qformat",
                        help="Quantization format.",
                        default="fp8",
                        choices=["fp8", "int8"])
    parser.add_argument("--batch_size",
                        help="Batch size for calibration.",
                        type=int,
                        default=1)
    parser.add_argument("--calib_size",
                        help="Number of samples for calibration.",
                        type=int,
                        default=512)
    parser.add_argument("--output_dir", default="exported_model")
    parser.add_argument("--tp_size", type=int, default=1)
    parser.add_argument("--pp_size", type=int, default=1)
    parser.add_argument("--w_dtype",
                        help="Weight dtype.",
                        default=None,
                        choices=["int4", "int8", "fp8", "bfloat16", None])
    parser.add_argument("--a_dtype",
                        help="Activation dtype.",
                        default=None,
                        choices=["int4", "int8", "fp8", "bfloat16", None])
    parser.add_argument("--kv_cache_dtype",
                        help="KV Cache dtype.",
                        default=None,
                        choices=["fp8", None])
    parser.add_argument("--quant_algo",
                        help="Quantization Algorithms.",
                        default=None,
                        choices=["awq", "smoothquant", None])
    parser.add_argument("--do_quantize", type=bool, default=False)
    parser.add_argument("--export_safetensors", type=bool, default=False)
    parser.add_argument("--export_onnx", type=bool, default=False)
    parser.add_argument("--do_eval", type=bool, default=False)
    parser.add_argument("--dynamic_quantization", type=bool, default=False)
    parser.add_argument("--qscheme",
                        help="Quantization scheme.",
                        default='per_tensor',
                        choices=["per_tensor", "per_channel"])
    parser.add_argument(
        "--group_size",
        type=int,
        help="Group size of per_group_quantization",
        default=1,
    )
    args = parser.parse_args()
    ARGS = args

    main(args)
