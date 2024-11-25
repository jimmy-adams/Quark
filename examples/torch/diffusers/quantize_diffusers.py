#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import os
import glob
import types
import torch
import torch.nn as nn
import random
import argparse
import fnmatch
import numpy as np
import smoothquant
from utils import CustomPercentileObserver
from PIL import Image
from dataclasses import replace
from torch.utils.data import Dataset
from diffusers import DiffusionPipeline, \
                      ControlNetModel, \
                      StableDiffusionControlNetPipeline, \
                      StableDiffusionXLControlNetPipeline, \
                      AutoencoderKL
from diffusers.utils import load_image
from diffusers import UniPCMultistepScheduler
from diffusers.models.lora import LoRACompatibleConv, LoRACompatibleLinear
from quark.torch import ModelQuantizer
from quark.torch.quantization.config.type import Dtype, QSchemeType, ScaleType, RoundType
from quark.torch.quantization.observer.observer import PerChannelMinMaxObserver, PerTensorMinMaxObserver
from quark.torch.quantization.config.config import Config, QuantizationSpec, QuantizationConfig
from quark.torch import load_params
import cv2

EXCLUDE_LAYERS = ["*time_embedding*", "*time_emb_proj*", "*conv_in*", "*conv_out*", "*conv_shortcut*", "*add_embedding*"]

latents_path = "inference/text_to_image/tools/latents.pt"
latents = torch.load(latents_path).to(torch.float16)

def lora_forward(self, x, scale=None):
    return self._torch_forward(x)

def replace_lora_layers(module, parent_name=""):
    def filter_by_name(test_module_name):
        for name_pattern in EXCLUDE_LAYERS:
            if fnmatch.fnmatch(test_module_name, name_pattern):
                return True
        return False

    for name, child in module.named_children():
        full_name = parent_name + "." + name
        if filter_by_name(full_name):
            continue
        if isinstance(child, LoRACompatibleConv):
            in_channels = child.in_channels
            out_channels = child.out_channels
            kernel_size = child.kernel_size
            stride = child.stride
            padding = child.padding
            dilation = child.dilation
            groups = child.groups
            bias = child.bias

            new_conv = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=bias is not None,
            )
            new_conv.weight.data = child.weight.data.clone().to(child.weight.data.device)
            if bias is not None:
                new_conv.bias.data = child.bias.data.clone().to(child.bias.data.device)
            setattr(module, name, new_conv)
            new_conv._torch_forward = new_conv.forward
            new_conv.forward = types.MethodType(lora_forward, new_conv)

        elif isinstance(child, LoRACompatibleLinear):
            in_features = child.in_features
            out_features = child.out_features
            bias = child.bias
            new_linear = nn.Linear(in_features, out_features, bias=bias is not None)
            new_linear.weight.data = child.weight.data.clone().to(child.weight.data.device)
            if bias is not None:
                new_linear.bias.data = child.bias.data.clone().to(child.bias.data.device)
            setattr(module, name, new_linear)
            new_linear._torch_forward = new_linear.forward
            new_linear.forward = types.MethodType(lora_forward, new_linear)

        replace_lora_layers(child, full_name)

    for name, child in module._modules.items():
        if isinstance(child, (nn.ModuleList, nn.ModuleDict)):
            for sub_name, sub_child in child.named_children():
                full_name = parent_name + "." + name + "." + sub_name
                if filter_by_name(full_name):
                    continue
                if isinstance(sub_child, LoRACompatibleConv):
                    in_channels = sub_child.in_channels
                    out_channels = sub_child.out_channels
                    kernel_size = sub_child.kernel_size
                    stride = sub_child.stride
                    padding = sub_child.padding
                    dilation = sub_child.dilation
                    groups = sub_child.groups
                    bias = sub_child.bias

                    new_conv = nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size,
                        stride=stride,
                        padding=padding,
                        dilation=dilation,
                        groups=groups,
                        bias=bias is not None,
                    )
                    new_conv.weight.data = sub_child.weight.data.clone().to(sub_child.weight.data.device)
                    if bias is not None:
                        new_conv.bias.data = sub_child.bias.data.clone().to(sub_child.bias.data.device)
                    setattr(child, sub_name, new_conv)
                    new_conv._torch_forward = new_conv.forward
                    new_conv.forward = types.MethodType(lora_forward, new_conv)

                elif isinstance(sub_child, LoRACompatibleLinear):
                    in_features = sub_child.in_features
                    out_features = sub_child.out_features
                    bias = sub_child.bias

                    new_linear = nn.Linear(in_features, out_features, bias=bias is not None)

                    new_linear.weight.data = sub_child.weight.data.clone().to(sub_child.weight.data.device)
                    if bias is not None:
                        new_linear.bias.data = sub_child.bias.data.clone().to(sub_child.bias.data.device)
                    setattr(child, sub_name, new_linear)
                    new_linear._torch_forward = new_linear.forward
                    new_linear.forward = types.MethodType(lora_forward, new_linear)

                replace_lora_layers(sub_child, full_name)



class CustomizedExit(Exception):
    pass

class WrappingModelForDumpData(torch.nn.Module):
    def __init__(self, model, register_name):
        super(WrappingModelForDumpData, self).__init__()
        self.call_count = 0
        self.inner_model = model
        self.register_name = register_name
        self.dump_data_folder = g_args.dump_data_folder
        os.makedirs(self.dump_data_folder, exist_ok=True)

    def forward(self, *args, **kwargs):
        # dump module input
        torch.save({
            "args" : args,
            "kwargs" : kwargs
            },
            os.path.join(self.dump_data_folder, self.register_name + "_" + str(self.call_count) + ".pt")
        )
        #
        if self.register_name == 'unet':
            self.call_count = self.call_count + 1
            if self.call_count % g_args.n_steps == 0 and self.call_count != 0:
                print("save input number:", self.call_count)
                raise CustomizedExit
            else:
                return self.inner_model(*args, **kwargs)
        else:
            self.call_count = self.call_count + 1
            raise CustomizedExit

    def __getattr__(self, name):
        if name in self.__dict__.keys():
            return self.__dict__[name]
        if name in self._modules.keys():
            return self._modules[name]
        return getattr(self.inner_model, name)

class WrappingModelForExtendInterface(torch.nn.Module):
    def __init__(self, model):
        super(WrappingModelForExtendInterface, self).__init__()
        self.inner_model = model

    def forward(self, data):
        return self.inner_model(*data[0][0], **data[0][1])

    def __getattr__(self, name):
        if name in self.__dict__.keys():
            return self.__dict__[name]
        if name in self._modules.keys():
            return self._modules[name]
        return getattr(self.inner_model, name)

class DumpDatasetFrom(Dataset):
    def __init__(self, module_name):
        self.data_list = get_files_with_prefix(g_args.dump_data_folder, module_name)

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        dump_data = torch.load(self.data_list[index])
        return ((dump_data['args'], dump_data['kwargs']),)

def get_files_with_prefix(directory, prefix):
    files_with_prefix = []
    try:
        for filename in os.listdir(directory):
            if filename.startswith(prefix):
                files_with_prefix.append(os.path.join(directory, filename))
    except FileNotFoundError:
        print(f"The directory {directory} does not exist")
    return files_with_prefix

def dump_input_data(module_name, dump_pipe, prompts_for_calib):
    org_module = dump_pipe.__dict__[module_name]
    dump_pipe.__dict__[module_name] = WrappingModelForDumpData(dump_pipe.__dict__[module_name], module_name)
    for prompt in prompts_for_calib:
        try:
            get_image_by_prompt(prompt, dump_pipe)
        except CustomizedExit:
            pass
    dump_pipe.__dict__[module_name] = org_module

def get_dataset_prompts(cocos_file_path):
    # Read prompts from a file and return as a list of dictionaries
    prompts = []
    with open(cocos_file_path, 'r') as f:
        lines = f.readlines()
        for line in lines:
            arr = line.split("\t")
            prompts.append(arr[2])
    prompts = prompts[1:]
    return prompts

def setup_seed():
    seed = g_args.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

@torch.no_grad()
def quant_module(pipe, module_name, quant_config):
    dataloader = DumpDatasetFrom(module_name)
    model = WrappingModelForExtendInterface(pipe.__dict__[module_name])
    replace_lora_layers(model)
    if g_args.apply_smoothquant:
        cache_act_scales = None
        cache_act_scales = smoothquant.calibrate_smoothquant(model, dataloader)
        smoothquant.apply_smoothquant(model, cache_act_scales, EXCLUDE_LAYERS, g_args.alpha)
    quant_config = replace(quant_config, exclude=EXCLUDE_LAYERS)
    quantizer = ModelQuantizer(quant_config)
    quant_model = quantizer.quantize_model(model, dataloader)
    pipe.__dict__[module_name] = quant_model.inner_model

def get_depth_map(image):
    image = feature_extractor(images=image, return_tensors="pt").pixel_values.to(device)
    # with torch.no_grad(), torch.autocast("cuda"):
    with torch.no_grad(), torch.autocast("cuda"):
        depth_map = depth_estimator(image).predicted_depth

    depth_map = torch.nn.functional.interpolate(
        depth_map.unsqueeze(1),
        size=(1024, 1024),
        mode="bicubic",
        align_corners=False,
    )
    depth_min = torch.amin(depth_map, dim=[1, 2, 3], keepdim=True)
    depth_max = torch.amax(depth_map, dim=[1, 2, 3], keepdim=True)
    depth_map = (depth_map - depth_min) / (depth_max - depth_min)
    image = torch.cat([depth_map] * 3, dim=1)

    image = image.permute(0, 2, 3, 1).cpu().numpy()[0]
    image = Image.fromarray((image * 255.0).clip(0, 255).astype(np.uint8))
    return image

@torch.no_grad()
def test_coco2014_dataset(pipe):
    if not os.path.exists(g_args.save_images_dir):
        os.makedirs(g_args.save_images_dir)

    test_prompts = get_dataset_prompts(g_args.test_prompts)
    test_prompts = test_prompts[:g_args.test_size]
    idx = 0
    for prompt in test_prompts:
        print("idx:" + str(idx) + " prompt:" + str(prompt))
        image = get_image_by_prompt(prompt, pipe)
        image.save(os.path.join(g_args.save_images_dir, str(idx) + ".png"))
        with open(os.path.join(g_args.save_images_dir, str(idx) + ".txt"), 'w') as f:
            f.write(prompt)
        idx = idx + 1

def find_image_files(directory):
    image_files = []
    pattern_png = os.path.join(directory, '**', '*.png')
    png_files = glob.glob(pattern_png, recursive=True)
    image_files.extend(png_files)
    return image_files

def evaluating_coco_result():
    img_files = find_image_files(g_args.save_images_dir)
    image_numpy = []
    caption_list = []
    for img in img_files:
        image = Image.open(img)
        image_numpy.append(np.array(image, dtype=np.uint8))
        with open(img[:-3] + 'txt', 'r') as f:
            data = f.read()
            caption_list.append(data)
    from tools.clip.clip_encoder import CLIPEncoder
    from tools.fid.fid_score import compute_fid
    print("start evaluation")
    # clip score
    clip_scores = []
    clip = CLIPEncoder(device=torch.device('cpu'))
    for k in range(len(caption_list)):
        caption = caption_list[k]
        generated = Image.fromarray(image_numpy[k])
        clip_scores.append(
            100 * clip.get_clip_score(caption, generated).item()
        )

    clip_score = np.mean(clip_scores)
    print("clip_score:", clip_score)
    # fid score
    statistics_path = "./inference/text_to_image/tools/val2014.npz"
    fid = compute_fid(image_numpy, statistics_path, torch.device('cpu'))
    print("fid:", fid)
    with open(g_args.save_images_dir + "/coco_test_result.txt", "w") as f:
        f.write(str({"clip_score": clip_score, "fid": fid}))

def get_image_by_prompt(prompt, pipe):
    prompts = [prompt]
    negative_prompt = ["normal quality, low quality, worst quality, low res, blurry, nsfw, nude"]
    global latents
    # controlnet
    if g_args.controlnet_id is not None:
        if "lllyasviel/control_v11p_sd15_canny" in g_args.controlnet_id:
            # load image: input str or PIL.Image.Image
            image = load_image(g_args.input_image)
            # get canny image: the process can be modified
            image = np.array(image)
            image = cv2.Canny(image, 100, 200)
            image = image[:, :, None]
            image = np.concatenate([image, image, image], axis=2)
            image = Image.fromarray(image)
            image.save(os.path.join(g_args.saved_path, "sd15_canny_control.png"))
        elif "diffusers/controlnet-canny-sdxl-1.0" in g_args.controlnet_id:
            # load image: input str or PIL.Image.Image
            image = load_image(g_args.input_image)
            # get canny image: the process can be modified
            image = np.array(image)
            image = cv2.Canny(image, 100, 200)
            image = image[:, :, None]
            image = np.concatenate([image, image, image], axis=2)
            image = Image.fromarray(image)
            image.save(os.path.join(g_args.saved_path, "sdxl_canny_control.png"))
        elif "diffusers/controlnet-depth-sdxl-1.0" in g_args.controlnet_id:
            # load image: input str or PIL.Image.Image
            image = load_image(g_args.input_image)
            # get depth image: the process can be modified
            image = get_depth_map(image)
            image.save(os.path.join(g_args.saved_path, "sdxl_depth_control.png"))
        # generate image
        image = pipe(
            prompt=prompts,
            negative_prompt=negative_prompt * len(prompts),
            image=image,
            num_inference_steps=g_args.n_steps,
            controlnet_conditioning_scale=g_args.controlnet_conditioning_scale,
            latents=latents,
            guidance_scale=8.0
        ).images[0]
    # diffusion
    else:
        image = pipe(
            prompt=prompts,
            num_inference_steps=g_args.n_steps,
            negative_prompt=negative_prompt * len(prompts),
            latents=latents,
            guidance_scale=8.0
        ).images[0]

    return image

device = torch.device("cuda")
g_args = None
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model quantization and evaluation script.")
    # Define command line arguments with help text
    parser.add_argument("--seed", type=int, default=2023, help="Random seed for reproducibility.")
    parser.add_argument("--dump_data_folder", default="coco2014_calib_data", type=str, help="Folder path to store dumped input data.")
    parser.add_argument("--load", action="store_true", help="Load a pre-exported model for inference.")
    parser.add_argument("--float", action="store_true", help="Perform inference using floating-point precision without quantization.")
    parser.add_argument("--export", action="store_true", help="Export the quantized model after quantization.")
    parser.add_argument("--saved_path", default="./", type=str, help="Folder path to store quantized models.")
    parser.add_argument("--test", action="store_true", help="Run coco2014 test dataset.")
    parser.add_argument("--apply_smoothquant", action="store_true", help="do smoothquant for linear like")
    parser.add_argument("--alpha", type=float, default=0.9, help="parameters of smoothquant,the value is between 0 and 1.")
    parser.add_argument("--prompt", type=str, default="", help="a prompt string to gennerate a image")
    parser.add_argument("--using_cache_input_data", action="store_true", help="Use the previous cached dump input data.")
    parser.add_argument("--calib_prompts", type=str, default="", help="The file path of prompts for calibration.")
    parser.add_argument("--test_prompts", type=str, default="", help="The file path of prompts for test.")
    parser.add_argument("--n_steps", type=int, default=20, help="Number of steps for dumping input data during calibration.")
    parser.add_argument("--model_name", type=str, default="sdxl", help="Name of the model to be exported.")
    parser.add_argument("--model_id", type=str, default="stabilityai/stable-diffusion-xl-base-1.0", help="Model id from the diffusers.")
    # controlnet_id: only support [lllyasviel/control_v11p_sd15_canny, diffusers/controlnet-canny-sdxl-1.0, diffusers/controlnet-depth-sdxl-1.0], and model_id mush match controlnet_id if controlnet_id is set.
    parser.add_argument("--controlnet_id", type=str, default=None, help="The controlnet from the diffusers.")
    parser.add_argument("--save_images_dir", type=str, default="test_coco2014_result", help="Dir for save images.")
    parser.add_argument("--quant_scheme",
                        help="Supported quant_scheme in the script. \
                            If there is no suitable quantization strategy among the options, \
                            users can customize the quantization configuration according to their own needs. \
                            If None, the model will be quantized by float16.",
                        default=None,
                        choices=["w_fp8_a_fp8", "w_int8_per_tensor_sym", "w_int8_a_int8", None]
                        )
    parser.add_argument("--calib_size", type=int, default=500, help="Number of steps for dumping input data during calibration.")
    parser.add_argument("--test_size", type=int, default=5000, help="Number of steps for dumping input data during calibration.")
    parser.add_argument("--input_image", type=str, default="https://huggingface.co/datasets/hf-internal-testing/diffusers-images/resolve/main/sd_controlnet/hf-logo.png",
                        help="The image of constraint to guide the diffusion process in controlnet.")
    parser.add_argument("--controlnet_conditioning_scale", type=float, default=0.5, help="The outputs of the ControlNet are multiplied by the scale  \
                        before they are added to the residual in the original unet. Recommend 0.5 for good generalization.")

    parser.add_argument("--print_debug_info", action="store_true", help="print some debug information.")
    g_args = parser.parse_args()

    setup_seed()

    # sdxl controlnet
    if g_args.controlnet_id is not None:
        if 'lllyasviel/control_v11p_sd15_canny' in g_args.controlnet_id:
            controlnet = ControlNetModel.from_pretrained(
                g_args.controlnet_id,  # 'lllyasviel/control_v11p_sd15_canny'
                torch_dtype=torch.float16
            )
            pipe = StableDiffusionControlNetPipeline.from_pretrained(
                g_args.model_id,  # "stabilityai/stable-diffusion-xl-base-1.0"
                controlnet=controlnet,
                torch_dtype=torch.float16,
            )
            pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
            pipe.enable_model_cpu_offload()
        elif 'diffusers/controlnet-canny-sdxl-1.0' in g_args.controlnet_id:
            controlnet = ControlNetModel.from_pretrained(
                g_args.controlnet_id,  # 'diffusers/controlnet-canny-sdxl-1.0'
                torch_dtype=torch.float16
            )
            vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
            pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
                g_args.model_id,  # "stabilityai/stable-diffusion-xl-base-1.0"
                controlnet=controlnet,
                vae=vae,
                torch_dtype=torch.float16,
            )
        elif 'diffusers/controlnet-depth-sdxl-1.0' in g_args.controlnet_id:
            depth_estimator = DPTForDepthEstimation.from_pretrained("Intel/dpt-hybrid-midas").to(device)
            feature_extractor = DPTFeatureExtractor.from_pretrained("Intel/dpt-hybrid-midas")
            controlnet = ControlNetModel.from_pretrained(
                g_args.controlnet_id,  # "diffusers/controlnet-depth-sdxl-1.0"
                variant="fp16",
                use_safetensors=True,
                torch_dtype=torch.float16,
            )
            vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
            pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
                g_args.model_id,  # "stabilityai/stable-diffusion-xl-base-1.0
                controlnet=controlnet,
                vae=vae,
                variant="fp16",
                use_safetensors=True,
                torch_dtype=torch.float16,
            )
            pipe.enable_model_cpu_offload()
        else:
            raise ValueError(f"Controlnet {g_args.controlnet_id} is not supported. Only support diffusers/controlnet-canny-sdxl-1.0 and diffusers/controlnet-depth-sdxl-1.0")
    # stable diffusion
    else:

        pipe = DiffusionPipeline.from_pretrained(
            g_args.model_id,
            torch_dtype=torch.float16,
            variant="fp16" ,
            use_safetensors=True,
        )

    pipe.to(device)
    if g_args.float:
        prompt = "A cute cat run in city."
        image = get_image_by_prompt(prompt, pipe)
        image.save("orgin_sdxl_example.png")

    elif g_args.load:
        wrapping_model = WrappingModelForExtendInterface(pipe.unet)
        json_path = os.path.join(g_args.saved_path, g_args.model_name + ".json")
        safetensors_path = os.path.join(g_args.saved_path, g_args.model_name + ".safetensors")
        wrapping_model = load_params(wrapping_model, json_path=json_path, safetensors_path=safetensors_path)
        pipe.unet = wrapping_model.inner_model
    else:
        module_name = "unet"
        if not g_args.using_cache_input_data:
            prompts_for_calib = get_dataset_prompts(g_args.calib_prompts)
            prompts_for_calib = prompts_for_calib[:g_args.calib_size]
            dump_input_data(module_name, pipe, prompts_for_calib)

        layer_type_quant_config = {}
        if g_args.quant_scheme == 'w_fp8_a_fp8':
            FP8_PER_TENSOR_SPEC = QuantizationSpec(dtype=Dtype.fp8_e4m3, qscheme=QSchemeType.per_tensor, observer_cls=PerTensorMinMaxObserver, is_dynamic=False)
            config = QuantizationConfig(weight=FP8_PER_TENSOR_SPEC, input_tensors=FP8_PER_TENSOR_SPEC)
        elif g_args.quant_scheme == 'w_int8_per_tensor_sym':
            INT8_PER_TENSOR_SPEC = QuantizationSpec(dtype=Dtype.int8, qscheme=QSchemeType.per_tensor, observer_cls=PerTensorMinMaxObserver, symmetric=True, scale_type=ScaleType.float, round_method=RoundType.half_even, is_dynamic=False)
            config = QuantizationConfig(weight=INT8_PER_TENSOR_SPEC)
        elif g_args.quant_scheme == 'w_int8_a_int8':
            CONV_WEIGHT_SPEC = QuantizationSpec(dtype=Dtype.int8, qscheme=QSchemeType.per_channel, observer_cls=PerChannelMinMaxObserver, symmetric=True, scale_type=ScaleType.float, round_method=RoundType.half_even, ch_axis=0, is_dynamic=False)
            CONV_INPUT_SPEC = QuantizationSpec(dtype=Dtype.int8, qscheme=QSchemeType.per_tensor, observer_cls=CustomPercentileObserver, symmetric=True, scale_type=ScaleType.float, round_method=RoundType.half_even, is_dynamic=False)
            ConvConfig = QuantizationConfig(weight=CONV_WEIGHT_SPEC, input_tensors=CONV_INPUT_SPEC)
            LINEAR_WEIGHT_SPEC = QuantizationSpec(dtype=Dtype.int8, qscheme=QSchemeType.per_channel, observer_cls=PerChannelMinMaxObserver, symmetric=True, scale_type=ScaleType.float, round_method=RoundType.half_even, ch_axis=0, is_dynamic=False)
            LINEAR_INPUT_SPEC = QuantizationSpec(dtype=Dtype.int8, qscheme=QSchemeType.per_tensor, observer_cls=CustomPercentileObserver, symmetric=True, scale_type=ScaleType.float, round_method=RoundType.half_even, is_dynamic=False)
            config = QuantizationConfig(weight=LINEAR_WEIGHT_SPEC, input_tensors=LINEAR_INPUT_SPEC)
            layer_type_quant_config = {torch.nn.Conv2d: ConvConfig}
        else:
            config = None
        quant_config = Config(global_quant_config=config, layer_type_quant_config=layer_type_quant_config)

        quant_module(
            pipe,
            module_name,
            quant_config
        )

        if g_args.print_debug_info:
            model_name = g_args.model_id.replace("/", "_")
            with open(f"{model_name}.txt", "w") as f:
                f.write(str(pipe.__dict__[module_name]))

        if g_args.export:
            dataloader = DumpDatasetFrom(module_name)
            input_data = dataloader.__getitem__(0)
            from quark.torch import save_params
            save_params(pipe.__dict__[module_name], model_type=g_args.model_name, export_dir=g_args.saved_path)

    if len(g_args.prompt.strip()) != 0:
        image = get_image_by_prompt(g_args.prompt, pipe)
        save_name = g_args.prompt.replace(" ", "_").replace(".", "_")
        image.save(os.path.join(g_args.saved_path, save_name + ".png"))

    if g_args.test:
        test_coco2014_dataset(pipe)
        evaluating_coco_result()
