#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("log_file", type=str, help="path to the combined timm regression log file")
parser.add_argument(
    "--output-dir",
    type=str,
    default=".",
    help="directory used to save per-model failure logs",
)
args = parser.parse_args()


# NOTE this part is used to skip model that caused by PyTorch
fx_diff_with_torch = [
    "sequencer2d_l",
    "sequencer2d_m",
    "sequencer2d_s",
    "tf_efficientnetv2_l",
    "tf_efficientnetv2_m",
    "tf_efficientnetv2_s",
    "tf_efficientnetv2_xl",
    "visformer_small",
    "vovnet57a",
    "maxvit_base_tf_224",
    "maxvit_base_tf_384",
    "maxvit_base_tf_512",
    "maxvit_large_tf_224",
    "maxvit_large_tf_384",
    "maxvit_large_tf_512",
    "maxvit_rmlp_base_rw_224",
    "maxvit_rmlp_base_rw_384",
    "maxvit_xlarge_tf_224",
    "maxvit_xlarge_tf_384",
    "maxvit_xlarge_tf_512",
    "mobileone_s4",
    "resnetv2_101",
    "resnetv2_101d",
    "resnetv2_152",
    "resnetv2_152d",
    "selecsls84",
    "efficientnetv2_l",
    "efficientnetv2_m",
    "efficientnetv2_rw_s",
    "efficientnetv2_s",
    "efficientnetv2_xl",
    "ese_vovnet57b",
    "ese_vovnet99b",
    "hardcorenas_b",
    "hrnet_w18",
    "hrnet_w18_small_v2",
    "hrnet_w18_ssld",
    "hrnet_w30",
    "hrnet_w32",
    "hrnet_w40",
    "hrnet_w44",
    "hrnet_w48",
    "hrnet_w48_ssld",
    "hrnet_w64",
    "inception_v3",
    "legacy_seresnet101",
    "legacy_seresnet152",
    "dla34",
    "dla60",
    "dla60_res2net",
    "dla102",
    "dla102x",
    "dla102x2",
    "dla169",
]

skip_failed_model = fx_diff_with_torch

# log file path
log_file = args.log_file
output_dir = args.output_dir

# split key
split_keyword = "Used arguments:"

# successful condition
successful_condition = "quant successfully"
# check whether log file exist
if not os.path.exists(log_file):
    print(f"The file {log_file} does not exist.")
    exit()

os.makedirs(output_dir, exist_ok=True)


total_model_num = 0
error_model_num = 0
with open(log_file) as file:
    content = file.read()
    sections = content.split(split_keyword)
    sections = sections[1:]
    for i, section in enumerate(sections):
        total_model_num += 1
        # NOTE may change
        model_name = section.splitlines()[0].split("'")[3]
        if successful_condition not in section and model_name not in skip_failed_model:
            error_model_num += 1
            output_file = os.path.join(output_dir, model_name + ".txt")
            with open(output_file, "w") as output:
                output.write(split_keyword + section)
            print("index: ", error_model_num, "name:", model_name, " save log to:", output_file)

    print("Total model:", total_model_num, " and amond them ", error_model_num, " model failed")

if error_model_num != 0:
    raise ValueError("Some models failed the quantization test, please check the log file: ", log_file)
