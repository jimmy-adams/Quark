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
        if successful_condition not in section:
            error_model_num += 1
            output_file = os.path.join(output_dir, model_name + ".txt")
            with open(output_file, "w") as output:
                output.write(split_keyword + section)
            print("index: ", error_model_num, "name:", model_name, " save log to:", output_file)

    print("Total model:", total_model_num, " and amond them ", error_model_num, " model failed")
