#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import os
import sys
# log file path
log_file = sys.argv[1] if sys.argv[1] is not None else './output.log'

# split key
split_keyword = "Used arguments:"

# successful condition
successful_condition = "quant successfully"
# check whether log file exist
if not os.path.exists(log_file):
    print(f"The file {log_file} does not exist.")
    exit()


total_model_num = 0
error_model_num = 0
with open(log_file, 'r') as file:
    content = file.read()
    sections = content.split(split_keyword)
    sections = sections[1:]
    for i, section in enumerate(sections):
        total_model_num += 1
        # NOTE may change
        model_name = section.splitlines()[0].split("'")[3]
        if successful_condition not in section:
            error_model_num += 1
            output_file = model_name + ".txt"
            with open(output_file, 'w') as output:
                output.write(split_keyword + section)
            print("index: ", error_model_num, "name:", model_name, " save log to:", output_file)

    print("Total model:", total_model_num, " and amond them ", error_model_num, " model failed")
