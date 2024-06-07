#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse
from pathlib import Path
import re
import pandas as pd
import sys

model_list = ["Facebook_Opt_125m", "Qwen_Qwen1.5-0.5B", "Meta_Llama_2_7b", "Meta_Llama_3_8B"]

format_title_list = [
    'Without_Quantization', \
    # 'W_UInt4_Per_Group_Asym', \
    'W_UInt4_A_Bfloat16_Per_Group_Asym', \
    'W_Int4_Per_Group_Sym', \
    'W_Int4_Per_Channel_Sym', \
    'W_Int8_A_Int8_Per_Tensor_Sym_Dynamic', \
    'W_Int8_A_Int8_Per_Tensor_Sym', \
    'W_FP8_A_FP8_O_FP8', \
    'W_FP8_A_FP8_KV_Cache_FP8', \
    # 'Only_W_FP8_A_FP8', \
    # 'Only_KV_Cache_FP8', \
    'W_UInt4_Per_Group_Asym_with_SmoothQuant', \
    'W_UInt4_Per_Group_Asym_with_GPTQ', \
    'W_UInt4_Per_Group_Asym_with_AWQ'
]

export_onnx_list = [
    'W_UInt4_A_Bfloat16_Per_Group_Asym',
    'W_Int4_Per_Group_Sym',
    'W_Int4_Per_Channel_Sym',
    'W_Int8_A_Int8_Per_Tensor_Sym',
    'W_FP8_A_FP8_O_FP8',
    'W_FP8_A_FP8_KV_Cache_FP8',
    'W_UInt4_Per_Group_Asym_with_SmoothQuant',
    'W_UInt4_Per_Group_Asym_with_AWQ'
]

# 24-05-23 only llama model allow this.
export_safetensors_list = [
    'W_Int4_Per_Group_Sym',
    'W_FP8_A_FP8_O_FP8',
    'W_FP8_A_FP8_KV_Cache_FP8'
]

result_df = pd.DataFrame(columns=['model', 'config', 'onnx', 'safetensors'])


def get_onnx_stat(line):
    match = re.search(r"Quantized onnx model exported to [^ ]+ successfully.", line)
    if match:
        return True
    return False

def get_safetensors_stat(line):
    match = re.search(r"Quantized model exported to output_dir successfully.", line)
    if match:
        return True
    return False


def convertor(log_dir, output):
    for md in model_list:
        for fmt in format_title_list:
            tgt = Path(f"{log_dir}/{md}_{fmt}.log")
            if tgt.is_file():
                with open(tgt) as f:
                    ctx = f.read()

                # onnx check
                if md == 'Facebook_Opt_125m' and fmt in export_onnx_list:
                    r_onnx = get_onnx_stat(ctx)
                else:
                    r_onnx = 'N/A'
                # safetensors check
                if md == 'Meta_Llama_2_7b' and fmt in export_safetensors_list:
                    r_st = get_safetensors_stat(ctx)
                else:
                    r_st = 'N/A'
            else:
                print(f"Not found {tgt}, exited.")
                sys.exit(2)

            result = {'model': md, 'config': fmt, 'onnx': r_onnx, 'safetensors': r_st}
            if result['onnx'] is True or result['safetensors'] is True:
                result_df.loc[len(result_df)] = result
    result_df.to_markdown(output, index=False)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Process log files in a directory.")
    parser.add_argument("log_dir", help="Path to the directory containing log files")
    parser.add_argument("output", help="markdown output")
    args = parser.parse_args()
    log_dir = args.log_dir
    output_csv = args.output
    convertor(log_dir, output_csv)
