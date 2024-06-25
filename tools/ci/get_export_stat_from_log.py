#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse
from pathlib import Path
import re
import pandas as pd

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

# 24-06-20 only Facebook_Opt_125m and 8 cfg allow
# use list of tuple
export_onnx_list = [
    ('Facebook_Opt_125m', 'W_UInt4_A_Bfloat16_Per_Group_Asym'),
    ('Facebook_Opt_125m', 'W_Int4_Per_Group_Sym'),
    ('Facebook_Opt_125m', 'W_Int4_Per_Channel_Sym'),
    ('Facebook_Opt_125m', 'W_Int8_A_Int8_Per_Tensor_Sym'),
    ('Facebook_Opt_125m', 'W_FP8_A_FP8_O_FP8'),
    ('Facebook_Opt_125m', 'W_FP8_A_FP8_KV_Cache_FP8'),
    ('Facebook_Opt_125m', 'W_UInt4_Per_Group_Asym_with_SmoothQuant'),
    ('Facebook_Opt_125m', 'W_UInt4_Per_Group_Asym_with_AWQ')
]

# 24-05-23 only Meta_Llama_2_7b and 3 cfg allow
export_safetensors_list = [
    ('Meta_Llama_2_7b', 'W_Int4_Per_Group_Sym'),
    ('Meta_Llama_2_7b', 'W_FP8_A_FP8_O_FP8'),
    ('Meta_Llama_2_7b', 'W_FP8_A_FP8_KV_Cache_FP8')
]

ret_cols = ['model', 'config', 'onnx', 'safetensors']
result_df = pd.DataFrame(columns=ret_cols)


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
    # onnx check
    for md, cfg in export_onnx_list:
        # init with default 'N/A'
        result = {i: 'N/A' for i in ret_cols}
        tgt = Path(f"{log_dir}/{md}_{cfg}.log")
        if tgt.is_file():
            with open(tgt) as f:
                ctx = f.read()
            r_onnx = get_onnx_stat(ctx)
            result.update({'model': md, 'config': cfg, 'onnx': r_onnx})
            result_df.loc[len(result_df)] = result
        else:
            print(f"file not found {tgt}")
            continue
    # safetensors check
    for md, cfg in export_safetensors_list:
        # init with default 'N/A'
        result = {i: 'N/A' for i in ret_cols}
        tgt = Path(f"{log_dir}/{md}_{cfg}.log")
        if tgt.is_file():
            with open(tgt) as f:
                ctx = f.read()
            r_st = get_safetensors_stat(ctx)
            # for dumplicated model & cfg appeared in future, check it.
            has_index = result_df.index[(result_df['model'] == md) & (result_df['config'] == cfg)]
            if has_index.to_list() == []:
                result.update({'model': md, 'config': cfg, 'safetensors': r_st})
                result_df.loc[len(result_df)] = result
            else:
                tmp_idx = has_index.to_list()[0]
                tmp_data = result_df.loc[tmp_idx].to_dict()
                tmp_data.update({'model': md, 'config': cfg, 'safetensors': r_st})
                result_df.loc[tmp_idx] = tmp_data
        else:
            print(f"file not found {tgt}")
            continue

    result_df.to_markdown(output, index=False)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Process log files in a directory.")
    parser.add_argument("log_dir", help="Path to the directory containing log files")
    parser.add_argument("output", help="markdown output")
    args = parser.parse_args()
    log_dir = args.log_dir
    output_csv = args.output
    convertor(log_dir, output_csv)
