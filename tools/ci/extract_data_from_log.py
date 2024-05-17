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

df = pd.DataFrame(index=model_list, columns=format_title_list)


def extract_numbers(line):
    match = re.search(r"Perplexity: (\d+\.\d+)", line)
    if match:
        return float(match.group(1))
    return None


def convertor(log_dir, output_csv):
    for md in model_list:
        for fmt in format_title_list:
            tgt = Path(f"{log_dir}/{md}_{fmt}.log")
            if tgt.is_file():
                with open(tgt) as f:
                    ctx = f.read()
                number = extract_numbers(ctx)
                if number is not None:
                    df.at[md, fmt] = f"{number:.6f}"
            else:
                print(f"Not found {tgt}")
    print(df)
    df.to_csv(output_csv)
    print(f"Success to export: {output_csv}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Process log files in a directory.")
    parser.add_argument("log_dir", help="Path to the directory containing log files")
    parser.add_argument("output", help="csv output")
    args = parser.parse_args()
    log_dir = args.log_dir
    output_csv = args.output
    convertor(log_dir, output_csv)
