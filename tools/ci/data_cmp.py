#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import pandas as pd
import argparse
import decimal
import pathlib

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


def calc_rate(num_a, num_b):
    # ppl higher is better
    # num_b means newer, num_a means baseline.

    num_a = decimal.Decimal(num_a)
    num_b = decimal.Decimal(num_b)

    th_inc = decimal.Decimal('0.00001')
    th_dec = decimal.Decimal('-0.00001')

    # precision keep 6
    # decimal.getcontext().prec = 6
    result = (num_b - num_a) / num_a

    # unexpected
    if result >= th_inc:
        msg = f"{result:.6f} > {th_inc}"
    # improved
    elif result <= th_dec:
        msg = f"{result:.6f} < {th_dec}"
    else:
        msg = "-"
    return msg

def data_cmp(golden_file, curr_file, output):
    golden_file = pathlib.Path(golden_file)
    curr_file = pathlib.Path(curr_file)

    df_gold = pd.read_csv(golden_file, index_col=0)
    df_curr = pd.read_csv(curr_file, index_col=0)

    result_df = pd.DataFrame(columns=['model', 'config', 'golden', 'current', 'msg'])

    # loop in two list and get val, then get compare rate output.
    # output firstly use log file for line context, future use xlsx.
    for model in model_list:
        for fmt in format_title_list:
            golden_data = df_gold.at[model, fmt]
            curr_data = df_curr.at[model, fmt]
            result = calc_rate(golden_data, curr_data)
            result_cmp = {'model': model, 'config': fmt, 'golden': golden_data, 'current': curr_data, 'msg': result}
            result_df.loc[len(result_df)] = result_cmp

    md_ctx = result_df.to_markdown(index=False)
    # print(md_ctx)
    with open(output , 'w') as f:
        f.write(md_ctx)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Data compare, Please use csv and ensure platform[nv rocm windows] from.')
    parser.add_argument("golden_data", help="golden data in csv")
    parser.add_argument("curr_data", help="current data in csv")
    parser.add_argument("diff_output", help="compare result markdown file")

    args = parser.parse_args()
    diff_output = args.diff_output
    olddata = args.golden_data
    newdata = args.curr_data

    data_cmp(olddata, newdata, diff_output)
