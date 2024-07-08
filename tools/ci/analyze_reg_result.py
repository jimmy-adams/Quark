#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse
import decimal
import os
import re
import pandas as pd
import pathlib
from pathlib import Path

model_list = ["Facebook_Opt_125m", "Qwen_Qwen1.5-0.5B", "Meta_Llama_2_7b", "Meta_Llama_3_8B"]

quant_config_list = [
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
    ('Facebook_Opt_125m', 'W_UInt4_A_Bfloat16_Per_Group_Asym'),
    ('Facebook_Opt_125m', 'W_Int4_Per_Group_Sym'),
    ('Facebook_Opt_125m', 'W_Int4_Per_Channel_Sym'),
    ('Facebook_Opt_125m', 'W_Int8_A_Int8_Per_Tensor_Sym'),
    ('Facebook_Opt_125m', 'W_FP8_A_FP8_O_FP8'),
    ('Facebook_Opt_125m', 'W_FP8_A_FP8_KV_Cache_FP8'),
    ('Facebook_Opt_125m', 'W_UInt4_Per_Group_Asym_with_SmoothQuant'),
    ('Facebook_Opt_125m', 'W_UInt4_Per_Group_Asym_with_AWQ')
]

export_safetensors_list = [
    ('Meta_Llama_2_7b', 'W_Int4_Per_Group_Sym'),
    ('Meta_Llama_2_7b', 'W_FP8_A_FP8_O_FP8'),
    ('Meta_Llama_2_7b', 'W_FP8_A_FP8_KV_Cache_FP8')
]

def search_ppl(line):
    match = re.search(r"Perplexity: (\d+\.\d+)", line)
    if match:
        return float(match.group(1))
    return None

def get_accs_from_log(log_dir, output_csv):
    df = pd.DataFrame(index=model_list, columns=quant_config_list)
    for md in model_list:
        for fmt in quant_config_list:
            tgt = Path(f"{log_dir}/{md}_{fmt}.log")
            if tgt.is_file():
                with open(tgt) as f:
                    ctx = f.read()
                number = search_ppl(ctx)
                if number is not None:
                    df.at[md, fmt] = f"{number:.6f}"
            else:
                print(f"Not found {tgt}")
    # print(df)
    df.to_csv(output_csv)
    print(f"Success to get_acc_from_log, result file is: {output_csv}")

def search_cost_time(line):
    match = re.search(r"Time elapsed: ([0-9\:]+)", line)
    if match:
        return match.group(1)
    return None

def compare_single_acc(num_a, num_b):
    # ppl higher is better
    # num_b means newer, num_a means baseline.

    num_a = decimal.Decimal(num_a)
    num_b = decimal.Decimal(num_b)

    th_inc = decimal.Decimal('0.00001')
    th_dec = decimal.Decimal('-0.00001')

    # precision keep 6
    if not num_b.is_nan():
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
    else:
        msg = 'ERROR'
    return msg

def compare_accs(golden_file, curr_file, log_dir, output):
    golden_file = pathlib.Path(golden_file)
    curr_file = pathlib.Path(curr_file)

    df_gold = pd.read_csv(golden_file, index_col=0)
    df_curr = pd.read_csv(curr_file, index_col=0)

    result_df = pd.DataFrame(columns=['model', 'config', 'golden', 'current', 'msg', 'duration'])
    err_overview_df = pd.DataFrame(columns=['model', 'config', 'golden', 'current', 'msg', 'duration'])
    acc_diff_df = pd.DataFrame(columns=['model', 'config', 'golden', 'current', 'msg', 'duration'])

    # loop in two list and get val, then get compare rate output.
    # output firstly use log file for line context, future use xlsx.
    error_count = 0
    acc_diff_count = 0
    for model in model_list:
        for fmt in quant_config_list:
            tgt = pathlib.Path(f"{log_dir}/{model}_{fmt}.log")
            if tgt.is_file():
                with open(tgt) as f:
                    ctx = f.read()
                date_str = search_cost_time(ctx)
            else:
                print(f"Not found {tgt}")
                continue

            golden_data = df_gold.at[model, fmt]
            curr_data = df_curr.at[model, fmt]
            compared_result = compare_single_acc(golden_data, curr_data)
            compared_line = {'model': model, 'config': fmt, 'golden': golden_data, 'current': curr_data, 'msg': compared_result, 'duration': date_str}
            result_df.loc[len(result_df)] = compared_line
            if compared_result == 'ERROR':
                error_count += 1
                err_overview_df.loc[len(err_overview_df)] = compared_line
            elif compared_result != "-":
                acc_diff_count += 1
                acc_diff_df.loc[len(acc_diff_df)] = compared_line
    md_ctx = result_df.to_markdown(index=False)
    print(f"Success to compare_accs, compared acc file is: {output}")
    # print(md_ctx)
    with open(output , 'w') as f:
        f.write(md_ctx)
    return error_count, err_overview_df, acc_diff_count, acc_diff_df

def search_onnx_state(line):
    match = re.search(r"Quantized onnx model exported to [^ ]+ successfully.", line)
    if match:
        return True
    return False

def search_safetensors_state(line):
    match = re.search(r"Quantized model exported to output_dir successfully.", line)
    if match:
        return True
    return False

def update_export_safetensor_df(export_safetensor_df, result, md, cfg, safetensors_state):
    has_index = export_safetensor_df.index[(export_safetensor_df['model'] == md) & (export_safetensor_df['config'] == cfg)]
    if has_index.to_list() == []:
        result.update({'model': md, 'config': cfg, 'safetensors': safetensors_state})
        export_safetensor_df.loc[len(export_safetensor_df)] = result
    else:
        tmp_idx = has_index.to_list()[0]
        tmp_data = export_safetensor_df.loc[tmp_idx].to_dict()
        tmp_data.update({'model': md, 'config': cfg, 'safetensors': safetensors_state})
        export_safetensor_df.loc[tmp_idx] = tmp_data
    return export_safetensor_df

def get_export_state_from_log(log_dir, output):
    ret_cols = ['model', 'config', 'onnx', 'safetensors']
    result_df = pd.DataFrame(columns=ret_cols)
    err_overview_df = pd.DataFrame(columns=ret_cols)
    # onnx check
    onnx_err_count = 0
    for md, cfg in export_onnx_list:
        # init with default 'N/A'
        result = {i: 'N/A' for i in ret_cols}
        tgt = Path(f"{log_dir}/{md}_{cfg}.log")
        if tgt.is_file():
            with open(tgt) as f:
                ctx = f.read()
            r_onnx = search_onnx_state(ctx)
            result.update({'model': md, 'config': cfg, 'onnx': r_onnx})
            result_df.loc[len(result_df)] = result
            if r_onnx is False:
                onnx_err_count += 1
                err_overview_df.loc[len(err_overview_df)] = result
        else:
            print(f"file not found {tgt}")
            result.update({'model': md, 'config': cfg, 'onnx': False})
            result_df.loc[len(result_df)] = result
            onnx_err_count += 1
            err_overview_df.loc[len(err_overview_df)] = result
            continue
    # safetensors check
    safetensors_err_count = 0
    for md, cfg in export_safetensors_list:
        # init with default 'N/A'
        result = {i: 'N/A' for i in ret_cols}
        tgt = Path(f"{log_dir}/{md}_{cfg}.log")
        if tgt.is_file():
            with open(tgt) as f:
                ctx = f.read()
            safetensors_state = search_safetensors_state(ctx)
            result_df = update_export_safetensor_df(result_df, result, md, cfg, safetensors_state)
            if safetensors_state is False:
                safetensors_err_count += 1
                err_overview_df = update_export_safetensor_df(err_overview_df, result, md, cfg, safetensors_state)
        else:
            print(f"file not found {tgt}")
            safetensors_err_count += 1
            safetensors_state = False
            result_df = update_export_safetensor_df(result_df, result, md, cfg, safetensors_state)
            err_overview_df = update_export_safetensor_df(err_overview_df, result, md, cfg, safetensors_state)
            continue

    result_df.to_markdown(output, index=False)
    print(f"Success to get_export_state_from_log, export state file is: {output}")
    return onnx_err_count, safetensors_err_count, err_overview_df

def get_overview_result(quant_err_count, quant_err_overview_df, onnx_err_count, safetensors_err_count, export_err_overview_df, quant_diff_count, quant_diff_df, overview_csv):
    quant_total_case = len(model_list) * len(quant_config_list)
    onnx_total_case = len(export_onnx_list)
    safetensors_case = len(export_safetensors_list)
    case_num_data = {
        '': ['Total Case', 'Passed Case', 'Failed Case'],
        'Quant': [quant_total_case, quant_total_case - quant_err_count, quant_err_count],
        'Export ONNX': [onnx_total_case, onnx_total_case - onnx_err_count, onnx_err_count],
        'Export Safetensors': [safetensors_case, safetensors_case - safetensors_err_count, safetensors_err_count]
    }
    case_num_df = pd.DataFrame(case_num_data)
    markdown_str = ''
    markdown_str += case_num_df.to_markdown(index=False) + '\n\n'
    if quant_err_count != 0 or onnx_err_count != 0 or safetensors_err_count != 0:
        markdown_str += "The failed cases are:\n"
        if quant_err_count != 0:
            markdown_str += quant_err_overview_df.to_markdown(index=False) + '\n'
        if onnx_err_count != 0 or safetensors_err_count != 0:
            markdown_str += export_err_overview_df.to_markdown(index=False) + '\n'
    if quant_diff_count != 0:
        markdown_str += "These quant cases have different ppl compared with golden:\n"
        markdown_str += quant_diff_df.to_markdown(index=False) + '\n'
    with open(overview_csv, 'w', encoding='utf-8') as file:
        file.write(markdown_str)
    print(f"Success to get_overview_result, overview result file is: {overview_csv}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Analyze Regression Test Results.")
    parser.add_argument("log_dir", help="Path of regression log files.")
    parser.add_argument("output_dir", help="Path to store statistical results files.")
    parser.add_argument("golden_file", help="Golden data file in CSV format.")
    args = parser.parse_args()
    log_dir = args.log_dir
    current_acc_csv = os.path.join(args.output_dir, "result.csv")
    golden_acc_csv = args.golden_file
    compared_acc_result = os.path.join(args.output_dir, "compared_result.md")
    export_state_csv = os.path.join(args.output_dir, "export_result.md")
    overview_csv = os.path.join(args.output_dir, "overview.md")
    get_accs_from_log(log_dir, current_acc_csv)
    quant_err_count, quant_err_overview_df, quant_diff_count, quant_diff_df = compare_accs(golden_acc_csv, current_acc_csv, log_dir, compared_acc_result)
    onnx_err_count, safetensors_err_count, export_err_overview_df = get_export_state_from_log(log_dir, export_state_csv)
    get_overview_result(quant_err_count, quant_err_overview_df, onnx_err_count, safetensors_err_count, export_err_overview_df, quant_diff_count, quant_diff_df, overview_csv)
