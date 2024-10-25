#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse
import decimal
import json
import os
import re
import pandas as pd
import pathlib
from pathlib import Path

# The cases of torch/language_modeling:
llm_model_list = ["Facebook_Opt_125m", "Qwen_Qwen1.5-0.5B", "Meta_Llama_2_7b", "Meta_Llama_3_8B", 'chatglm3-6b', 'Meta_Llama_3.1_8B', 'grok']

quant_config_list = [
    'Without_Quantization',
    'W_UInt4_A_Bfloat16_Per_Group_Asym',
    'W_Int4_Per_Group_Sym',
    'W_Int4_Per_Channel_Sym',
    'W_Int8_A_Int8_Per_Tensor_Sym_Dynamic',
    'W_Int8_A_Int8_Per_Tensor_Sym',
    'W_FP8_A_FP8_O_FP8',
    'W_FP8_A_FP8_KV_Cache_FP8',
    'W_UInt4_Per_Group_Asym_with_SmoothQuant',
    'W_UInt4_Per_Group_Asym_with_GPTQ',
    'W_UInt4_Per_Group_Asym_with_AWQ',
    'w_int8_a_int8_per_tensor_sym_with_rotation',
    'w_mx_fp6_e2m3_per_group_sym',
    'w_uint8_per_tensor_mse',
    'w_uint4_per_channel_asym',
    'w_uint4_per_group_sym',
    'w_int8_per_tensor_percentile',
    'w_int8_per_tensor_mse',
    'w_mx_fp4_per_group_sym',
    'w_int4_per_channel_asym',
    'w_bfp16_per_group_sym',
    'w_uint8_per_tensor_percentile',
    'w_uint4_per_channel_sym',
    'w_mx_fp6_e3m2_per_group_sym',
    'w_mx_int8_per_group_sym',
    'w_fp8_per_channel_sym',
    'w_int4_per_group_asym',
    'w_uint4_per_channel_asym_with_AWQ',
    'w_uint4_per_channel_a_int8_per_tensor_with_AWQ',
    'w_uint4_per_channel_asym_with_GPTQ',
    'w_uint4_per_group_a_int8_per_tensor_with_AWQ'
]

export_onnx_list = [
    ('Facebook_Opt_125m', 'W_UInt4_A_Bfloat16_Per_Group_Asym'),
    ('Facebook_Opt_125m', 'W_Int4_Per_Group_Sym'),
    ('Facebook_Opt_125m', 'W_Int4_Per_Channel_Sym'),
    ('Facebook_Opt_125m', 'W_Int8_A_Int8_Per_Tensor_Sym'),
    ('Facebook_Opt_125m', 'W_FP8_A_FP8_O_FP8'),
    ('Facebook_Opt_125m', 'W_FP8_A_FP8_KV_Cache_FP8'),
    ('Facebook_Opt_125m', 'W_UInt4_Per_Group_Asym_with_SmoothQuant'),
    ('Facebook_Opt_125m', 'W_UInt4_Per_Group_Asym_with_AWQ'),
    ('Facebook_Opt_125m', 'w_fp8_per_channel_sym'),
    ('Facebook_Opt_125m', 'w_int4_per_channel_asym'),
    ('Facebook_Opt_125m', 'w_int4_per_group_asym'),
    ('Facebook_Opt_125m', 'w_int8_per_tensor_mse'),
    ('Facebook_Opt_125m', 'w_int8_per_tensor_percentile'),
    ('Facebook_Opt_125m', 'w_uint4_per_channel_asym'),
    ('Facebook_Opt_125m', 'w_uint4_per_channel_sym'),
    ('Facebook_Opt_125m', 'w_uint4_per_group_sym'),
    ('Facebook_Opt_125m', 'w_uint8_per_tensor_mse'),
    ('Facebook_Opt_125m', 'w_uint8_per_tensor_percentile')
]

export_vsafetensors_list = [
    ('Meta_Llama_2_7b', 'W_Int4_Per_Group_Sym'),
    ('Meta_Llama_2_7b', 'W_FP8_A_FP8_O_FP8'),
    ('Meta_Llama_2_7b', 'W_FP8_A_FP8_KV_Cache_FP8')
]

export_qsafetensors_list = [
    ('Facebook_Opt_125m', 'W_UInt4_A_Bfloat16_Per_Group_Asym'),
    ('Facebook_Opt_125m', 'W_Int4_Per_Group_Sym'),
    ('Facebook_Opt_125m', 'W_Int4_Per_Channel_Sym'),
    ('Facebook_Opt_125m', 'W_Int8_A_Int8_Per_Tensor_Sym'),
    ('Facebook_Opt_125m', 'W_FP8_A_FP8_O_FP8'),
    ('Facebook_Opt_125m', 'W_FP8_A_FP8_KV_Cache_FP8'),
    ('Facebook_Opt_125m', 'W_UInt4_Per_Group_Asym_with_AWQ'),
    ('Qwen_Qwen1.5-0.5B', 'W_UInt4_A_Bfloat16_Per_Group_Asym'),
    ('Qwen_Qwen1.5-0.5B', 'W_Int4_Per_Group_Sym'),
    ('Qwen_Qwen1.5-0.5B', 'W_Int4_Per_Channel_Sym'),
    ('Qwen_Qwen1.5-0.5B', 'W_Int8_A_Int8_Per_Tensor_Sym'),
    ('Qwen_Qwen1.5-0.5B', 'W_FP8_A_FP8_O_FP8'),
    ('Qwen_Qwen1.5-0.5B', 'W_FP8_A_FP8_KV_Cache_FP8'),
    ('Qwen_Qwen1.5-0.5B', 'W_UInt4_Per_Group_Asym_with_AWQ'),
    ('Meta_Llama_2_7b', 'W_UInt4_A_Bfloat16_Per_Group_Asym'),
    ('Meta_Llama_2_7b', 'W_Int4_Per_Group_Sym'),
    ('Meta_Llama_2_7b', 'W_Int4_Per_Channel_Sym'),
    ('Meta_Llama_2_7b', 'W_Int8_A_Int8_Per_Tensor_Sym'),
    ('Meta_Llama_2_7b', 'W_FP8_A_FP8_O_FP8'),
    ('Meta_Llama_2_7b', 'W_FP8_A_FP8_KV_Cache_FP8'),
    ('Meta_Llama_2_7b', 'W_UInt4_Per_Group_Asym_with_AWQ'),
    ('Facebook_Opt_125m', 'w_fp8_per_channel_sym'),
    ('Facebook_Opt_125m', 'w_int4_per_channel_asym'),
    ('Facebook_Opt_125m', 'w_int4_per_group_asym'),
    ('Facebook_Opt_125m', 'w_int8_per_tensor_mse'),
    ('Facebook_Opt_125m', 'w_int8_per_tensor_percentile'),
    ('Facebook_Opt_125m', 'w_uint4_per_channel_asym'),
    ('Facebook_Opt_125m', 'w_uint4_per_channel_sym'),
    ('Facebook_Opt_125m', 'w_uint4_per_group_sym'),
    ('Facebook_Opt_125m', 'w_uint8_per_tensor_mse'),
    ('Facebook_Opt_125m', 'w_uint8_per_tensor_percentile')
]

export_gguf_list = [
    ('Meta_Llama_2_7b', 'W_UInt4_Per_Group_Asym_with_AWQ')
]

# The cases of torch/vision:
vison_model_list = ["resnet18", "mobilenetv2"]
vison_quant_type_list = ["ptq", "qat"]

# diffusers models configs
diffusers_models_configs = ["sd_v1.0#w_fp8_a_fp8", "sd_v1.0#w_int8_a_int8"]

def search_vision_top1(text):
    acc = None
    match = re.search(r'\bAcc@1 (\d+\.\d+)', text)
    if match:
        acc = match.group(1)
    else:
        print("No match vision top1 found")
    return acc

def get_vision_result(model_list, config_list, log_dir, output_csv):
    df = pd.DataFrame(index=model_list, columns=config_list)
    for model_name in model_list:
        log_file = os.path.join(log_dir, f"{model_name}.log")
        PTQ_result = None
        QAT_result = None
        if os.path.exists(log_file):
            with open(log_file, 'r') as file:
                lines = file.readlines()
                ptq_results = [line for line in lines if "* Acc@1" in line]
                if ptq_results:
                    PTQ_result = search_vision_top1(ptq_results[0])
                qat_results = sorted(ptq_results[1:])
                if qat_results:
                    QAT_result = search_vision_top1(qat_results[-1])
        else:
            print(f"vision run log {log_file} not found")
        df.at[model_name, 'ptq'] = PTQ_result
        df.at[model_name, 'qat'] = QAT_result
    df.to_csv(output_csv)

def compare_ptq_acc(num_a, num_b):
    num_a = decimal.Decimal(num_a)
    num_b = decimal.Decimal(num_b)

    if not num_b.is_nan():
        result = num_b - num_a
        if num_a == num_b:
            msg = "-"
        elif num_a > num_b:
            msg = f"drops by {result:.3f}"
        elif num_a < num_b:
            msg = f"rises by {result:.3f}"
    else:
        msg = 'ERROR'
    return msg

def compare_vision_accs(model_list, quant_config_list, golden_file, curr_file, log_dir, output):
    # ptq result should be >= golden; qat result, resnet18 should be >= golden, mobilenet should be >= golden+3
    golden_file = pathlib.Path(golden_file)
    curr_file = pathlib.Path(curr_file)

    df_gold = pd.read_csv(golden_file, index_col=0)
    df_curr = pd.read_csv(curr_file, index_col=0)
    result_df = pd.DataFrame(columns=['model', 'type', 'golden', 'current', 'diff'])
    err_overview_df = pd.DataFrame(columns=['model', 'type', 'golden', 'current', 'diff'])
    acc_diff_df = pd.DataFrame(columns=['model', 'type', 'golden', 'current', 'diff'])

    error_count = 0
    acc_diff_count = 0
    for model in model_list:
        for config in quant_config_list:
            golden_data = df_gold.at[model, config]
            curr_data = df_curr.at[model, config]
            compared_result = compare_ptq_acc(golden_data, curr_data)
            compared_line = {'model': model, 'type': config, 'golden': golden_data, 'current': curr_data, 'diff': compared_result}
            result_df.loc[len(result_df)] = compared_line
            if config == "ptq":
                if compared_result == 'ERROR' or 'drops' in compared_result:
                    error_count += 1
                    err_overview_df.loc[len(err_overview_df)] = compared_line
            if config == "qat":
                if model == 'mobilenetv2':
                    # if curr_data - df_curr.at[model, 'ptq'] < 3:
                    if curr_data < 68 or compared_result == 'ERROR':
                        error_count += 1
                        err_overview_df.loc[len(err_overview_df)] = compared_line
                    elif 'drops' in compared_result:
                        acc_diff_count += 1
                        acc_diff_df.loc[len(acc_diff_df)] = compared_line
                if model == 'resnet18':
                    if curr_data < df_curr.at[model, 'ptq'] or compared_result == 'ERROR':
                        error_count += 1
                        err_overview_df.loc[len(err_overview_df)] = compared_line
                    elif 'drops' in compared_result:
                        acc_diff_count += 1
                        acc_diff_df.loc[len(acc_diff_df)] = compared_line
    md_ctx = result_df.to_markdown(index=False)
    print(f"Success to compare_accs, compared acc file is: {output}")
    with open(output , 'w') as f:
        f.write(md_ctx)

    return error_count, err_overview_df, acc_diff_count, acc_diff_df

def extract_from_diffusers_log(log_file):
    clip_score_pattern = r"clip_score:\s*([\d.]+)"
    fid_pattern = r"fid:\s*([\d.]+)"

    with open(log_file, 'r') as file:
        log_content = file.read()

    clip_score = re.search(clip_score_pattern, log_content)
    fid = re.search(fid_pattern, log_content)

    if clip_score and fid:
        return round(float(clip_score.group(1)), 4), round(float(fid.group(1)), 4)
    else:
        return None, None

def get_diffusers_compare_values(golden_clip_score, golden_fid, curr_clip_score, curr_fid):
    result = ''
    if golden_clip_score is None or golden_fid is None or curr_clip_score is None or curr_fid is None:
        result = None
    else:
        diff_fid_ratio = (curr_fid - golden_fid) / golden_fid
        if diff_fid_ratio >= -0.01 and diff_fid_ratio <= 0.01:
            result += "- "
        else:
            result += f"fid {diff_ratio:.4f} "

        diff_cs_ratio = (curr_clip_score - golden_clip_score) / golden_clip_score
        if diff_cs_ratio >= -0.01 and diff_cs_ratio <= 0.01:
            result += "-"
        else:
            result += f"clip_score {diff_ratio:.4f}"

    return result

def compare_diffusers_accs(diffusers_golden_file, log_dir, diffusers_compared_acc):
    golden_file = pathlib.Path(diffusers_golden_file)
    df_gold = pd.read_csv(golden_file, index_col=0)

    # conv log to csv
    cols = ['model', 'config', 'golden', 'current', 'diff']

    result_df = pd.DataFrame(columns=cols)
    err_overview_df = pd.DataFrame(columns=cols)
    acc_diff_df = pd.DataFrame(columns=cols)

    error_count = 0
    acc_diff_count = 0
    for mc in diffusers_models_configs:
        curr_file = pathlib.Path(f'{log_dir}/diffusers_{mc}.log')
        if os.path.exists(curr_file):
            curr_clip_score, curr_fid = extract_from_diffusers_log(curr_file)
        else:
            print(f"diffusers run log {curr_file} not found")
            curr_clip_score, curr_fid = None, None
        model, config = mc.split('#')
        df_gold[config] = df_gold[config].apply(json.loads)
        golden_clip_score, golden_fid = df_gold[config][model]
        compared_result = get_diffusers_compare_values(golden_clip_score, golden_fid, curr_clip_score, curr_fid)
        compared_line = {'model': model, 'config': config, 'golden': [golden_clip_score, golden_fid], 'current': [curr_clip_score, curr_fid], 'diff': compared_result}
        result_df.loc[len(result_df)] = compared_line
        if compared_result is None:
            error_count += 1
            err_overview_df.loc[len(err_overview_df)] = compared_line
        else:
            if 'fid' in compared_result or 'clip_score' in compared_result:
                acc_diff_count += 1
                acc_diff_df.loc[len(acc_diff_df)] = compared_line

    md_ctx = result_df.to_markdown(index=False)
    print(f"Success to compare_accs, compared acc file is: {diffusers_compared_acc}")
    with open(diffusers_compared_acc , 'w') as f:
        f.write(md_ctx)

    return error_count, err_overview_df, acc_diff_count, acc_diff_df

def search_ppl(line):
    match = re.search(r"Perplexity: (\d+\.\d+)", line)
    if match:
        return float(match.group(1))
    return None

def get_accs_from_log(log_dir, output_csv, model_list, quant_config_list):
    df = pd.DataFrame(index=model_list, columns=quant_config_list)
    for md in model_list:
        for fmt in quant_config_list:
            tgt = Path(f"{log_dir}/{md}_{fmt}.log")
            if tgt.is_file():
                with open(tgt) as f:
                    ctx = f.read()
                number = search_ppl(ctx)
                if number is not None:
                    # remove unnecessary 0 or dot at number end
                    df.at[md, fmt] = f"{number:.6f}".rstrip('0').rstrip('.')
    df.to_csv(output_csv)
    print(f"Success to get_acc_from_log, result file is: {output_csv}")

def search_cost_time(line):
    match = re.search(r"Time elapsed: ([0-9\:]+)", line)
    if match:
        return match.group(1)
    return None

def compare_single_acc(num_a, num_b):
    # num_a means baseline, num_b means newer, num_a means baseline.
    th_inc = decimal.Decimal('0.00001')
    th_dec = decimal.Decimal('-0.00001')

    # precision keep 6
    if not pd.isna(num_b):
        num_a = decimal.Decimal(num_a)
        num_b = decimal.Decimal(num_b)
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

def compare_llm_accs(model_list, quant_config_list, golden_file, curr_file, log_dir, output):
    golden_file = pathlib.Path(golden_file)
    curr_file = pathlib.Path(curr_file)

    df_gold = pd.read_csv(golden_file, index_col=0)
    df_curr = pd.read_csv(curr_file, index_col=0)

    result_df = pd.DataFrame(columns=['model', 'config', 'golden', 'current', 'diff', 'duration'])
    err_overview_df = pd.DataFrame(columns=['model', 'config', 'golden', 'current', 'diff', 'duration'])
    acc_diff_df = pd.DataFrame(columns=['model', 'config', 'golden', 'current', 'diff', 'duration'])

    # loop in two list and get val, then get compare rate output.
    # output firstly use log file for line context, future use xlsx.
    error_count = 0
    acc_diff_count = 0
    for model in model_list:
        for fmt in quant_config_list:
            golden_data = df_gold.at[model, fmt]
            # for not exist model config value check
            if not pd.isna(golden_data):
                tgt = pathlib.Path(f"{log_dir}/{model}_{fmt}.log")
                if tgt.is_file():
                    with open(tgt) as f:
                        ctx = f.read()
                    date_str = search_cost_time(ctx)
                    curr_data = df_curr.at[model, fmt]
                else:
                    print(f"The target file {tgt} for perplexity information was not found")
                    date_str = 0
                    curr_data = pd.NA
                compared_result = compare_single_acc(golden_data, curr_data)
                compared_line = {'model': model, 'config': fmt, 'golden': golden_data, 'current': curr_data, 'diff': compared_result, 'duration': date_str}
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

def search_vsafetensors_state(line):
    match = re.search(r"VLLM adopted quantized model exported to [^ ]+ and [^ ]+ successfully.", line)
    if match:
        return True
    return False

def search_qsafetensors_state(line):
    match = re.search(r"Json-safetensors quantized model exported to [^ ]+ successfully.", line)
    if match:
        return True
    return False

def search_gguf_state(line):
    match = re.search(r"GGUF quantized model exported to [^ ]+ successfully.", line)
    if match:
        return True
    return False

def check_repeat_then_update_export_df(export_df, result, md, cfg, column_state, column_name):
    has_index = export_df.index[(export_df['model'] == md) & (export_df['config'] == cfg)]
    if has_index.to_list() == []:
        result.update({'model': md, 'config': cfg, column_name: column_state})
        export_df.loc[len(export_df)] = result
    else:
        tmp_idx = has_index.to_list()[0]
        tmp_data = export_df.loc[tmp_idx].to_dict()
        tmp_data.update({'model': md, 'config': cfg, column_name: column_state})
        export_df.loc[tmp_idx] = tmp_data
    return export_df

def get_export_state_from_log(log_dir, output):
    ret_cols = ['model', 'config', 'export onnx', 'export vllmsafetensors', 'export quarksafetensors', 'export gguf']
    result_df = pd.DataFrame(columns=ret_cols)
    err_overview_df = pd.DataFrame(columns=ret_cols)
    # validate export onnx result
    onnx_err_count = 0
    for md, cfg in export_onnx_list:
        # init with default '--'
        result = {i: '--' for i in ret_cols}
        tgt = Path(f"{log_dir}/{md}_{cfg}.log")
        if tgt.is_file():
            with open(tgt) as f:
                ctx = f.read()
            r_onnx = search_onnx_state(ctx)
            result.update({'model': md, 'config': cfg, 'export onnx': r_onnx})
            result_df.loc[len(result_df)] = result
            if r_onnx is False:
                onnx_err_count += 1
                err_overview_df.loc[len(err_overview_df)] = result
        else:
            print(f"export onnx info file not found {tgt}")
            result.update({'model': md, 'config': cfg, 'export onnx': False})
            result_df.loc[len(result_df)] = result
            onnx_err_count += 1
            err_overview_df.loc[len(err_overview_df)] = result
            continue
    # validate export vllm safetensors result
    vsafetensors_err_count = 0
    for md, cfg in export_vsafetensors_list:
        result = {i: '--' for i in ret_cols}
        tgt = Path(f"{log_dir}/{md}_{cfg}.log")
        if tgt.is_file():
            with open(tgt) as f:
                ctx = f.read()
            safetensors_state = search_vsafetensors_state(ctx)
            result_df = check_repeat_then_update_export_df(result_df, result, md, cfg, safetensors_state, 'export vllmsafetensors')
            if safetensors_state is False:
                vsafetensors_err_count += 1
                err_overview_df = check_repeat_then_update_export_df(err_overview_df, result, md, cfg, safetensors_state, 'export vllmsafetensors')
        else:
            print(f"export vsafetensors info file not found {tgt}")
            vsafetensors_err_count += 1
            safetensors_state = False
            result_df = check_repeat_then_update_export_df(result_df, result, md, cfg, safetensors_state, 'export vllmsafetensors')
            err_overview_df = check_repeat_then_update_export_df(err_overview_df, result, md, cfg, safetensors_state, 'export vllmsafetensors')
            continue
    # validate export quark safetensors result
    q_safetensors_err_count = 0
    for md, cfg in export_qsafetensors_list:
        result = {i: '--' for i in ret_cols}
        tgt = Path(f"{log_dir}/{md}_{cfg}.log")
        if tgt.is_file():
            with open(tgt) as f:
                ctx = f.read()
            safetensors_state = search_qsafetensors_state(ctx)
            result_df = check_repeat_then_update_export_df(result_df, result, md, cfg, safetensors_state, 'export quarksafetensors')
            if safetensors_state is False:
                q_safetensors_err_count += 1
                err_overview_df = check_repeat_then_update_export_df(err_overview_df, result, md, cfg, safetensors_state, 'export quarksafetensors')
        else:
            print(f"export quarksafetensors info file not found {tgt}")
            q_safetensors_err_count += 1
            safetensors_state = False
            result_df = check_repeat_then_update_export_df(result_df, result, md, cfg, safetensors_state, 'export quarksafetensors')
            err_overview_df = check_repeat_then_update_export_df(err_overview_df, result, md, cfg, safetensors_state, 'export quarksafetensors')
            continue
    # validate export gguf result
    gguf_err_count = 0
    for md, cfg in export_gguf_list:
        result = {i: '--' for i in ret_cols}
        tgt = Path(f"{log_dir}/{md}_{cfg}.log")
        if tgt.is_file():
            with open(tgt) as f:
                ctx = f.read()
            gguf_state = search_gguf_state(ctx)
            result_df = check_repeat_then_update_export_df(result_df, result, md, cfg, gguf_state, 'export gguf')
            if gguf_state is False:
                gguf_err_count += 1
                err_overview_df = check_repeat_then_update_export_df(err_overview_df, result, md, cfg, gguf_state, 'export gguf')
        else:
            print(f"export gguf info file not found {tgt}")
            gguf_err_count += 1
            gguf_state = False
            result_df = check_repeat_then_update_export_df(result_df, result, md, cfg, gguf_state, 'export gguf')
            err_overview_df = check_repeat_then_update_export_df(err_overview_df, result, md, cfg, gguf_state, 'export gguf')
            continue

    result_df.to_markdown(output, index=False)
    print(f"Success to get_export_state_from_log, export state file is: {output}")
    return onnx_err_count, vsafetensors_err_count, q_safetensors_err_count, gguf_err_count, err_overview_df

def count_non_nan_values(csv_file):
    # for rls count exclude nox exist combine.
    df = pd.read_csv(csv_file, index_col=0)
    non_nan_count = df.count().sum()
    return non_nan_count

def get_overview_result(model_list, quant_err_count, quant_err_overview_df, onnx_err_count, vsafetensors_err_count, q_safetensors_err_count, gguf_err_count, export_err_overview_df, quant_diff_count, quant_diff_df, vision_err_count, vision_err_overview_df, vision_diff_count, vision_diff_df, diffusers_err_count, diffusers_err_overview_df, diffusers_diff_count, diffusers_diff_df, overview_csv):
    quant_total_case = count_non_nan_values(args.llm_golden_file)
    onnx_total_case = len(export_onnx_list)
    vsafetensors_case = len(export_vsafetensors_list)
    qsafetensors_case = len(export_qsafetensors_list)
    gguf_case = len(export_gguf_list)
    vision_case = len(vison_model_list) * len(vison_quant_type_list)
    diffusers_case = len(diffusers_models_configs)
    case_num_data = {
        'Example Path': ['torch/language_modeling/llm_ptq', 'torch/language_modeling/llm_ptq', 'torch/language_modeling/llm_ptq', 'torch/language_modeling/llm_ptq', 'torch/language_modeling/llm_ptq', 'torch/vision', 'torch/diffusers'],
        'Case Type': ['LLM Quant', 'Export ONNX', 'Export VLLM Safetensors', 'Export Quark Safetensors', 'Export GGUF', 'PTQ&QAT', 'clip_score&fid'],
        'Total Case': [quant_total_case, onnx_total_case, vsafetensors_case, qsafetensors_case, gguf_case, vision_case, diffusers_case],
        'Passed Case': [quant_total_case - quant_err_count, onnx_total_case - onnx_err_count, vsafetensors_case - vsafetensors_err_count, qsafetensors_case - q_safetensors_err_count, gguf_case - gguf_err_count, vision_case - vision_err_count, diffusers_case - diffusers_err_count],
        'Failed Case': [quant_err_count, onnx_err_count, vsafetensors_err_count, q_safetensors_err_count, gguf_err_count, vision_err_count, diffusers_err_count]
    }
    case_num_df = pd.DataFrame(case_num_data)
    markdown_str = ''
    markdown_str += case_num_df.to_markdown(index=False) + '\n\n'
    if quant_err_count != 0 or onnx_err_count != 0 or vsafetensors_err_count != 0 or q_safetensors_err_count != 0 or gguf_err_count != 0 or vision_err_count != 0 or diffusers_err_count != 0:
        markdown_str += "The failed cases are:\n"
        if quant_err_count != 0:
            markdown_str += quant_err_overview_df.to_markdown(index=False) + '\n'
        if onnx_err_count != 0 or vsafetensors_err_count != 0 or q_safetensors_err_count != 0 or gguf_err_count != 0:
            markdown_str += export_err_overview_df.to_markdown(index=False) + '\n'
        if vision_err_count != 0:
            markdown_str += vision_err_overview_df.to_markdown(index=False) + '\n'
        if diffusers_err_count != 0:
            markdown_str += diffusers_err_overview_df.to_markdown(index=False) + '\n'
    if quant_diff_count != 0 or vision_diff_count != 0:
        markdown_str += "These quant cases have different ppl compared with golden:\n"
        if quant_diff_count != 0:
            markdown_str += quant_diff_df.to_markdown(index=False) + '\n'
        if vision_diff_count != 0:
            markdown_str += vision_diff_df.to_markdown(index=False) + '\n'
    if diffusers_diff_count != 0:
        markdown_str += "These diffusers cases have different value compared with golden:\n"
        markdown_str += diffusers_diff_df.to_markdown(index=False) + '\n'
    with open(overview_csv, 'w', encoding='utf-8') as file:
        file.write(markdown_str)
    print(f"Success to get_overview_result, overview result file is: {overview_csv}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Analyze Regression Test Results.")
    parser.add_argument("log_dir", help="Path of regression log files.")
    parser.add_argument("output_dir", help="Path to store statistical results files.")
    parser.add_argument("llm_golden_file", help="Golden data file in CSV format.")
    parser.add_argument("vision_golden_file", help="Golden data file in CSV format.")
    parser.add_argument("diffusers_golden_file", help="Golden data file in CSV format.")
    args = parser.parse_args()
    log_dir = args.log_dir
    current_acc_csv = os.path.join(args.output_dir, "llm_acc.md")
    llm_golden_file = args.llm_golden_file
    vision_golden_file = args.vision_golden_file
    diffusers_golden_file = args.diffusers_golden_file
    compared_acc_result = os.path.join(args.output_dir, "llm_compared_acc.md")
    export_state_csv = os.path.join(args.output_dir, "llm_export_result.md")
    vision_acc_csv = os.path.join(args.output_dir, "vision_acc.md")
    vision_compared_acc = os.path.join(args.output_dir, "vision_compared_acc.md")
    diffusers_acc_csv = os.path.join(args.output_dir, "diffusers_acc.md")
    diffusers_compared_acc = os.path.join(args.output_dir, "diffusers_compared_acc.md")
    overview_csv = os.path.join(args.output_dir, "overview.md")
    # analyze torch/llm result
    get_accs_from_log(log_dir, current_acc_csv, llm_model_list, quant_config_list)
    quant_err_count, quant_err_overview_df, quant_diff_count, quant_diff_df = compare_llm_accs(llm_model_list, quant_config_list, llm_golden_file, current_acc_csv, log_dir, compared_acc_result)
    onnx_err_count, vsafetensors_err_count, q_safetensors_err_count, gguf_err_count, export_err_overview_df = get_export_state_from_log(log_dir, export_state_csv)
    # analyze torch/vision result
    get_vision_result(vison_model_list, vison_quant_type_list, log_dir, vision_acc_csv)
    vision_err_count, vision_err_overview_df, vision_diff_count, vision_diff_df = compare_vision_accs(vison_model_list, vison_quant_type_list, vision_golden_file, vision_acc_csv, log_dir, vision_compared_acc)
    diffusers_err_count, diffusers_err_overview_df, diffusers_diff_count, diffusers_diff_df = compare_diffusers_accs(diffusers_golden_file, log_dir, diffusers_compared_acc)
    # overview
    get_overview_result(llm_model_list, quant_err_count, quant_err_overview_df, onnx_err_count, vsafetensors_err_count, q_safetensors_err_count, gguf_err_count, export_err_overview_df, quant_diff_count, quant_diff_df, vision_err_count, vision_err_overview_df, vision_diff_count, vision_diff_df, diffusers_err_count, diffusers_err_overview_df, diffusers_diff_count, diffusers_diff_df, overview_csv)
