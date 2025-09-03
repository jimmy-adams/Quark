#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse
import ast
import decimal
import json
import os
import pathlib
import re
from datetime import timedelta
from pathlib import Path

import pandas as pd


# The cases of torch/language_modeling:
def get_llm_models_and_configs(csv_file):
    df = pd.read_csv(csv_file, index_col=0)
    return df.index.tolist(), df.columns.tolist()


export_onnx_list = [
    ("Facebook_Opt_125m", "W_UInt4_A_Bfloat16_Per_Group_Asym"),
    ("Facebook_Opt_125m", "W_Int4_Per_Group_Sym"),
    ("Facebook_Opt_125m", "W_Int4_Per_Channel_Sym"),
    ("Facebook_Opt_125m", "W_Int8_A_Int8_Per_Tensor_Sym"),
    ("Facebook_Opt_125m", "W_FP8_A_FP8"),
    ("Facebook_Opt_125m", "W_FP8_A_FP8_KV_Cache_FP8"),
    ("Facebook_Opt_125m", "W_UInt4_Per_Group_Asym_with_SmoothQuant"),
    ("Facebook_Opt_125m", "W_UInt4_Per_Group_Asym_with_AWQ"),
    ("Facebook_Opt_125m", "w_fp8_per_channel_sym"),
    ("Facebook_Opt_125m", "w_int4_per_channel_asym"),
    ("Facebook_Opt_125m", "w_int4_per_group_asym"),
    ("Facebook_Opt_125m", "w_int8_per_tensor_mse"),
    ("Facebook_Opt_125m", "w_int8_per_tensor_percentile"),
    ("Facebook_Opt_125m", "w_uint4_per_channel_asym"),
    ("Facebook_Opt_125m", "w_uint4_per_channel_sym"),
    ("Facebook_Opt_125m", "w_uint4_per_group_asym"),
    ("Facebook_Opt_125m", "w_uint8_per_tensor_mse"),
    ("Facebook_Opt_125m", "w_uint8_per_tensor_percentile"),
]

# these cases will export 3 kinds of format: hf_format, and fake quark_format, and real quark_format.
# and then import and eval.
export_qsafetensors_list = [
    ("Facebook_Opt_125m", "W_UInt4_A_Bfloat16_Per_Group_Asym"),
    ("Facebook_Opt_125m", "W_Int4_Per_Group_Sym"),
    ("Facebook_Opt_125m", "W_Int4_Per_Channel_Sym"),
    ("Facebook_Opt_125m", "W_Int8_A_Int8_Per_Tensor_Sym"),
    ("Facebook_Opt_125m", "W_FP8_A_FP8"),
    ("Facebook_Opt_125m", "W_FP8_A_FP8_KV_Cache_FP8"),
    ("Facebook_Opt_125m", "W_UInt4_Per_Group_Asym_with_AWQ"),
    ("Facebook_Opt_125m", "W_UInt4_Per_Group_Asym_with_SmoothQuant"),
    ("Facebook_Opt_125m", "w_mxfp4_a_mxfp4"),
    ("Facebook_Opt_125m", "w_mxfp6_e3m2_a_mxfp6_e3m2"),
    ("Facebook_Opt_125m", "w_mxfp6_e2m3_a_mxfp6_e2m3"),
    ("Qwen_Qwen1.5-0.5B", "W_UInt4_A_Bfloat16_Per_Group_Asym"),
    ("Qwen_Qwen1.5-0.5B", "W_Int4_Per_Group_Sym"),
    ("Qwen_Qwen1.5-0.5B", "W_Int4_Per_Channel_Sym"),
    ("Qwen_Qwen1.5-0.5B", "W_Int8_A_Int8_Per_Tensor_Sym"),
    ("Qwen_Qwen1.5-0.5B", "W_FP8_A_FP8"),
    ("Qwen_Qwen1.5-0.5B", "W_FP8_A_FP8_KV_Cache_FP8"),
    ("Qwen_Qwen1.5-0.5B", "W_UInt4_Per_Group_Asym_with_AWQ"),
    ("Qwen_Qwen1.5-0.5B", "W_UInt4_Per_Group_Asym_with_SmoothQuant"),
    ("Qwen_Qwen1.5-0.5B", "w_mxfp4_a_mxfp4"),
    ("Qwen_Qwen1.5-0.5B", "w_mxfp6_e3m2_a_mxfp6_e3m2"),
    ("Qwen_Qwen1.5-0.5B", "w_mxfp6_e2m3_a_mxfp6_e2m3"),
    ("Qwen_Qwen1.5-0.5B", "w_fp8_per_channel_static_a_fp8_per_token_dynamic"),
    ("Meta_Llama_2_7b", "W_UInt4_A_Bfloat16_Per_Group_Asym"),
    ("Meta_Llama_2_7b", "W_Int4_Per_Group_Sym"),
    ("Meta_Llama_2_7b", "W_Int4_Per_Channel_Sym"),
    ("Meta_Llama_2_7b", "W_Int8_A_Int8_Per_Tensor_Sym"),
    ("Meta_Llama_2_7b", "W_FP8_A_FP8"),
    ("Meta_Llama_2_7b", "W_FP8_A_FP8_KV_Cache_FP8"),
    ("Meta_Llama_2_7b", "W_UInt4_Per_Group_Asym_with_AWQ"),
    ("Meta_Llama_2_7b", "W_UInt4_Per_Group_Asym_with_SmoothQuant"),
    ("Meta_Llama_2_7b", "w_mxfp4_a_mxfp4"),
    ("Meta_Llama_2_7b", "w_mxfp6_e3m2_a_mxfp6_e3m2"),
    ("Meta_Llama_2_7b", "w_mxfp6_e2m3_a_mxfp6_e2m3"),
    ("Facebook_Opt_125m", "w_fp8_per_channel_sym"),
    ("Facebook_Opt_125m", "w_int4_per_channel_asym"),
    ("Facebook_Opt_125m", "w_int4_per_group_asym"),
    ("Facebook_Opt_125m", "w_int8_per_tensor_mse"),
    ("Facebook_Opt_125m", "w_int8_per_tensor_percentile"),
    ("Facebook_Opt_125m", "w_uint4_per_channel_asym"),
    ("Facebook_Opt_125m", "w_uint4_per_channel_sym"),
    ("Facebook_Opt_125m", "w_uint4_per_group_asym"),
    ("Facebook_Opt_125m", "w_uint8_per_tensor_mse"),
    ("Facebook_Opt_125m", "w_uint8_per_tensor_percentile"),
    ("chatglm3-6b", "w_mxfp4_a_mxfp4"),
    ("chatglm3-6b", "w_mxfp6_e3m2_a_mxfp6_e3m2"),
    ("chatglm3-6b", "w_mxfp6_e2m3_a_mxfp6_e2m3"),
]

# only quark_fake combine
export_only_quark_fake = [
    ("Facebook_Opt_125m", "W_UInt4_Per_Group_Asym_with_AWQ"),
    ("Qwen_Qwen1.5-0.5B", "W_UInt4_Per_Group_Asym_with_SmoothQuant"),
    ("Meta_Llama_2_7b", "W_FP8_A_FP8_KV_Cache_FP8"),
]

# exclude import steps for 'W_UInt4_A_Bfloat16_Per_Group_Asym'
exclude_import = [
    ("Facebook_Opt_125m", "W_UInt4_A_Bfloat16_Per_Group_Asym"),
    ("Qwen_Qwen1.5-0.5B", "W_UInt4_A_Bfloat16_Per_Group_Asym"),
    ("Meta_Llama_2_7b", "W_UInt4_A_Bfloat16_Per_Group_Asym"),
]

export_gguf_list = [("Meta_Llama_2_7b", "W_UInt4_Per_Group_Asym_with_AWQ")]

# The cases of torch/vision:
vison_model_list = ["resnet18", "mobilenetv2"]
vison_quant_type_list = ["ptq", "qat"]

# diffusers models configs
diffusers_models_configs = ["sd_v1.0#w_fp8_a_fp8", "sd_v1.0#w_int8_a_int8"]


def search_vision_top1(text):
    acc = None
    match = re.search(r"\bAcc@1 (\d+\.\d+)", text)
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
            with open(log_file) as file:
                lines = file.readlines()
                ptq_results = [line for line in lines if "* Acc@1" in line]
                if ptq_results:
                    PTQ_result = search_vision_top1(ptq_results[0])
                qat_results = sorted(ptq_results[1:])
                if qat_results:
                    QAT_result = search_vision_top1(qat_results[-1])
        else:
            print(f"vision run log {log_file} not found")
        df.at[model_name, "ptq"] = PTQ_result
        df.at[model_name, "qat"] = QAT_result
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
        msg = "ERROR"
    return msg


def compare_vision_accs(model_list, quant_config_list, golden_file, curr_file, log_dir, output):
    # ptq result should be >= golden; qat result, resnet18 should be >= golden, mobilenet should be >= golden+3
    golden_file = pathlib.Path(golden_file)
    curr_file = pathlib.Path(curr_file)

    df_gold = pd.read_csv(golden_file, index_col=0)
    df_curr = pd.read_csv(curr_file, index_col=0)
    result_df = pd.DataFrame(columns=["model", "type", "golden", "current", "diff"])
    err_overview_df = pd.DataFrame(columns=["model", "type", "golden", "current", "diff"])
    acc_diff_df = pd.DataFrame(columns=["model", "type", "golden", "current", "diff"])

    error_count = 0
    acc_diff_count = 0
    for model in model_list:
        for config in quant_config_list:
            golden_data = df_gold.at[model, config]
            curr_data = df_curr.at[model, config]
            compared_result = compare_ptq_acc(golden_data, curr_data)
            compared_line = {
                "model": model,
                "type": config,
                "golden": golden_data,
                "current": curr_data,
                "diff": compared_result,
            }
            result_df.loc[len(result_df)] = compared_line
            if config == "ptq":
                if compared_result == "ERROR" or "drops" in compared_result:
                    error_count += 1
                    err_overview_df.loc[len(err_overview_df)] = compared_line
            if config == "qat":
                if model == "mobilenetv2":
                    # if curr_data - df_curr.at[model, 'ptq'] < 3:
                    if curr_data < 68 or compared_result == "ERROR":
                        error_count += 1
                        err_overview_df.loc[len(err_overview_df)] = compared_line
                    elif "drops" in compared_result:
                        acc_diff_count += 1
                        acc_diff_df.loc[len(acc_diff_df)] = compared_line
                if model == "resnet18":
                    if curr_data < df_curr.at[model, "ptq"] or compared_result == "ERROR":
                        error_count += 1
                        err_overview_df.loc[len(err_overview_df)] = compared_line
                    elif "drops" in compared_result:
                        acc_diff_count += 1
                        acc_diff_df.loc[len(acc_diff_df)] = compared_line
    md_ctx = result_df.to_markdown(index=False)
    print(f"Success to compare_accs, compared acc file is: {output}")
    with open(output, "w") as f:
        f.write(md_ctx)

    return error_count, err_overview_df, acc_diff_count, acc_diff_df


def extract_from_diffusers_log(log_file):
    clip_score_pattern = r"clip_score:\s*([\d.]+)"
    fid_pattern = r"fid:\s*([\d.]+)"

    with open(log_file) as file:
        log_content = file.read()

    clip_score = re.search(clip_score_pattern, log_content)
    fid = re.search(fid_pattern, log_content)

    if clip_score and fid:
        return round(float(clip_score.group(1)), 4), round(float(fid.group(1)), 4)
    else:
        return None, None


def get_diffusers_compare_values(golden_clip_score, golden_fid, curr_clip_score, curr_fid):
    result = ""
    if golden_clip_score is None or golden_fid is None or curr_clip_score is None or curr_fid is None:
        result = None
    else:
        diff_fid_ratio = (curr_fid - golden_fid) / golden_fid
        if diff_fid_ratio >= -0.01 and diff_fid_ratio <= 0.01:
            result += "- "
        else:
            result += f"fid {diff_fid_ratio:.4f} "

        diff_cs_ratio = (curr_clip_score - golden_clip_score) / golden_clip_score
        if diff_cs_ratio >= -0.01 and diff_cs_ratio <= 0.01:
            result += "-"
        else:
            result += f"clip_score {diff_cs_ratio:.4f}"

    return result


def compare_diffusers_accs(diffusers_golden_file, log_dir, diffusers_compared_acc):
    golden_file = pathlib.Path(diffusers_golden_file)
    df_gold = pd.read_csv(golden_file, index_col=0)

    # conv log to csv
    cols = ["model", "config", "golden", "current", "diff"]

    result_df = pd.DataFrame(columns=cols)
    err_overview_df = pd.DataFrame(columns=cols)
    acc_diff_df = pd.DataFrame(columns=cols)

    error_count = 0
    acc_diff_count = 0
    for mc in diffusers_models_configs:
        curr_file = pathlib.Path(f"{log_dir}/diffusers_{mc}.log")
        if os.path.exists(curr_file):
            curr_clip_score, curr_fid = extract_from_diffusers_log(curr_file)
        else:
            print(f"diffusers run log {curr_file} not found")
            curr_clip_score, curr_fid = None, None
        model, config = mc.split("#")
        df_gold[config] = df_gold[config].apply(json.loads)
        golden_clip_score, golden_fid = df_gold[config][model]
        compared_result = get_diffusers_compare_values(golden_clip_score, golden_fid, curr_clip_score, curr_fid)
        compared_line = {
            "model": model,
            "config": config,
            "golden": [golden_clip_score, golden_fid],
            "current": [curr_clip_score, curr_fid],
            "diff": compared_result,
        }
        result_df.loc[len(result_df)] = compared_line
        if compared_result is None:
            error_count += 1
            err_overview_df.loc[len(err_overview_df)] = compared_line
        else:
            if "fid" in compared_result or "clip_score" in compared_result:
                acc_diff_count += 1
                acc_diff_df.loc[len(acc_diff_df)] = compared_line

    md_ctx = result_df.to_markdown(index=False)
    print(f"Success to compare_accs, compared acc file is: {diffusers_compared_acc}")
    with open(diffusers_compared_acc, "w") as f:
        f.write(md_ctx)

    return error_count, err_overview_df, acc_diff_count, acc_diff_df


def search_ppl(line):
    match = re.search(r"Perplexity: (\d+\.\d+)", line)
    if match:
        return round(float(match.group(1)), 6)
    return None


def search_ppls(line):
    matches = re.findall(r"Perplexity: (\d+\.\d+)", line)
    if matches:
        first_ppl = f"{float(matches[0]):.6f}".rstrip("0").rstrip(".") if len(matches) > 0 else None
        second_ppl = f"{float(matches[1]):.6f}".rstrip("0").rstrip(".") if len(matches) > 1 else None
        return first_ppl, second_ppl
    return None, None


def get_multi_export_ppl(log_dir, model, config, df):
    ppl_list = []
    hf_e_ppl = hf_i_ppl = fq_e_ppl = fq_i_ppl = rq_e_ppl = rq_i_ppl = None

    hflogfile = Path(f"{log_dir}/{model}_{config}_export_hf.log")
    if hflogfile.is_file():
        with open(hflogfile) as hff:
            hflog = hff.read()
        hf_e_ppl, hf_i_ppl = search_ppls(hflog)
        if config == "W_UInt4_A_Bfloat16_Per_Group_Asym":
            ppl_list.append(hf_e_ppl)
            if hf_e_ppl is None:
                print(f"{hflogfile} Not found 1 expected PPL.")
        else:
            ppl_list.extend((hf_e_ppl, hf_i_ppl))
            if None in (hf_e_ppl, hf_i_ppl):
                print(f"{hflogfile} Not found 2 expected PPL.")

    # rqlogfile = Path(f"{log_dir}/{model}_{config}_export_quarkreal.log")
    # if rqlogfile.is_file():
    #     with open(rqlogfile) as rqf:
    #         rqlog = rqf.read()
    #     rq_e_ppl, rq_i_ppl = search_ppls(rqlog)
    #     if config == "W_UInt4_A_Bfloat16_Per_Group_Asym":
    #         ppl_list.append(rq_e_ppl)
    #         if rq_e_ppl is None:
    #             print(f"{rqlogfile} Not found 1 expected PPL.")
    #     else:
    #         ppl_list.extend((rq_e_ppl, rq_i_ppl))
    #         if None in (rq_e_ppl, rq_i_ppl):
    #             print(f"{rqlogfile} Not found 2 expected PPL.")

    # fqlogfile = Path(f"{log_dir}/{model}_{config}_export_quarkfake.log")
    # if fqlogfile.is_file():
    #     with open(fqlogfile) as fqf:
    #         fqlog = fqf.read()
    #     fq_e_ppl, fq_i_ppl = search_ppls(fqlog)
    #     ppl_list.extend((fq_e_ppl, fq_i_ppl))
    #     if None in (fq_e_ppl, fq_i_ppl):
    #         print(f"{fqlogfile} Not found 2 expected PPL.")

    df.at[model, config] = ppl_list

    return df


def parse_time(time_str):
    if time_str == "0":
        return timedelta(seconds=0)
    elif ":" in time_str:
        parts = list(map(int, time_str.split(":")))
        while len(parts) < 3:
            parts.insert(0, 0)
        return timedelta(hours=parts[0], minutes=parts[1], seconds=parts[2])
    else:
        raise ValueError(f"cannot parse this time str: {time_str}")


def add_eta(time1, time2):
    delta1 = parse_time(str(time1))
    delta2 = parse_time(str(time2))
    total_delta = delta1 + delta2

    total_seconds = int(total_delta.total_seconds())
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def get_multi_export_eta(log_dir, model, config):
    hflogfile = Path(f"{log_dir}/{model}_{config}_export_hf.log")
    fqlogfile = Path(f"{log_dir}/{model}_{config}_export_quarkfake.log")
    rqlogfile = Path(f"{log_dir}/{model}_{config}_export_quarkreal.log")
    eta = 0
    if hflogfile.is_file():
        with open(hflogfile) as hff:
            hflog = hff.read()
        hf_eta = search_cost_time(hflog)
        if hf_eta is not None:
            eta = add_eta(eta, hf_eta)
    if fqlogfile.is_file():
        with open(fqlogfile) as fqf:
            fqlog = fqf.read()
        fq_eta = search_cost_time(fqlog)
        if fq_eta is not None:
            eta = add_eta(eta, fq_eta)
    if rqlogfile.is_file():
        with open(rqlogfile) as rqf:
            rqlog = rqf.read()
        rq_eta = search_cost_time(rqlog)
        if rq_eta is not None:
            eta = add_eta(eta, rq_eta)
    return eta


def get_ppl_from_log(log_dir, output_csv, model_list, quant_config_list):
    df = pd.DataFrame(index=model_list, columns=quant_config_list)
    export_qsafetensors_set = set(export_qsafetensors_list)
    for model in model_list:
        for config in quant_config_list:
            if (model, config) in export_qsafetensors_set:
                df = get_multi_export_ppl(log_dir, model, config, df)
            else:
                logfile = Path(f"{log_dir}/{model}_{config}.log")
                if logfile.is_file():
                    with open(logfile) as f:
                        ctx = f.read()
                    number = search_ppl(ctx)
                    if number is not None:
                        # remove unnecessary 0 or dot at number end
                        df.at[model, config] = f"{number:.6f}".rstrip("0").rstrip(".")
    df.to_csv(output_csv)
    print(f"Success to get_ppl_from_log, result file is: {output_csv}")


def search_cost_time(line):
    match = re.search(r"Time elapsed: ([0-9\:]+)", line)
    if match:
        return match.group(1)
    return None


def compare_single_acc(num_a, num_b):
    # num_a means baseline, num_b means newer, num_a means baseline.
    th_inc = decimal.Decimal("0.0005")
    th_dec = decimal.Decimal("-0.0005")

    # precision keep 6
    if not pd.isna(num_b):
        num_a = decimal.Decimal(num_a)
        num_b = decimal.Decimal(num_b)
        # decimal.getcontext().prec = 6
        result = (num_b - num_a) / num_a

        # unexpected
        if result >= th_inc:
            msg = f"{result:.4f} > {th_inc}"
        # improved
        elif result <= th_dec:
            msg = f"{result:.4f} < {th_dec}"
        elif result == 0:
            msg = "="
        else:
            msg = "~"
    else:
        msg = "ERROR"
    return msg


def compare_llm_accs(model_list, quant_config_list, golden_file, curr_file, log_dir, output):
    golden_file = pathlib.Path(golden_file)
    curr_file = pathlib.Path(curr_file)

    df_gold = pd.read_csv(golden_file, index_col=0)
    df_curr = pd.read_csv(curr_file, index_col=0)

    # [hf,hf,quarkfake,quarkfake,quarkreal,quarkreal]
    result_df = pd.DataFrame(columns=["model", "config", "golden", "current", "diff", "duration"])
    err_overview_df = pd.DataFrame(columns=["model", "config", "golden", "current", "diff", "duration"])
    acc_diff_df = pd.DataFrame(columns=["model", "config", "golden", "current", "diff", "duration"])

    # loop in two list and get val, then get compare rate output.
    # output firstly use log file for line context, future use xlsx.
    error_count = 0
    acc_diff_count = 0
    export_qsafetensors_set = set(export_qsafetensors_list)
    for model in model_list:
        for config in quant_config_list:
            golden_data = df_gold.at[model, config]
            if pd.isna(golden_data):
                continue
            if (model, config) in export_qsafetensors_set:
                curr_data = df_curr.at[model, config]
                date_str = get_multi_export_eta(log_dir, model, config)
                compared_result = []
                for curr_single_ppl in ast.literal_eval(curr_data):
                    if curr_single_ppl:
                        curr_single_ppl = float(curr_single_ppl)
                    compared_single_ppl = compare_single_acc(golden_data, curr_single_ppl)
                    compared_result.append(compared_single_ppl)
            else:
                logfile = pathlib.Path(f"{log_dir}/{model}_{config}.log")
                if logfile.is_file():
                    with open(logfile) as f:
                        ctx = f.read()
                    date_str = search_cost_time(ctx)
                    curr_data = df_curr.at[model, config]
                else:
                    print(f"The target file {logfile} for perplexity information was not found")
                    date_str = 0
                    curr_data = pd.NA
                compared_result = compare_single_acc(golden_data, curr_data)
            compared_line = {
                "model": model,
                "config": config,
                "golden": golden_data,
                "current": curr_data,
                "diff": compared_result,
                "duration": date_str,
            }
            result_df.loc[len(result_df)] = compared_line
            # if compared_result == 'ERROR':
            if "ERROR" in compared_result:
                error_count += 1
                err_overview_df.loc[len(err_overview_df)] = compared_line
            elif (
                compared_result != "~"
                and compared_result != "="
                and any(item not in ["=", "~"] for item in compared_result)
            ):
                acc_diff_count += 1
                acc_diff_df.loc[len(acc_diff_df)] = compared_line
    md_ctx = result_df.to_markdown(index=False)
    print(f"Success to compare_accs, compared acc file is: {output}")
    # print(md_ctx)
    with open(output, "w") as f:
        f.write(md_ctx)
    return error_count, err_overview_df, acc_diff_count, acc_diff_df


def search_onnx_state(log_file):
    if log_file.is_file():
        with open(log_file) as f:
            ctx = f.read()
        match = re.search(r"Quantized onnx model exported to [^ ]+ successfully.", ctx)
        if match:
            return True
        else:
            return False
    else:
        print(f"export onnx info file not found {log_file}")
        return False


def search_qsafetensors_state(log_file):
    ret_stat = True
    if log_file.is_file():
        with open(log_file) as f:
            ctx = f.read()

        if "W_UInt4_A_Bfloat16_Per_Group_Asym" in str(log_file):
            match_ex = re.search(r"quantized model exported to [^ ]+ successfully.", ctx)
            if match_ex:
                ret_stat = True
            else:
                print(f"{log_file} export failed")
                ret_stat = False
        else:
            match_ex = re.search(r"quantized model exported to [^ ]+ successfully.", ctx)
            if match_ex:
                ret_stat = True
            else:
                print(f"{log_file} export failed")
                ret_stat = False
            match_im = re.search(r"quantized model imported successfully.", ctx)
            if match_im:
                ret_stat = True
            else:
                print(f"{log_file} import failed")
                ret_stat = False
    else:
        print(f"export quark info file not found {log_file}")
        ret_stat = False

    return ret_stat


def search_gguf_state(log_file):
    if log_file.is_file():
        with open(log_file) as f:
            ctx = f.read()
        match = re.search(r"Successfully exported model to GGUF format: [^\n]+", ctx)
        if match:
            return True
        else:
            return False
    else:
        print(f"export gguf info file not found {log_file}")
        return False


def get_export_state_from_log(log_dir, output):
    ret_cols = ["model", "config", "export onnx", "export hf format", "export gguf"]
    result_df = pd.DataFrame(columns=ret_cols)
    err_overview_df = pd.DataFrame(columns=ret_cols)
    # validate export onnx result
    onnx_err_count = 0
    for md, cfg in export_onnx_list:
        # init with default '--'
        result = dict.fromkeys(ret_cols, "--")

        if (md, cfg) in export_qsafetensors_list and (md, cfg) in export_only_quark_fake:
            tgts = [
                Path(f"{log_dir}/{md}_{cfg}_export_hf.log"),
                Path(f"{log_dir}/{md}_{cfg}_export_quarkfake.log"),
                Path(f"{log_dir}/{md}_{cfg}_export_quarkreal.log"),
            ]
        elif (md, cfg) in export_qsafetensors_list and (md, cfg) not in export_only_quark_fake:
            tgts = [Path(f"{log_dir}/{md}_{cfg}_export_hf.log"), Path(f"{log_dir}/{md}_{cfg}_export_quarkreal.log")]
        else:
            tgts = [Path(f"{log_dir}/{md}_{cfg}.log")]
        results = list(map(lambda f: search_onnx_state(f), tgts))
        if False in results:
            result.update({"model": md, "config": cfg, "export onnx": False})
            result_df.loc[len(result_df)] = result
            onnx_err_count += 1
            err_overview_df.loc[len(err_overview_df)] = result
        else:
            result.update({"model": md, "config": cfg, "export onnx": True})
            result_df.loc[len(result_df)] = result

    # validate export quark safetensors result
    q_safetensors_err_count = 0

    for md, cfg in export_qsafetensors_list:
        # init with default '--'
        result = dict.fromkeys(ret_cols, "--")

        # if (md, cfg) in export_only_quark_fake:
        tgts = [
            Path(f"{log_dir}/{md}_{cfg}_export_hf.log"),
            # Path(f"{log_dir}/{md}_{cfg}_export_quarkfake.log"),
            # Path(f"{log_dir}/{md}_{cfg}_export_quarkreal.log"),
        ]
        # else:
        #     tgts = [Path(f"{log_dir}/{md}_{cfg}_export_hf.log"), Path(f"{log_dir}/{md}_{cfg}_export_quarkreal.log")]
        results = list(map(lambda f: search_qsafetensors_state(f), tgts))
        if False in results:
            result.update({"model": md, "config": cfg, "export hf format": False})
            result_df.loc[len(result_df)] = result
            q_safetensors_err_count += 1
            err_overview_df.loc[len(err_overview_df)] = result
        else:
            result.update({"model": md, "config": cfg, "export hf format": True})
            result_df.loc[len(result_df)] = result

    # validate export gguf result
    gguf_err_count = 0
    for md, cfg in export_gguf_list:
        # init with default '--'
        result = dict.fromkeys(ret_cols, "--")

        if (md, cfg) in export_qsafetensors_list and (md, cfg) in export_only_quark_fake:
            print("a")
            tgts = [
                Path(f"{log_dir}/{md}_{cfg}_export_hf.log"),
                Path(f"{log_dir}/{md}_{cfg}_export_quarkfake.log"),
                Path(f"{log_dir}/{md}_{cfg}_export_quarkreal.log"),
            ]
        elif (md, cfg) in export_qsafetensors_list and (md, cfg) not in export_only_quark_fake:
            tgts = [Path(f"{log_dir}/{md}_{cfg}_export_hf.log"), Path(f"{log_dir}/{md}_{cfg}_export_quarkreal.log")]
        else:
            tgts = [Path(f"{log_dir}/{md}_{cfg}.log")]
        results = list(map(lambda f: search_gguf_state(f), tgts))
        if False in results:
            result.update({"model": md, "config": cfg, "export gguf": False})
            result_df.loc[len(result_df)] = result
            gguf_err_count += 1
            err_overview_df.loc[len(err_overview_df)] = result
        else:
            result.update({"model": md, "config": cfg, "export gguf": True})
            result_df.loc[len(result_df)] = result

    result_df.to_markdown(output, index=False)
    print(f"Success to get_export_state_from_log, export state file is: {output}")
    return onnx_err_count, q_safetensors_err_count, gguf_err_count, err_overview_df


def count_non_nan_values(csv_file):
    # for rls count exclude nox exist combine.
    df = pd.read_csv(csv_file, index_col=0)
    non_nan_count = df.count().sum()
    return non_nan_count


def get_overview_result(
    llm_golden_file,
    quant_err_count,
    quant_err_overview_df,
    onnx_err_count,
    q_safetensors_err_count,
    gguf_err_count,
    export_err_overview_df,
    quant_diff_count,
    quant_diff_df,
    vision_err_count,
    vision_err_overview_df,
    vision_diff_count,
    vision_diff_df,
    diffusers_err_count,
    diffusers_err_overview_df,
    diffusers_diff_count,
    diffusers_diff_df,
    overview_csv,
):
    quant_total_case = count_non_nan_values(llm_golden_file)
    onnx_total_case = len(export_onnx_list)
    qsafetensors_case = len(export_qsafetensors_list)
    gguf_case = len(export_gguf_list)
    vision_case = len(vison_model_list) * len(vison_quant_type_list)
    diffusers_case = len(diffusers_models_configs)
    case_num_data = {
        "Example Path": [
            "torch/language_modeling/llm_ptq",
            "torch/language_modeling/llm_ptq",
            "torch/language_modeling/llm_ptq",
            "torch/language_modeling/llm_ptq",
            "torch/vision",
            "torch/diffusers",
        ],
        "Case Type": [
            "LLM Quant",
            "Export ONNX",
            "Export HF",
            "Export GGUF",
            "PTQ&QAT",
            "clip_score&fid",
        ],
        "Total Case": [quant_total_case, onnx_total_case, qsafetensors_case, gguf_case, vision_case, diffusers_case],
        "Passed Case": [
            quant_total_case - quant_err_count,
            onnx_total_case - onnx_err_count,
            qsafetensors_case - q_safetensors_err_count,
            gguf_case - gguf_err_count,
            vision_case - vision_err_count,
            diffusers_case - diffusers_err_count,
        ],
        "Failed Case": [
            quant_err_count,
            onnx_err_count,
            q_safetensors_err_count,
            gguf_err_count,
            vision_err_count,
            diffusers_err_count,
        ],
    }
    case_num_df = pd.DataFrame(case_num_data)
    markdown_str = ""
    markdown_str += case_num_df.to_markdown(index=False) + "\n\n"
    if (
        quant_err_count != 0
        or onnx_err_count != 0
        or q_safetensors_err_count != 0
        or gguf_err_count != 0
        or vision_err_count != 0
        or diffusers_err_count != 0
    ):
        markdown_str += "The failed cases are:\n"
        if quant_err_count != 0:
            markdown_str += quant_err_overview_df.to_markdown(index=False) + "\n"
        if onnx_err_count != 0 or q_safetensors_err_count != 0 or gguf_err_count != 0:
            markdown_str += export_err_overview_df.to_markdown(index=False) + "\n"
        if vision_err_count != 0:
            markdown_str += vision_err_overview_df.to_markdown(index=False) + "\n"
        if diffusers_err_count != 0:
            markdown_str += diffusers_err_overview_df.to_markdown(index=False) + "\n"
    if quant_diff_count != 0 or vision_diff_count != 0:
        markdown_str += "These quant cases have different ppl compared with golden:\n"
        if quant_diff_count != 0:
            markdown_str += quant_diff_df.to_markdown(index=False) + "\n"
        if vision_diff_count != 0:
            markdown_str += vision_diff_df.to_markdown(index=False) + "\n"
    if diffusers_diff_count != 0:
        markdown_str += "These diffusers cases have different value compared with golden:\n"
        markdown_str += diffusers_diff_df.to_markdown(index=False) + "\n"
    with open(overview_csv, "w", encoding="utf-8") as file:
        file.write(markdown_str)
    print(f"Success to get_overview_result, overview result file is: {overview_csv}")


if __name__ == "__main__":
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
    llm_model_list, quant_config_list = get_llm_models_and_configs(llm_golden_file)
    get_ppl_from_log(log_dir, current_acc_csv, llm_model_list, quant_config_list)
    quant_err_count, quant_err_overview_df, quant_diff_count, quant_diff_df = compare_llm_accs(
        llm_model_list, quant_config_list, llm_golden_file, current_acc_csv, log_dir, compared_acc_result
    )
    onnx_err_count, q_safetensors_err_count, gguf_err_count, export_err_overview_df = get_export_state_from_log(
        log_dir, export_state_csv
    )
    # analyze torch/vision result
    get_vision_result(vison_model_list, vison_quant_type_list, log_dir, vision_acc_csv)
    vision_err_count, vision_err_overview_df, vision_diff_count, vision_diff_df = compare_vision_accs(
        vison_model_list, vison_quant_type_list, vision_golden_file, vision_acc_csv, log_dir, vision_compared_acc
    )
    diffusers_err_count, diffusers_err_overview_df, diffusers_diff_count, diffusers_diff_df = compare_diffusers_accs(
        diffusers_golden_file, log_dir, diffusers_compared_acc
    )
    # overview
    get_overview_result(
        llm_golden_file,
        quant_err_count,
        quant_err_overview_df,
        onnx_err_count,
        q_safetensors_err_count,
        gguf_err_count,
        export_err_overview_df,
        quant_diff_count,
        quant_diff_df,
        vision_err_count,
        vision_err_overview_df,
        vision_diff_count,
        vision_diff_df,
        diffusers_err_count,
        diffusers_err_overview_df,
        diffusers_diff_count,
        diffusers_diff_df,
        overview_csv,
    )
