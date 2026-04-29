#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse
import decimal
import glob
import json
import os
import re

import pandas as pd
import quark_dashboard.api as dashboard_api

# The cases of examples/onnx/internal_scripts:
nightly_config_list = ["image_classification", "cle", "adaround", "adaquant", "mixed_precision", "layerwise"]

weekly_config_list = [
    "bfp",
    "crypto_mode",
    "ryzen_ai_resnet50",
]

llm_config_list = ["gptq", "smooth_quant"]
llm_model_list = ["opt-125m"]

timm_model_list = [
    "resnet101d.gluon_in1k",
    "vgg19.tv_in1k",
    "mobilenetv2_100.ra_in1k",
    "densenet169.tv_in1k",
    "botnet26t_256.c1_in1k",
    "cs3darknet_focus_l.c2ns_in1k",
    "cspdarknet53.ra_in1k",
    "cspresnext50.ra_in1k",
    "dla102.in1k",
    "dla60_res2net.in1k",
    "dla60_res2next.in1k",
    "eca_nfnet_l0.ra2_in1k",
    "ecaresnet50d.miil_in1k",
    "ecaresnetlight.miil_in1k",
    "lambda_resnet26rpt_256.c1_in1k",
    "nf_resnet50.ra2_in1k",
    "nfnet_l0.ra2_in1k",
    "regnety_004.pycls_in1k",
    "wide_resnet50_2.racm_in1k",
    "cspresnet50",
    "efficientnet_el_pruned.in1k",
    "efficientnet_el.ra_in1k",
    "efficientnet_em.ra2_in1k",
    "inception_v3",
    "mnasnet_100.rmsp_in1k",
    "regnetx_032.tv2_in1k",
    "resnet34d",
    "resnet50d",
    "resnet101d",
    "resnext101_64x4d",
    "resnetv2_101.a1h_in1k",
    "resnet152d",
    "resnet200d",
    "tv_resnet50",
    "tv_resnext50_32x4d",
    "vgg16",
    "xception",
    "mixnet_l.ft_in1k",
    "ese_vovnet19b_dw",
    "dpn107",
    "coat_lite_mini",
    "adv_inception_v3",
]


def search_acc1_acc5(line):
    pattern = r"\* Prec@1 (\d+\.\d+) .+? Prec@5 (\d+\.\d+)"
    match = re.search(pattern, line)
    if match:
        prec1_value = float(match.group(1))
        prec5_value = float(match.group(2))
        return prec1_value, prec5_value
    else:
        print("No match found.")
        return None, None


def search_ppl(line):
    pattern = r"perplexity = tensor\((\d+\.\d+)\)"
    match = re.search(pattern, line)
    if match:
        perplexity_value = float(match.group(1))
        return perplexity_value
    else:
        return None


def to_decimal(value):
    return decimal.Decimal(str(value))


def compare_single_acc(golden, current, acc_type, config, cnn_err_count, err_df, cnn_diff_count, diff_df, current_df):
    golden = to_decimal(golden)

    if current is not None:
        current = to_decimal(current)
        result = current - golden
        if golden == current:
            diff = "-"
        elif golden > current:
            diff = f"drops by {result:.3f}"
            cnn_diff_count += 1
            compared_line = {
                "target": acc_type,
                "config": config,
                "golden": f"{golden:.3f}",
                "current": f"{current:.3f}",
                "diff": diff,
            }
            diff_df.loc[len(diff_df)] = compared_line
        elif golden < current:
            diff = f"rises by {result:.3f}"
            cnn_diff_count += 1
            compared_line = {
                "target": acc_type,
                "config": config,
                "golden": f"{golden:.3f}",
                "current": f"{current:.3f}",
                "diff": diff,
            }
            diff_df.loc[len(diff_df)] = compared_line
        current_df.at[acc_type, config] = f"{current:.3f}"
    else:
        diff = "ERROR"
        cnn_err_count += 1
        compared_line = {
            "target": acc_type,
            "config": config,
            "golden": f"{golden:.3f}",
            "current": "ERROR",
            "diff": "ERROR",
        }
        err_df.loc[len(err_df)] = compared_line
    return diff, cnn_err_count, err_df, cnn_diff_count, diff_df, current_df


def compare_cnn_results(log_dir, output_csv, cnn_config_list, golden_file):
    target_list = ["acc1", "acc5"]
    golden_df = pd.read_csv(golden_file, index_col=0)
    current_df = pd.DataFrame(index=target_list, columns=cnn_config_list)
    err_df = pd.DataFrame(columns=["target", "config", "golden", "current", "diff"])
    diff_df = pd.DataFrame(columns=["target", "config", "golden", "current", "diff"])
    cnn_err_count = 0
    cnn_diff_count = 0
    for config in cnn_config_list:
        log_files = glob.glob(f"{log_dir}/*{config}*.log")
        if len(log_files) == 1:
            log_file = log_files[0]
            with open(log_file) as f:
                lines = f.read()
            acc1, acc5 = search_acc1_acc5(lines)
            diff, cnn_err_count, err_df, cnn_diff_count, diff_df, current_df = compare_single_acc(
                golden_df.at["acc1", config],
                acc1,
                "acc1",
                config,
                cnn_err_count,
                err_df,
                cnn_diff_count,
                diff_df,
                current_df,
            )
            diff, _, err_df, cnn_diff_count, diff_df, current_df = compare_single_acc(
                golden_df.at["acc5", config],
                acc5,
                "acc5",
                config,
                cnn_err_count,
                err_df,
                cnn_diff_count,
                diff_df,
                current_df,
            )
        else:
            print(f"Did not found the validate log of {config}")
            cnn_err_count += 1
            err_df.at["acc1", config] = "ERROR"
            err_df.at["acc5", config] = "ERROR"
    current_df = current_df.to_markdown(index=True)
    with open(output_csv, "w") as f:
        f.write(current_df)
    print(f"Success to compare_cnn_results, result file is: {output_csv}")
    return cnn_err_count, cnn_diff_count, err_df, diff_df


def compare_llm_results(log_dir, output_csv, model_list, config_list, golden_file):
    golden_df = pd.read_csv(golden_file, index_col=0)
    current_df = pd.DataFrame(index=model_list, columns=config_list)
    err_df = pd.DataFrame(columns=["target", "config", "golden", "current", "diff"])
    diff_df = pd.DataFrame(columns=["target", "config", "golden", "current", "diff"])
    err_count = 0
    diff_count = 0
    for model in model_list:
        for config in config_list:
            log_files = glob.glob(f"{log_dir}/*{config}*.log")
            if len(log_files) == 1:
                log_file = log_files[0]
                with open(log_file) as f:
                    lines = f.read()
                ppl = search_ppl(lines)
                diff, err_count, err_df, diff_count, diff_df, current_df = compare_single_acc(
                    golden_df.at[model, config], ppl, model, config, err_count, err_df, diff_count, diff_df, current_df
                )
            else:
                print(f"Did not found the validate log of {config}")
                err_count += 1
                err_df.at[model, config] = "ERROR"
    current_df = current_df.to_markdown(index=True)
    with open(output_csv, "w") as f:
        f.write(current_df)
    print(f"Success to compare_llm_results, result file is: {output_csv}")
    return err_count, diff_count, err_df, diff_df


def get_overview_result(llm_options, cnn_options, overview_csv, json_output_dir):
    weekly = False
    if len(llm_options.keys()) > 0:
        weekly = True
        llm_total_case = len(llm_options["llm_model_list"]) * len(llm_options["llm_config_list"])

    cnn_total_case = len(cnn_options["cnn_config_list"])

    if weekly:
        case_num_data = {
            "Example Path": ["tutorials/onnx", "tutorials/onnx"],
            "Case Type": ["LLM Models", "CNN Models"],
            "Total Case": [llm_total_case, cnn_total_case],
            "Passed Case": [
                llm_total_case - llm_options["llm_err_count"],
                cnn_total_case - cnn_options["cnn_err_count"],
            ],
            "Failed Case": [llm_options["llm_err_count"], cnn_options["cnn_err_count"]],
        }
    else:
        case_num_data = {
            "Example Path": ["tutorials/onnx"],
            "Case Type": ["CNN Models"],
            "Total Case": [cnn_total_case],
            "Passed Case": [cnn_total_case - cnn_options["cnn_err_count"]],
            "Failed Case": [cnn_options["cnn_err_count"]],
        }

    case_num_df = pd.DataFrame(case_num_data)
    markdown_str = ""
    markdown_str += case_num_df.to_markdown(index=False) + "\n\n"
    if cnn_options["cnn_err_count"] != 0:
        markdown_str += "The failed cases are:\n"
        if weekly and llm_options["llm_err_count"] != 0:
            markdown_str += llm_err_df.to_markdown(index=False) + "\n"
        if cnn_options["cnn_err_count"] != 0:
            markdown_str += cnn_options["cnn_err_df"].to_markdown(index=False) + "\n"
    if cnn_options["cnn_diff_count"] != 0:
        markdown_str += "These quant cases have different results compared with golden:\n"
        if weekly and llm_options["llm_diff_count"] != 0:
            markdown_str += llm_diff_df.to_markdown(index=False) + "\n"
        if cnn_options["cnn_diff_count"] != 0:
            markdown_str += cnn_options["cnn_diff_df"].to_markdown(index=False) + "\n"
    with open(overview_csv, "w", encoding="utf-8") as file:
        file.write(markdown_str)
    print(f"Success to get_overview_result, overview result file is: {overview_csv}")


def upload_results_to_dashboard(log_dir):
    print(f"Uploading results to dashboard from {log_dir}", " files: ", os.listdir(log_dir))
    for file in glob.glob(f"{log_dir}/*.json"):
        with open(file) as json_file:
            json_data = json.load(json_file)
            success = dashboard_api.upload_data(
                "ONNX Quantization", json_data, api_url="http://quark.amd.com/dashboard"
            )
            if success:
                print(f"Successfully uploaded {file} to dashboard")
            else:
                print(f"Failed to upload {file} to dashboard")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze ONNX Regression Test Results.")
    parser.add_argument("log_dir", help="Path of regression log files.")
    parser.add_argument("output_dir", help="Path to store statistical results files.")
    parser.add_argument("golden_file", help="Golden data file in CSV format.")
    parser.add_argument("frequency", help="Decide to run nightly or weekly test.")
    args = parser.parse_args()
    log_dir = args.log_dir
    golden_file = args.golden_file
    cnn_acc_csv = os.path.join(args.output_dir, "onnx_cnn_acc.md")
    overview_csv = os.path.join(args.output_dir, "overview.md")

    llm_opts = {}
    cnn_opts = {}

    if args.frequency == "nightly":
        cnn_config_list = nightly_config_list
        cnn_golden_file = os.path.join(golden_file, "onnx_cnn_MI210_accs_nightly.csv")
    elif args.frequency == "weekly":
        cnn_config_list = weekly_config_list
        cnn_golden_file = os.path.join(golden_file, "onnx_cnn_MI210_accs_weekly.csv")
        llm_golden_file = os.path.join(golden_file, "onnx_llm_MI210_accs_weekly.csv")
        llm_acc_csv = os.path.join(args.output_dir, "onnx_llm_acc.md")
        llm_err_count, llm_diff_count, llm_err_df, llm_diff_df = compare_llm_results(
            log_dir, llm_acc_csv, llm_model_list, llm_config_list, llm_golden_file
        )
        llm_opts["llm_model_list"] = llm_model_list
        llm_opts["llm_config_list"] = llm_config_list
        llm_opts["llm_err_count"] = llm_err_count
        llm_opts["llm_diff_count"] = llm_diff_count
        llm_opts["llm_err_df"] = llm_err_df
        llm_opts["llm_diff_df"] = llm_diff_df
    else:
        raise ValueError("Please specify correct frequency argument for CI tests.")

    # analyze cnn result
    cnn_err_count, cnn_diff_count, cnn_err_df, cnn_diff_df = compare_cnn_results(
        log_dir, cnn_acc_csv, cnn_config_list, cnn_golden_file
    )
    cnn_opts["cnn_config_list"] = cnn_config_list
    cnn_opts["cnn_err_count"] = cnn_err_count
    cnn_opts["cnn_diff_count"] = cnn_diff_count
    cnn_opts["cnn_err_df"] = cnn_err_df
    cnn_opts["cnn_diff_df"] = cnn_diff_df

    # overview
    get_overview_result(llm_opts, cnn_opts, overview_csv, args.output_dir)
    if args.frequency != "nightly":
        upload_results_to_dashboard(log_dir)
