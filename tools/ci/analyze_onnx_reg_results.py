#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse
import decimal
import glob
import os
import re

import pandas as pd

# The cases of examples/onnx/internal_scripts:
nightly_config_list = ["image_classification", "cle", "adaround", "adaquant", "mixed_precision", "layerwise"]

weekly_config_list = [
    "image_classification",
    "cle",
    "adaround",
    "adaquant",
    "mixed_precision",
    "layerwise",
    "bfp",
    "mixed_precision",
    "crypto_mode",
    "huggingface_timm",
    "ryzen_ai_resnet50",
    "ryzen_ai_yolov8",
]

llm_config_list = ["gptq", "smooth_quant"]
llm_model_list = ["opt-125m"]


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


def compare_single_acc(golden, current, acc_type, config, cnn_err_count, err_df, cnn_diff_count, diff_df, current_df):
    golden = decimal.Decimal(golden)

    if current is not None:
        current = decimal.Decimal(current)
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
            diff, cnn_err_count, err_df, cnn_diff_count, diff_df, current_df = compare_single_acc(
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
    result_data = current_df.to_dict()
    current_df = current_df.to_markdown(index=True)
    with open(output_csv, "w") as f:
        f.write(current_df)
    print(f"Success to compare_cnn_results, result file is: {output_csv}")
    return result_data, cnn_err_count, cnn_diff_count, err_df, diff_df


def compare_llm_results(log_dir, output_csv, model_list, config_list, golden_file):
    golden_df = pd.read_csv(golden_file, index_col=0)
    current_df = pd.DataFrame(index=model_list, columns=config_list)
    err_df = pd.DataFrame(columns=["target", "config", "golden", "current", "diff"])
    diff_df = pd.DataFrame(columns=["target", "config", "golden", "current", "diff"])
    err_count = 0
    diff_count = 0
    for model in model_list:
        for config in config_list:
            log_files = glob.glob(f"{log_dir}/{config}_{model}_validate*.log")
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
    result_data = current_df.to_dict()
    current_df = current_df.to_markdown(index=True)
    with open(output_csv, "w") as f:
        f.write(current_df)
    print(f"Success to compare_llm_results, result file is: {output_csv}")
    return result_data, err_count, diff_count, err_df, diff_df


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

    result = {
        "case_num_data": case_num_data,
        "cnn_result_data": cnn_options["cnn_result_data"],
    }

    if weekly:
        result["llm_result_data"] = llm_options["llm_result_data"]

    file_name = "onnx_weekly.json" if weekly else "onnx_nightly.json"
    json_result_path = os.path.join(json_output_dir, file_name)
    # with open(json_result_path, "w") as f:
    #     json.dump(result, f)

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
    return json_result_path


def upload_to_dashboard(result_path):
    import quark_dashboard.api

    quark_dashboard.api.main(path=result_path, api_url="http://xcomx250-1.xilinx.com:8000/")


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
        llm_result_data, llm_err_count, llm_diff_count, llm_err_df, llm_diff_df = compare_llm_results(
            log_dir, llm_acc_csv, llm_model_list, llm_config_list, llm_golden_file
        )
        llm_opts["llm_model_list"] = llm_model_list
        llm_opts["llm_config_list"] = llm_config_list
        llm_opts["llm_result_data"] = llm_result_data
        llm_opts["llm_err_count"] = llm_err_count
        llm_opts["llm_diff_count"] = llm_diff_count
        llm_opts["llm_err_df"] = llm_err_df
        llm_opts["llm_diff_df"] = llm_diff_df
    else:
        raise ValueError("Please specify correct frequency argument for CI tests.")

    # analyze cnn result
    cnn_result_data, cnn_err_count, cnn_diff_count, cnn_err_df, cnn_diff_df = compare_cnn_results(
        log_dir, cnn_acc_csv, cnn_config_list, cnn_golden_file
    )
    cnn_opts["cnn_config_list"] = cnn_config_list
    cnn_opts["cnn_result_data"] = cnn_result_data
    cnn_opts["cnn_err_count"] = cnn_err_count
    cnn_opts["cnn_diff_count"] = cnn_diff_count
    cnn_opts["cnn_err_df"] = cnn_err_df
    cnn_opts["cnn_diff_df"] = cnn_diff_df

    # overview
    json_result_path = get_overview_result(llm_opts, cnn_opts, overview_csv, args.output_dir)

    # upload_to_dashboard(json_result_path)
