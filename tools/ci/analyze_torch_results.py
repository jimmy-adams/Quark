#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import argparse
import os
import sys

import pandas as pd

# Add current directory to Python path to ensure other scripts can be imported
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from analyze_diffusers_result import analyze_diffusers_results
    from analyze_llm_result import analyze_llm_results
    from analyze_vision_result import analyze_vision_results
except ImportError as e:
    print(f"Import error: {e}")
    print(
        "Please ensure the three analysis scripts (analyze_llm_result.py, analyze_vision_result.py, analyze_diffusers_result.py) are in the same directory"
    )
    sys.exit(1)


def consolidate_all_results(
    llm_config_csv,
    llm_cli_config_csv,
    llm_golden_csv,
    vision_golden_csv,
    diffusers_golden_csv,
    log_dir=".",
    output_dir=".",
    skip_vision=False,
    skip_diffusers=False,
    llm_merged_json=None,
    llm_cli_merged_json=None,
    vision_merged_json=None,
    diffusers_merged_json=None,
    llm_report_period="nightly",
):
    """
    Consolidate all analysis results into one Excel file and generate a unified overview
    """

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    all_results = {}

    try:
        # Run three analysis scripts
        print("=" * 50)
        print("Running LLM analysis...")
        llm_results = analyze_llm_results(
            config_csv=llm_config_csv,
            golden_csv=llm_golden_csv,
            log_dir=log_dir,
            output_prefix=os.path.join(output_dir, "llm"),
            merged_json=llm_merged_json,
            report_period=llm_report_period,
        )
        all_results["llm"] = llm_results
        print("LLM analysis completed successfully")
    except Exception as e:
        print(f"LLM analysis failed: {e}")
        all_results["llm"] = None

    try:
        # Run three analysis scripts
        print("=" * 50)
        print("Running LLM CLI analysis...")
        llm_cli_results = analyze_llm_results(
            config_csv=llm_cli_config_csv,
            golden_csv=llm_golden_csv,
            log_dir=log_dir,
            output_prefix=os.path.join(output_dir, "llm_cli"),
            cli=True,
            report_period=llm_report_period,
        )
        all_results["llm_cli"] = llm_cli_results
        print("LLM CLI analysis completed successfully")
    except Exception as e:
        print(f"LLM CLI analysis failed: {e}")
        all_results["llm_cli"] = None

    if not skip_vision:
        print("=" * 50)
        print("Running Vision analysis...")
        vision_results = analyze_vision_results(
            golden_csv=vision_golden_csv,
            log_dir=log_dir,
            output_prefix=os.path.join(output_dir, "vision"),
        )
        all_results["vision"] = vision_results
        print("Vision analysis completed successfully")
    else:
        all_results["vision"] = None
        print("Skipping Vision analysis")

    if not skip_diffusers:
        print("=" * 50)
        print("Running Diffusers analysis...")
        diffusers_results = analyze_diffusers_results(
            golden_csv=diffusers_golden_csv,
            log_dir=log_dir,
            output_prefix=os.path.join(output_dir, "diffusers"),
        )
        all_results["diffusers"] = diffusers_results
        print("Diffusers analysis completed successfully")
    else:
        all_results["diffusers"] = None
        print("Skipping Diffusers analysis")

    # Create Excel file with each analysis result in a separate sheet
    excel_path = os.path.join(output_dir, "torch_reg_results.xlsx")
    try:
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            # First sheet: LLM config CSV
            if os.path.exists(llm_config_csv):
                try:
                    llm_config_df = pd.read_csv(llm_config_csv)
                    llm_config_df.to_excel(writer, sheet_name="LLM_Total_Config", index=False)
                    print(f"Added LLM config to first sheet: {llm_config_csv}")
                except Exception as e:
                    print(f"Failed to read LLM config CSV: {e}")

            if os.path.exists(llm_cli_config_csv):
                try:
                    llm_cli_config_df = pd.read_csv(llm_cli_config_csv)
                    llm_cli_config_df.to_excel(writer, sheet_name="LLM_CLI_Total_Config", index=False)
                    print(f"Added LLM CLI config to second sheet: {llm_cli_config_csv}")
                except Exception as e:
                    print(f"Failed to read LLM CLI config CSV: {e}")

            # LLM results
            if all_results.get("llm"):
                llm_results = all_results["llm"]
                llm_results["results_df"].to_excel(writer, sheet_name="LLM_Results", index=False)
                if not llm_results["errors_df"].empty:
                    llm_results["errors_df"].to_excel(writer, sheet_name="LLM_Errors", index=False)
                if not llm_results["diffs_df"].empty:
                    llm_results["diffs_df"].to_excel(writer, sheet_name="LLM_Differences", index=False)
                # LLM results

            if all_results.get("llm_cli"):
                llm_cli_results = all_results["llm_cli"]
                llm_cli_results["results_df"].to_excel(writer, sheet_name="LLM_CLI_Results", index=False)
                if not llm_cli_results["errors_df"].empty:
                    llm_cli_results["errors_df"].to_excel(writer, sheet_name="LLM_CLI_Errors", index=False)
                if not llm_cli_results["diffs_df"].empty:
                    llm_cli_results["diffs_df"].to_excel(writer, sheet_name="LLM_CLI_Differences", index=False)

            # Vision results
            if all_results.get("vision"):
                vision_results = all_results["vision"]
                vision_results["results_df"].to_excel(writer, sheet_name="Vision_Results", index=False)
                if not vision_results["errors_df"].empty:
                    vision_results["errors_df"].to_excel(writer, sheet_name="Vision_Errors", index=False)
                if not vision_results["diffs_df"].empty:
                    vision_results["diffs_df"].to_excel(writer, sheet_name="Vision_Differences", index=False)

            # Diffusers results
            if all_results.get("diffusers"):
                diffusers_results = all_results["diffusers"]
                diffusers_results["results_df"].to_excel(writer, sheet_name="Diffusers_Results", index=False)
                if not diffusers_results["errors_df"].empty:
                    diffusers_results["errors_df"].to_excel(writer, sheet_name="Diffusers_Errors", index=False)
                if not diffusers_results["diffs_df"].empty:
                    diffusers_results["diffs_df"].to_excel(writer, sheet_name="Diffusers_Differences", index=False)

        print(f"Excel file created: {excel_path}")
    except Exception as e:
        print(f"Failed to create Excel file: {e}")
        excel_path = None

    # Generate unified overview using DataFrame.to_markdown for proper alignment
    overview_path = os.path.join(output_dir, "overview.md")
    try:
        # Pre-calculate summary numbers
        llm_quant_total = llm_hf_total = llm_onnx_total = llm_gguf_total = llm_cli_total = 0
        llm_quant_passed = llm_hf_passed = llm_onnx_passed = llm_gguf_passed = llm_cli_passed = 0
        llm_quant_failed = llm_hf_failed = llm_onnx_failed = llm_gguf_failed = llm_cli_failed = 0
        vision_total = vision_passed = vision_failed = 0
        diffusers_total = diffusers_passed = diffusers_failed = 0

        # Calculate LLM statistics
        if all_results.get("llm"):
            llm_results_df = all_results["llm"]["results_df"]
            llm_errors_df = all_results["llm"]["errors_df"]
            for _, row in llm_results_df.iterrows():
                export_type = row["export"]
                config_name = row["config_name"]
                model_name = row["model_name"]

                if llm_errors_df.empty:
                    is_error = False
                else:
                    is_error = not llm_errors_df[
                        (llm_errors_df["config_name"] == config_name) & (llm_errors_df["model_name"] == model_name)
                    ].empty

                if export_type == "false":
                    llm_quant_total += 1
                    if not is_error:
                        llm_quant_passed += 1
                    else:
                        llm_quant_failed += 1
                elif export_type == "hf":
                    llm_hf_total += 1
                    if not is_error:
                        llm_hf_passed += 1
                    else:
                        llm_hf_failed += 1
                elif export_type == "onnx":
                    llm_onnx_total += 1
                    if not is_error:
                        llm_onnx_passed += 1
                    else:
                        llm_onnx_failed += 1
                elif export_type == "gguf":
                    llm_gguf_total += 1
                    if not is_error:
                        llm_gguf_passed += 1
                    else:
                        llm_gguf_failed += 1

        # Calculate LLM CLI statistics
        if all_results.get("llm_cli"):
            llm_cli_results_df = all_results["llm_cli"]["results_df"]
            llm_cli_errors_df = all_results["llm_cli"]["errors_df"]
            for _, row in llm_cli_results_df.iterrows():
                config_name = row["config_name"]
                model_name = row["model_name"]

                if llm_cli_errors_df.empty:
                    is_error = False
                else:
                    is_error = not llm_cli_errors_df[
                        (llm_cli_errors_df["config_name"] == config_name)
                        & (llm_cli_errors_df["model_name"] == model_name)
                    ].empty

                llm_cli_total += 1
                if not is_error:
                    llm_cli_passed += 1
                else:
                    llm_cli_failed += 1

        # Vision statistics
        if all_results.get("vision"):
            vision_results_df = all_results["vision"]["results_df"]
            vision_errors_df = all_results["vision"]["errors_df"]
            vision_total = len(vision_results_df)
            vision_failed = len(vision_errors_df)
            vision_passed = vision_total - vision_failed

        # Diffusers statistics
        if all_results.get("diffusers"):
            diffusers_results_df = all_results["diffusers"]["results_df"]
            diffusers_errors_df = all_results["diffusers"]["errors_df"]
            diffusers_total = len(diffusers_results_df)
            diffusers_failed = len(diffusers_errors_df)
            diffusers_passed = diffusers_total - diffusers_failed

        # Write overview.md
        with open(overview_path, "w", encoding="utf-8") as f:
            summary_table = pd.DataFrame(
                [
                    {
                        "Example Path": "torch/language_modeling/llm_ptq",
                        "Case Type": "LLM-Quant",
                        "Total Case": llm_quant_total,
                        "Passed Case": llm_quant_passed,
                        "Failed Case": llm_quant_failed,
                    },
                    {
                        "Example Path": "torch/language_modeling/llm_ptq",
                        "Case Type": "LLM-Export HF",
                        "Total Case": llm_hf_total,
                        "Passed Case": llm_hf_passed,
                        "Failed Case": llm_hf_failed,
                    },
                    {
                        "Example Path": "torch/language_modeling/llm_ptq",
                        "Case Type": "LLM-Export ONNX",
                        "Total Case": llm_onnx_total,
                        "Passed Case": llm_onnx_passed,
                        "Failed Case": llm_onnx_failed,
                    },
                    {
                        "Example Path": "torch/language_modeling/llm_ptq",
                        "Case Type": "LLM-CLI",
                        "Total Case": llm_cli_total,
                        "Passed Case": llm_cli_passed,
                        "Failed Case": llm_cli_failed,
                    },
                    {
                        "Example Path": "torch/language_modeling/llm_ptq",
                        "Case Type": "LLM-Export GGUF",
                        "Total Case": llm_gguf_total,
                        "Passed Case": llm_gguf_passed,
                        "Failed Case": llm_gguf_failed,
                    },
                    {
                        "Example Path": "torch/vision",
                        "Case Type": "PTQ&QAT",
                        "Total Case": vision_total,
                        "Passed Case": vision_passed,
                        "Failed Case": vision_failed,
                    },
                    {
                        "Example Path": "torch/diffusers",
                        "Case Type": "clip_score&fid",
                        "Total Case": diffusers_total,
                        "Passed Case": diffusers_passed,
                        "Failed Case": diffusers_failed,
                    },
                ]
            )
            f.write("## Test Results Overview\n\n")
            f.write(summary_table.to_markdown(index=False))
            f.write("\n\n")

            total_tests = 0
            total_failed = 0
            total_diffs = 0

            # Failed cases
            f.write("## Failed Cases\n\n")
            if all_results.get("llm") and not all_results["llm"]["errors_df"].empty:
                f.write("### LLM Failed Cases\n")
                f.write(all_results["llm"]["errors_df"].to_markdown(index=False))
                f.write("\n\n")
                total_failed += len(all_results["llm"]["errors_df"])
            if all_results.get("llm_cli") and not all_results["llm_cli"]["errors_df"].empty:
                f.write("### LLM CLI Failed Cases\n")
                f.write(all_results["llm_cli"]["errors_df"].to_markdown(index=False))
                f.write("\n\n")
                total_failed += len(all_results["llm_cli"]["errors_df"])
            if all_results.get("vision") and not all_results["vision"]["errors_df"].empty:
                f.write("### Vision Failed Cases\n")
                f.write(all_results["vision"]["errors_df"].to_markdown(index=False))
                f.write("\n\n")
                total_failed += len(all_results["vision"]["errors_df"])
            if all_results.get("diffusers") and not all_results["diffusers"]["errors_df"].empty:
                f.write("### Diffusers Failed Cases\n")
                f.write(all_results["diffusers"]["errors_df"].to_markdown(index=False))
                f.write("\n\n")
                total_failed += len(all_results["diffusers"]["errors_df"])
            if total_failed == 0:
                f.write("No failed cases.\n\n")

            # Cases with differences
            f.write("## Cases with Differences\n\n")
            if all_results.get("llm") and not all_results["llm"]["diffs_df"].empty:
                f.write("### LLM Cases with Differences\n")
                f.write(all_results["llm"]["diffs_df"].to_markdown(index=False))
                f.write("\n\n")
                total_diffs += len(all_results["llm"]["diffs_df"])
            if all_results.get("llm_cli") and not all_results["llm_cli"]["diffs_df"].empty:
                f.write("### LLM CLI Cases with Differences\n")
                f.write(all_results["llm_cli"]["diffs_df"].to_markdown(index=False))
                f.write("\n\n")
                total_diffs += len(all_results["llm_cli"]["diffs_df"])
            if all_results.get("vision") and not all_results["vision"]["diffs_df"].empty:
                f.write("### Vision Cases with Differences\n")
                f.write(all_results["vision"]["diffs_df"].to_markdown(index=False))
                f.write("\n\n")
                total_diffs += len(all_results["vision"]["diffs_df"])
            if all_results.get("diffusers") and not all_results["diffusers"]["diffs_df"].empty:
                f.write("### Diffusers Cases with Differences\n")
                f.write(all_results["diffusers"]["diffs_df"].to_markdown(index=False))
                f.write("\n\n")
                total_diffs += len(all_results["diffusers"]["diffs_df"])
            if total_diffs == 0:
                f.write("No cases with significant differences.\n\n")

            # Summary
            if all_results.get("llm"):
                total_tests += len(all_results["llm"]["results_df"])
            if all_results.get("llm_cli"):
                total_tests += len(all_results["llm_cli"]["results_df"])
            if all_results.get("vision"):
                total_tests += len(all_results["vision"]["results_df"])
            if all_results.get("diffusers"):
                total_tests += len(all_results["diffusers"]["results_df"])

            f.write("## Summary\n\n")
            f.write(f"- **Total Tests**: {total_tests}\n")
            f.write(f"- **Failed Tests**: {total_failed}\n")
            f.write(f"- **Tests with Differences**: {total_diffs}\n")
            f.write(f"- **Passed Tests**: {total_tests - total_failed - total_diffs}\n\n")

            if total_failed == 0 and total_diffs == 0:
                f.write("✅ **All tests passed without any failures or significant differences.**\n")
            elif total_failed == 0:
                f.write("⚠️ **Some tests have differences but no failures.**\n")
            elif total_diffs == 0:
                f.write("❌ **Some tests failed but no significant differences found.**\n")
            else:
                f.write("❌ **There are both failures and differences that need attention.**\n")

        print(f"Overview file created: {overview_path}")
    except Exception as e:
        print(f"Failed to create overview file: {e}")
        overview_path = None

    print(f"\n{'=' * 50}")
    print("Consolidation completed!")
    if excel_path:
        print(f"Excel file: {excel_path}")
    if overview_path:
        print(f"Overview file: {overview_path}")

    return {"excel_path": excel_path, "overview_path": overview_path, "all_results": all_results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Consolidate all analysis results")
    parser.add_argument("--llm_config_csv", type=str, required=True, help="Path to LLM config CSV")
    parser.add_argument("--llm_cli_config_csv", type=str, required=True, help="Path to LLM CLI config CSV")
    parser.add_argument("--llm_golden_csv", type=str, required=True, help="Path to LLM golden CSV")
    parser.add_argument("--vision_golden_csv", type=str, required=False, help="Path to Vision golden CSV")
    parser.add_argument("--diffusers_golden_csv", type=str, required=False, help="Path to Diffusers golden CSV")
    parser.add_argument("--log_dir", type=str, default=".", help="Directory containing log files")
    parser.add_argument("--output_dir", type=str, default=".", help="Output directory for consolidated results")
    parser.add_argument("--skip_vision", action="store_true", help="Skip Vision analysis")
    parser.add_argument("--skip_diffusers", action="store_true", help="Skip Diffusers analysis")
    parser.add_argument(
        "--llm_merged_json",
        type=str,
        default=None,
        help="(Optional) Path to write merged LLM PTQ experiment report JSON",
    )
    parser.add_argument(
        "--llm_cli_merged_json",
        type=str,
        default=None,
        help="(Optional) Path to write merged LLM CLI PTQ experiment report JSON",
    )
    parser.add_argument(
        "--vision_merged_json",
        type=str,
        default=None,
        help="(Optional) Path to write merged Vision experiment report JSON",
    )
    parser.add_argument(
        "--diffusers_merged_json",
        type=str,
        default=None,
        help="(Optional) Path to write merged Diffusers experiment report JSON",
    )
    parser.add_argument(
        "--llm_report_period",
        type=str,
        default="nightly",
        help="Summary scope label for merged LLM JSON, e.g. nightly or weekly",
    )

    args = parser.parse_args()

    # Check if necessary files exist
    required_files = [
        (args.llm_config_csv, "LLM config CSV"),
        (args.llm_cli_config_csv, "LLM CLI config CSV"),
        (args.llm_golden_csv, "LLM golden CSV"),
    ]

    if not args.skip_vision:
        required_files.append((args.vision_golden_csv, "Vision golden CSV"))
    if not args.skip_diffusers:
        required_files.append((args.diffusers_golden_csv, "Diffusers golden CSV"))

    missing_files = []
    for file_path, desc in required_files:
        if not os.path.exists(file_path):
            missing_files.append(f"{desc}: {file_path}")

    if missing_files:
        print("Error: The following required files do not exist:")
        for missing in missing_files:
            print(f"  - {missing}")
        sys.exit(1)

    consolidate_all_results(
        llm_config_csv=args.llm_config_csv,
        llm_cli_config_csv=args.llm_cli_config_csv,
        llm_golden_csv=args.llm_golden_csv,
        vision_golden_csv=args.vision_golden_csv,
        diffusers_golden_csv=args.diffusers_golden_csv,
        log_dir=args.log_dir,
        output_dir=args.output_dir,
        skip_vision=args.skip_vision,
        skip_diffusers=args.skip_diffusers,
        llm_merged_json=args.llm_merged_json,
        llm_cli_merged_json=args.llm_cli_merged_json,
        vision_merged_json=args.vision_merged_json,
        diffusers_merged_json=args.diffusers_merged_json,
        llm_report_period=args.llm_report_period,
    )
