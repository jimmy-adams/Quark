#!/usr/bin/env python3
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

import argparse
import os
import re


def parse_analyze_log(log_file_path):
    """
    Parse analyze_timm.log to extract test results.

    Expected format in the log:
    - Lines like: index: 1 name: model_name  save log to: /path/to/model_name.txt
    - Summary line: Total model: X  and amond them  Y  model failed

    Returns:
        tuple: (total_models, failed_models, failed_model_list)
    """
    if not os.path.exists(log_file_path):
        print(f"Warning: {log_file_path} does not exist")
        return 0, 0, []

    failed_models = []
    total_models = 0
    failed_count = 0

    # Regex to match lines like: index: 1 name: model_name  save log to: ...
    failed_pattern = re.compile(r"index:\s*\d+\s+name:\s*(\S+)\s+save log to:")
    # Regex to match summary line: Total model: X  and amond them  Y  model failed
    summary_pattern = re.compile(r"Total model:\s*(\d+)\s+and amond them\s+(\d+)\s+model failed")

    with open(log_file_path, encoding="utf-8") as f:
        for line in f:
            # Check for failed model entries
            match = failed_pattern.search(line)
            if match:
                model_name = match.group(1)
                failed_models.append(model_name)

            # Check for summary line
            summary_match = summary_pattern.search(line)
            if summary_match:
                total_models = int(summary_match.group(1))
                failed_count = int(summary_match.group(2))

    # Verify counts match
    if failed_count != len(failed_models):
        print(f"Warning: Summary shows {failed_count} failed models, but found {len(failed_models)} in log")

    return total_models, failed_count, failed_models


def generate_html_body(total_models, failed_count, failed_models, run_url):
    """
    Generate HTML email body.

    Args:
        total_models: Total number of models tested
        failed_count: Number of failed models
        failed_models: List of failed model names
        run_url: GitHub Actions run URL

    Returns:
        str: HTML formatted email body
    """
    success_rate = 0.0
    if total_models > 0:
        success_rate = ((total_models - failed_count) / total_models) * 100

    status_emoji = "✅" if failed_count == 0 else "❌"
    status_text = "All models passed" if failed_count == 0 else f"{failed_count} model(s) failed"

    html = f"""<!DOCTYPE html>
<html>
<head>
    <style>
        body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
        h2 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
        h3 {{ color: #34495e; margin-top: 20px; }}
        ul {{ list-style-type: none; padding-left: 0; }}
        li {{ padding: 5px 0; }}
        .summary {{ background-color: #f8f9fa; padding: 15px; border-radius: 5px; margin: 15px 0; }}
        .summary-item {{ margin: 8px 0; }}
        .status-pass {{ color: #27ae60; font-weight: bold; }}
        .status-fail {{ color: #e74c3c; font-weight: bold; }}
        .failed-models {{ background-color: #fff5f5; padding: 15px; border-left: 4px solid #e74c3c; margin: 15px 0; }}
        .failed-models li {{ color: #c0392b; font-family: monospace; }}
        a {{ color: #3498db; text-decoration: none; }}
        a:hover {{ text-decoration: underline; }}
    </style>
</head>
<body>
    <h2>Weekly Timm Examples Regression Test Results</h2>

    <div class="summary">
        <h3>Summary</h3>
        <div class="summary-item"><strong>Status:</strong> <span class="{"status-pass" if failed_count == 0 else "status-fail"}">{status_emoji} {status_text}</span></div>
        <div class="summary-item"><strong>Total Models:</strong> {total_models}</div>
        <div class="summary-item"><strong>Passed Models:</strong> {total_models - failed_count}</div>
        <div class="summary-item"><strong>Failed Models:</strong> {failed_count}</div>
        <div class="summary-item"><strong>Success Rate:</strong> {success_rate:.1f}%</div>
        <div class="summary-item"><strong>Run URL:</strong> <a href="{run_url}">View Full Results and Logs</a></div>
    </div>
"""

    if failed_count > 0 and failed_models:
        html += """
    <div class="failed-models">
        <h3>❌ Failed Models</h3>
        <ul>
"""
        for model in failed_models:
            html += f"            <li>{model}</li>\n"

        html += """        </ul>
        <p><em>Please download the artifacts from the run URL above to see detailed logs for each failed model.</em></p>
    </div>
"""
    else:
        html += """
    <div style="background-color: #d4edda; padding: 15px; border-left: 4px solid #28a745; margin: 15px 0;">
        <p style="color: #155724; margin: 0;"><strong>🎉 Congratulations! All models passed the quantization test.</strong></p>
    </div>
"""

    html += """
</body>
</html>
"""

    return html


def main():
    parser = argparse.ArgumentParser(description="Analyze weekly Timm regression results and generate email report.")
    parser.add_argument("--analyze_log", required=True, help="Path to analyze_timm.log file")
    parser.add_argument("--output_html", required=True, help="Path to output HTML file for email body")
    parser.add_argument("--run_url", required=True, help="GitHub Actions run URL")
    args = parser.parse_args()

    # Parse the analyze log
    total_models, failed_count, failed_models = parse_analyze_log(args.analyze_log)

    # Generate HTML email body
    html_body = generate_html_body(total_models, failed_count, failed_models, args.run_url)

    # Ensure parent directories exist
    os.makedirs(os.path.dirname(args.output_html) or ".", exist_ok=True)

    # Write output
    with open(args.output_html, "w", encoding="utf-8") as f:
        f.write(html_body)

    print(f"Total models: {total_models}")
    print(f"Failed models: {failed_count}")
    if failed_models:
        print(f"Failed model list: {', '.join(failed_models)}")
    print(f"Email HTML written to: {args.output_html}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
