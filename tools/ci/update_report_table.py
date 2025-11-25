#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import argparse
import os
import re

import pandas as pd


# get the current quark_version in nightly_torch_linux_gpu_amd/_sources/quant_env.md.txt,
def get_commit_id_from_record(report_path):
    commit_id = "None"
    file_path = os.path.join(report_path, "_sources/quant_env.md.txt")
    pattern = re.compile(r"quark_version:\s+[^\s]+\+([a-f0-9]{7})")
    if os.path.exists(file_path):
        with open(file_path) as file:
            content = file.read()
        match = pattern.search(content)
        if match:
            commit_id = match.group(1)
            print(f"commit id in test report is: {commit_id}")
    return commit_id


def add_new_line(regression_level, framework, platform, commit_id, link, df):
    print("do not have this line")
    new_row = {
        "regression_level": str(regression_level).strip(),
        "framework": str(framework).strip(),
        "platform": str(platform).strip(),
        "quark_version": str(commit_id).strip(),
        "link": str(link).strip(),
    }
    print(f"Adding new row: {new_row}")
    print(f"DataFrame dtypes before adding: {df.dtypes.to_dict()}")
    df.loc[len(df)] = new_row
    print(f"DataFrame after adding new row:\n{df}")
    print(f"DataFrame dtypes after adding: {df.dtypes.to_dict()}")


# if already has this file and this link, update the commit id in md; if not, add this line in md
def update_table(report_path, commit_id, repo):
    index_path = os.path.dirname(report_path)
    file_path = os.path.join(index_path, "link_table.md")
    print(file_path)

    parts = report_path.split("_")
    if "/" in report_path:
        regression_level = report_path.split("/")[1].split("_")[0]
    else:
        regression_level = report_path.split("_")[0]
    framework = parts[1]
    platform = "_".join(parts[2:])
    link = "[report link](https://pages.gitenterprise.xilinx.com/" + repo + "/" + report_path + ")"

    if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
        # Manually parse Markdown table instead of using pandas read_csv
        rows = []
        with open(file_path) as f:
            lines = f.readlines()

        # Skip header separator line and extract data rows
        for i in range(2, len(lines)):
            line = lines[i].strip()
            if line and line.startswith("|"):
                parts = [str(p.strip()) for p in line.split("|")[1:6]]
                if len(parts) >= 5:
                    rows.append(parts)
        # Create DataFrame from parsed data
        link_df = pd.DataFrame(
            rows, columns=["regression_level", "framework", "platform", "quark_version", "link"], dtype=str
        )
        link_df = link_df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)

        for col in link_df.columns:
            link_df[col] = link_df[col].astype(str).str.strip()
        link_df["quark_version"] = link_df["quark_version"].astype(str).str.strip()
        link_df["framework"] = link_df["framework"].str.strip()
        link_df["platform"] = link_df["platform"].str.strip()

        regression_level = str(regression_level).strip()

        has_index = link_df.index[
            (link_df["regression_level"] == regression_level)
            & (link_df["framework"] == framework)
            & (link_df["platform"] == platform)
        ]

        if has_index.to_list() == []:
            add_new_line(regression_level, framework, platform, commit_id, link, link_df)
        else:
            print("have this line, update commit id")
            tmp_idx = has_index.to_list()[0]
            print(f"Updating row at index {tmp_idx}, current value: {link_df.loc[has_index, 'quark_version'].values}")
            # Ensure commit_id is converted to string type
            link_df.loc[has_index, "quark_version"] = str(commit_id).strip()
            print(f"Updated value: {link_df.loc[has_index, 'quark_version'].values}")
    else:
        # File doesn't exist or is empty, create a new DataFrame
        link_df = pd.DataFrame(columns=["regression_level", "framework", "platform", "quark_version", "link"])
        # Ensure all columns are string type
        for col in link_df.columns:
            link_df[col] = link_df[col].astype(str)
        add_new_line(regression_level, framework, platform, commit_id, link, link_df)

    print(link_df)

    # Manually generate Markdown table to avoid Pandas auto-formatting
    def dataframe_to_markdown(df):
        """Generate Markdown table with aligned columns"""
        col_widths = {col: max(df[col].apply(lambda x: len(str(x))).max(), len(col)) for col in df.columns}
        headers = "| " + " | ".join(f"{col:<{col_widths[col]}}" for col in df.columns) + " |\n"
        separators = "| " + " | ".join(":" + "-" * (col_widths[col] - 1) for col in df.columns) + " |\n"
        rows = ""
        for _, row in df.iterrows():
            row_str = " | ".join(f"{str(row[col]):<{col_widths[col]}}" for col in df.columns)
            rows += f"| {row_str} |\n"
        return headers + separators + rows

    # Use manually generated Markdown table
    link_df_md = dataframe_to_markdown(link_df)

    with open(file_path, "w") as f:
        f.write(link_df_md)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Update link in table.")
    parser.add_argument("--report_path", help="Path of the new test report.")
    parser.add_argument("--repo", help="the repo name, used in page link.")
    parser.add_argument("--commit_id", help="the commit id, used in page link.")
    args = parser.parse_args()
    report_path = args.report_path
    repo = args.repo
    commit_id = args.commit_id
    if commit_id == "None":
        print(f"File {os.path.join(report_path, '_sources/quant_env.md.txt')} not exist or 'quark_version' not found")
    elif "unknown" in commit_id:
        print(
            f"Found 'quark_version' in file {os.path.join(report_path, '_sources/quant_env.md.txt')} but 'unknown' exist"
        )
    else:
        update_table(report_path, commit_id, repo)
