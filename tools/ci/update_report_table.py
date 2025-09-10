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
        # pandas cannot use markdown format, so needs to process.
        link_df = pd.read_csv(
            file_path, index_col=None, sep="|", skiprows=[1], skipinitialspace=True, dtype={"regression_level": str}
        )
        link_df = link_df.drop(columns=[link_df.columns[0], link_df.columns[-1]])
        link_df.columns = link_df.columns.str.strip()

        regression_level = str(regression_level).strip()
        link_df["regression_level"] = link_df["regression_level"].astype(str).str.strip()
        link_df = link_df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)
        print(link_df)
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
            link_df.loc[has_index, "quark_version"] = commit_id
            print(f"Updated value: {link_df.loc[has_index, 'quark_version'].values}")
    else:
        link_df = pd.DataFrame(columns=["regression_level", "framework", "platform", "quark_version", "link"])
        link_df = link_df.astype(
            {"regression_level": str, "framework": str, "platform": str, "quark_version": str, "link": str}
        )
        add_new_line(regression_level, framework, platform, commit_id, link, link_df)
    print(link_df)
    # new created link_table.md use same align rule like previous.
    link_df = link_df.to_markdown(index=False, colalign=("left", "left", "left", "left", "left"))
    with open(file_path, "w") as f:
        f.write(link_df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Update link in table.")
    parser.add_argument("--report_path", help="Path of the new test report.")
    parser.add_argument("--repo", help="the repo name, used in page link.")
    args = parser.parse_args()
    report_path = args.report_path
    repo = args.repo
    commit_id = get_commit_id_from_record(report_path)
    if commit_id == "None":
        print(f"File {os.path.join(report_path, '_sources/quant_env.md.txt')} not exist or 'quark_version' not found")
    elif "unknown" in commit_id:
        print(
            f"Found 'quark_version' in file {os.path.join(report_path, '_sources/quant_env.md.txt')} but 'unknown' exist"
        )
    else:
        update_table(report_path, commit_id, repo)
