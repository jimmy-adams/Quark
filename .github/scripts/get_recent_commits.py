# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""
Script to get commits from the last <since_hours> hours and generate HTML table rows.
"""

import argparse
import subprocess
import sys
from datetime import datetime, timedelta
from html import escape


def get_commits_since(since_hours=36, branch="main"):
    """
    Get commits from the last N hours on the specified branch.

    Returns a list of tuples: (commit_id, commit_subject, author_email)
    """
    # Calculate the timestamp for N hours ago
    since_time = datetime.now() - timedelta(hours=since_hours)
    since_timestamp = since_time.strftime("%Y-%m-%d %H:%M:%S")

    # Try to use origin/branch first, fall back to branch, then HEAD
    branch_refs = [f"origin/{branch}", branch, "HEAD"]

    for branch_ref in branch_refs:
        # Get commits using git log
        # Format: %H (full commit hash), %s (subject), %ae (author email)
        cmd = [
            "git",
            "log",
            f"--since={since_timestamp}",
            branch_ref,
            "--format=%H|%s|%ae",
            "--no-merges",  # Exclude merge commits
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=".")

            commits = []
            for line in result.stdout.strip().split("\n"):
                if not line.strip():
                    continue
                parts = line.split("|", 2)
                if len(parts) == 3:
                    commit_id = parts[0].strip()
                    subject = parts[1].strip()
                    author_email = parts[2].strip()
                    commits.append((commit_id, subject, author_email))

            return commits

        except subprocess.CalledProcessError:
            # Try next branch reference
            continue

    # If all branch references failed, return empty list
    print(f"Warning: Could not get commits from any of {branch_refs}", file=sys.stderr)
    return []


def generate_html_table_rows(commits, since_hours):
    """
    Generate HTML table rows for commits.

    Args:
        commits: List of tuples (commit_id, commit_subject, author_email)
        since_hours: Number of hours to display in the "no commits" message

    Returns HTML string with table rows (without <tbody> tags).
    """
    if not commits:
        return f'<tr><td colspan="4" style="font-size: 14px; border: 1px solid #ddd; background-color: #fff; text-align: center; padding: 10px;">No commits found in the last {since_hours} hours</td></tr>'

    rows = []
    for idx, (commit_id, subject, author_email) in enumerate(commits, start=1):
        # Escape HTML special characters
        commit_id_short = escape(commit_id[:7])
        subject_escaped = escape(subject)
        author_email_escaped = escape(author_email)

        row = f"""                                    <tr>
                                        <td style="font-size: 14px; border: 1px solid #ddd; background-color: #fff;">{idx}</td>
                                        <td style="font-size: 14px; border: 1px solid #ddd; background-color: #fff;"><code>{commit_id_short}</code></td>
                                        <td style="font-size: 14px; border: 1px solid #ddd; background-color: #fff;">{subject_escaped}</td>
                                        <td style="font-size: 14px; border: 1px solid #ddd; background-color: #fff;">{author_email_escaped}</td>
                                    </tr>"""
        rows.append(row)

    return "\n".join(rows)


def get_specific_commit(commit_sha):
    """
    Get details for a specific commit.

    Returns a list with a single tuple: (commit_id, commit_subject, author_email)
    """
    cmd = [
        "git",
        "log",
        "-1",
        commit_sha,
        "--format=%H|%s|%ae",
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=".")

        line = result.stdout.strip()
        if not line:
            return []

        parts = line.split("|", 2)
        if len(parts) == 3:
            commit_id = parts[0].strip()
            subject = parts[1].strip()
            author_email = parts[2].strip()
            return [(commit_id, subject, author_email)]

    except subprocess.CalledProcessError as e:
        print(f"Error: Could not get commit {commit_sha}: {e}", file=sys.stderr)

    return []


def main():
    parser = argparse.ArgumentParser(description="Get commits from the last N hours and generate HTML table rows.")
    parser.add_argument("--hours", type=int, default=36, help="Number of hours to look back (default: 36)")
    parser.add_argument("--branch", type=str, default="main", help="Branch to check (default: main)")
    parser.add_argument(
        "--commit", type=str, help="Specific commit SHA to get details for (overrides --hours and --branch)"
    )
    parser.add_argument("--output", type=str, help="Output file path. If not specified, prints to stdout.")
    parser.add_argument(
        "--authors-output",
        type=str,
        help="Output file path for author emails (comma-separated). If not specified, prints to stdout.",
    )

    args = parser.parse_args()

    # Get commits
    if args.commit:
        commits = get_specific_commit(args.commit)
        since_hours = 0  # Not used for specific commit
    else:
        commits = get_commits_since(args.hours, args.branch)
        since_hours = args.hours

    # Generate HTML table rows
    html_rows = generate_html_table_rows(commits, since_hours)

    # Extract unique author emails (convert to lowercase for deduplication)
    author_emails = sorted({email.lower() for _, _, email in commits if email})  # pragma: no cover

    # Output HTML table rows
    if args.output:
        with open(args.output, "w") as f:
            f.write(html_rows)
        print(f"HTML table rows written to {args.output}")
    else:
        print(html_rows)

    # Output author emails
    authors_str = ",".join(author_emails)
    if args.authors_output:
        with open(args.authors_output, "w") as f:
            f.write(authors_str)
        print(f"Author emails written to {args.authors_output}")
    else:
        if authors_str:
            print(f"Author emails: {authors_str}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
