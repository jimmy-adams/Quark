#!/usr/bin/env python3
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""
Generate email HTML from PR info JSON and email template.

This script reads PR information from pr_info.json (written by the get_pr_info
step in the workflow) and generates the final email HTML by substituting
placeholders in the email template.

Usage:
    python generate_email_html.py

Environment variables:
    GITHUB_WORKSPACE: Path to the repository root (required)

Input files:
    - $GITHUB_WORKSPACE/pr_info.json: PR information (see schema below)
    - $GITHUB_WORKSPACE/.github/config/pr_merge_failed_checks_email_template.html: Email template

Output files:
    - $GITHUB_WORKSPACE/email_body.html: Generated email HTML

pr_info.json schema:
    {
      "pr": {
        "number": string,        // PR number
        "title": string,         // PR title
        "repository": string     // Full repo name (owner/repo)
      },
      "merger": {
        "name": string,          // GitHub username of user who merged
        "email": string,         // Email of user who merged
        "last_comment": string,  // Last comment left by merger on the PR (may be empty)
        "last_comment_date": string  // ISO date of the last comment (may be empty)
      },
      "github": {
        "server_url": string     // GitHub server URL (e.g., https://github.com)
      },
      "checks": {
        "failed_count": number,  // Count of failed/timed_out checks
        "html_table_rows": string  // Pre-rendered HTML table rows for all checks
      }
    }
"""

import html as html_escape
import json
import os
import re
from datetime import datetime


def convert_markdown_to_html(text: str) -> str:
    """Convert basic markdown patterns to HTML."""
    # Convert markdown code blocks (preserve language if present)
    text = re.sub(
        r"```(\w+)?\n(.*?)```",
        r'<pre style="background-color: #f5f5f5; padding: 10px; border-radius: 4px; '
        r'overflow-x: auto;"><code>\2</code></pre>',
        text,
        flags=re.DOTALL,
    )
    # Convert inline code
    text = re.sub(
        r"`([^`]+)`",
        r'<code style="background-color: #f5f5f5; padding: 2px 4px; border-radius: 3px; '
        r'font-family: monospace;">\1</code>',
        text,
    )
    # Convert line breaks
    text = text.replace("\n", "<br>")
    return text


def format_comment_date(date_str: str) -> str:
    """Format ISO date string to human-readable format."""
    if not date_str:
        return ""
    try:
        comment_date = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        return comment_date.strftime("%Y-%m-%d %H:%M:%S UTC")
    except (ValueError, TypeError):
        return date_str


def build_merger_comment_html(comment: str, comment_date: str) -> str:
    """Build HTML for the merger's comment section."""
    if comment:
        # Escape and convert markdown to HTML
        comment_text = html_escape.escape(comment)
        comment_text = convert_markdown_to_html(comment_text)

        # Format date
        formatted_date = format_comment_date(comment_date)
        escaped_date = html_escape.escape(formatted_date)

        return f'<em style="color: #666; font-size: 12px;">({escaped_date})</em><br>{comment_text}'
    else:
        return (
            '<em style="color: #cc0000;">Merger did not leave a justification comment '
            "for merging a PR with CI/CD failures.</em>"
        )


def main():
    # Get workspace path from environment
    workspace = os.environ.get("GITHUB_WORKSPACE", "")
    if not workspace:
        raise ValueError("GITHUB_WORKSPACE environment variable is required")

    # Read PR info from JSON file
    pr_info_path = os.path.join(workspace, "pr_info.json")
    with open(pr_info_path) as f:
        pr_info = json.load(f)

    # Extract values from JSON structure
    pr_number = pr_info["pr"]["number"]
    pr_title = html_escape.escape(pr_info["pr"]["title"])
    repository = pr_info["pr"]["repository"]
    merged_by_name = html_escape.escape(pr_info["merger"]["name"])
    merged_by_email = html_escape.escape(pr_info["merger"]["email"])
    last_merger_comment = pr_info["merger"]["last_comment"] or ""
    last_merger_comment_date = pr_info["merger"]["last_comment_date"] or ""
    github_server_url = pr_info["github"]["server_url"]
    failed_checks_count = str(pr_info["checks"]["failed_count"])
    failed_checks_html = pr_info["checks"]["html_table_rows"] or ""

    # Read the email template
    template_path = os.path.join(workspace, ".github/config/pr_merge_failed_checks_email_template.html")
    with open(template_path) as f:
        template = f.read()

    # Build merger comment HTML
    merger_comment_html = build_merger_comment_html(last_merger_comment, last_merger_comment_date)

    # Replace placeholders in template
    email_html = template.replace("<!-- PR_NUMBER -->", pr_number)
    email_html = email_html.replace("<!-- PR_TITLE -->", pr_title)
    email_html = email_html.replace("<!-- MERGED_BY_NAME -->", merged_by_name)
    email_html = email_html.replace("<!-- MERGED_BY_EMAIL -->", merged_by_email)
    email_html = email_html.replace("<!-- FAILED_CHECKS_COUNT -->", failed_checks_count)
    email_html = email_html.replace("<!-- REPOSITORY -->", repository)
    email_html = email_html.replace("<!-- GITHUB_SERVER_URL -->", github_server_url)
    email_html = email_html.replace("<!-- FAILED_CHECKS_TABLE_ROWS_MARKER -->", failed_checks_html)
    email_html = email_html.replace("<!-- MERGER_COMMENT -->", merger_comment_html)

    # Write the final email HTML
    email_body_path = os.path.join(workspace, "email_body.html")
    with open(email_body_path, "w") as f:
        f.write(email_html)

    print("Email HTML generated successfully")


if __name__ == "__main__":
    main()
