#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import argparse
import json
import os
import paramiko
import sys
from typing import List, Optional


GITHUB_RUNNERS_JSON = os.path.join(os.path.dirname(os.path.realpath(__file__)), "github_runners.json")

STATUS_MAP = {
    "offline": "stop",
    "online": "start",
}


def _load_github_runners_json(filepath: str):
    data = None
    try:
        with open(filepath, "r") as f:
            data = json.load(f)

    except FileNotFoundError:
        raise FileNotFoundError(f"Error: File not found at {filepath}")
    except json.JSONDecodeError:
        raise json.JSONDecodeError(f"Error: Invalid JSON format in {filepath}")
    return data


def list_servers(filepath: Optional[str] = GITHUB_RUNNERS_JSON):
    """Loads a JSON file and lists servers.

    Args:
        filepath: The path to the JSON file.

    E.g.
    Servers:
            1: xcomx300-1
            2: xcomx250-1
            3: xcomx250-2

    Returns:
        None. Prints the server hostname/IP.
    """
    data = _load_github_runners_json(filepath)
    print("Servers:")
    for idx, server in enumerate(data.keys()):
        print(f"\t{idx + 1}: {server}")


def list_runners(
    servers: Optional[List[str]] = None, filepath: Optional[str] = GITHUB_RUNNERS_JSON
):
    """Loads a JSON file and lists servers.

    Args:
        servers: Servers to list their runners
        filepath: The path to the JSON file.

    E.g.
    Runners:
            Server xcomx300-1
                    Runner 1: xcomx300-1-1  Account: z1aieinfra     Path: /scratch/actions-runner-1
                    Runner 2: xcomx300-1-2  Account: z1aieinfra     Path: /scratch/actions-runner-2
                    Runner 3: xcomx300-1-3  Account: z1aieinfra     Path: /scratch/actions-runner-3
                    Runner 4: xcomx300-1-4  Account: z1aieinfra     Path: /scratch/actions-runner-4

    Returns:
        None. Prints the server hostname/IP.
    """
    data = _load_github_runners_json(filepath)
    if servers is None:
        servers = data.keys()
    else:
        assert isinstance(servers, list)
        assert all(
            server in data.keys() for server in servers
        ), f"Invalid server name at {servers}."

    print("Runners:")
    idx = 1
    for server in servers:
        print(f"\tServer {server}")
        runner_names = data[server].keys()
        for runner_name in runner_names:
            runner = data[server][runner_name]
            print(
                f"\t\tRunner {idx}: {runner_name}\tAccount: {runner['account']}\tPath: {runner['runner_path']}"
            )
            idx += 1


def get_runners(
    server: str,
    runner: Optional[str] = None,
    filepath: Optional[str] = GITHUB_RUNNERS_JSON,
):
    """Return the runner metadata on server

    All runners are returned if none is specified.
    E.g.
        {
            "xcomx250-2-2":
                {
                    "account": "z1aieinfra",
                    "runner_path": "/scratch/actions-runner-2"
                }
        }
    """

    data = _load_github_runners_json(filepath)
    assert server in data.keys(), f"Invalid server name ({server})."
    assert (
        runner is None or runner in data[server].keys()
    ), f"Invalid runner name ({runner} at server {server}."
    return {runner: data[server][runner]} if runner is not None else data[server]


def get_servers(
    server: Optional[str] = None, filepath: Optional[str] = GITHUB_RUNNERS_JSON
):
    """Return the server metadata

    All servers are returned if none is specified.
    E.g.
        { "xcomx300-1": {
              "xcomx300-1-1": {
                  "account": "z1aieinfra",
                  "runner_path": "/scratch/actions-runner-1"
              },
              "xcomx300-1-2": {
                  "account": "z1aieinfra",
                  "runner_path": "/scratch/actions-runner-2"
              },
              "xcomx300-1-3": {
                  "account": "z1aieinfra",
                  "runner_path": "/scratch/actions-runner-3"
              },
              "xcomx300-1-4": {
                  "account": "z1aieinfra",
                  "runner_path": "/scratch/actions-runner-4"
              }
          }
        }
    """

    data = _load_github_runners_json(filepath)
    assert server is None or server in data.keys(), f"Invalid server name at {server}."
    return {server: data[server]} if server is not None else data


def _execute_command_over_ssh(
    server: str, username: str, private_key_path: str, command: str, debug=True
):
    """Executes a command over SSH and return True if successful, False otherwise."""

    with _ssh_key_based_connect(server, username, private_key_path) as connection:
        _stdin, stdout, stderr = connection.exec_command(command)
        stdout_lines = stdout.read().decode()
        stderr_lines = stderr.read().decode()
        if len(stderr_lines) > 0:
            if debug:
                for line in stderr_lines.split("\n"):
                    print(line)
            return False
        for line in stdout_lines.split("\n"):
            print(line)
        return True


def get_runner_status(
    server: str, username: str, private_key_path: str, runner_path: str
):
    """Returns the Github Actions Runner status"""

    print(f"Getting status for {username}@{server}:{runner_path}...")
    command = f"cd {runner_path} && sudo {runner_path}/svc.sh status"
    if not _execute_command_over_ssh(server, username, private_key_path, command):
        print("Failed.")
        sys.exit(1)
    print("Success.")


def set_runner_status(
    server: str, username: str, private_key_path: str, runner_path: str, status: str
):
    """Sets the Github Actions Runner status"""
    print(f"Setting status {status} for {username}@{server}:{runner_path}...")

    assert (
        status in STATUS_MAP.values()
    ), f"Invalid status ({status}). Must be one of {STATUS_MAP.values()}"
    command = (
        f"cd {runner_path} && hostname && pwd && sudo {runner_path}/svc.sh {status}"
    )
    if not _execute_command_over_ssh(server, username, private_key_path, command):
        print("Failed.")
        sys.exit(1)
    print("Success.")


def _ssh_key_based_connect(server: str, account: str, private_key: str):
    pkey = paramiko.PKey.from_path(private_key)
    client = paramiko.SSHClient()
    policy = paramiko.AutoAddPolicy()
    client.set_missing_host_key_policy(policy)
    client.connect(server, username=account, pkey=pkey)
    return client


def main():
    parser = argparse.ArgumentParser(description="Build Docker images.")
    parser.add_argument(
        "--list-runners",
        action="store_true",
        help="List supported Github Actions Runners instances.",
    )
    parser.add_argument(
        "--list-servers",
        action="store_true",
        help="List supported Servers that run Github Actions Runners instances.",
    )
    parser.add_argument(
        "--get-status",
        action="store_true",
        help="Fetches the status of the selected Github Actions Runners.",
    )
    parser.add_argument(
        "--set-status",
        choices=["offline", "online"],
        help="Change/ the status of a Github Actions Runner.",
    )
    parser.add_argument(
        "--runners",
        default=None,
        help="Runners to change the status of. When not specified, all runners are selected. E.g. xcomx300-1-1,xcomx300-1-4",
    )
    parser.add_argument(
        "--server", default=None, help="Server to change the status of. E.g. xcomx300-1"
    )
    parser.add_argument(
        "--private-key",
        default=f"{os.environ['HOME']}/.ssh/id_rsa",
        help="SSH Private key path for connecting to server. Defaults to ~/.ssh/id_rsa",
    )

    args = parser.parse_args()

    if args.list_servers:
        list_servers()
    elif args.list_runners:
        list_runners()
    elif args.get_status is True or args.set_status is not None:
        all_servers = get_servers()
        if (
            args.server is not None and args.server not in all_servers.keys()
        ):
            print("Server must be specified.")
            sys.exit(1)
        server = args.server
        all_runners = get_runners(server)
        runners_name = (
            args.runners.split(",") if args.runners is not None else all_runners.keys()
        )
        if not all(
            r in all_runners.keys() for r in runners_name
        ):
            print(f"Runner not found at server {server}.")
            sys.exit(1)

        private_key_path = args.private_key
        # Check whether the private key path is an existing file
        if not os.path.isfile(private_key_path):
            print(f"Error: Private key file not found at {private_key_path}")
            sys.exit(1)
        for runner_name in runners_name:
            runner_meta = all_runners[runner_name]

            if args.get_status is True:
                get_runner_status(
                    server=server,
                    username=runner_meta["account"],
                    private_key_path=private_key_path,
                    runner_path=runner_meta["runner_path"],
                )
            elif args.set_status is not None:
                set_runner_status(
                    server=server,
                    username=runner_meta["account"],
                    private_key_path=private_key_path,
                    runner_path=runner_meta["runner_path"],
                    status=STATUS_MAP[args.set_status],
                )
    else:
        print(
            "Invalid command. "
            "At least one of [--list-servers, --list-runners, --get-status, --set-status] must be specified!\n\n"
        )
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
