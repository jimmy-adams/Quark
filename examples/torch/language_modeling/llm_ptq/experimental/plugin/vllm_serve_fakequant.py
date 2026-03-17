#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Serve Quark fakequant models with vLLM."""

import os
import sys

import uvloop
import vllm
from common import find_repo_root
from packaging import version
from vllm.entrypoints.openai.api_server import run_server
from vllm.entrypoints.openai.cli_args import make_arg_parser

vllm_version = version.parse(vllm.__version__)
if vllm_version <= version.parse("0.11.0"):
    from vllm.executor.ray_distributed_executor import RayDistributedExecutor  # noqa: E402
    from vllm.utils import FlexibleArgumentParser  # noqa: E402
else:
    from vllm.utils.argparse_utils import FlexibleArgumentParser  # noqa: E402
    from vllm.v1.executor.ray_executor import RayDistributedExecutor  # noqa: E402

additional_env_vars = {
    "QUANT_DATASET",
    "QUANT_CALIB_SIZE",
    "QUANT_CFG",
}

RayDistributedExecutor.ADDITIONAL_ENV_VARS.update(additional_env_vars)


def main() -> None:
    # Create parser that handles both quant and serve arguments
    parser = FlexibleArgumentParser(description="vLLM model server with Quark quantization support")
    parser.add_argument("model", type=str, help="The path or name of the model to serve")
    parser.add_argument(
        "--quant-cfg",
        type=str,
        default=None,
        help="Path to Quark quantization config JSON file or scheme name",
    )
    parser.add_argument(
        "--quant-dataset",
        type=str,
        default="cnn_dailymail",
        help="Calibration dataset name",
    )
    parser.add_argument(
        "--quant-calib-size",
        type=str,
        default="512",
        help="Number of calibration samples",
    )
    parser = make_arg_parser(parser)

    # Ensure workers can import our custom worker module when using spawn
    repo_root = find_repo_root()
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    os.environ["PYTHONPATH"] = os.environ.get("PYTHONPATH", "") + ":" + f"{repo_root}"

    # Default to our Quark FakeQuantWorker if user doesn't specify a worker class
    parser.set_defaults(worker_cls="quark.experimental.plugin.fakequant_worker.QuarkFakeQuantWorker")

    # Parse arguments
    args = parser.parse_args()

    # Set quantization env vars from CLI args so Ray workers receive them via ADDITIONAL_ENV_VARS
    if args.quant_cfg is not None:
        os.environ["QUANT_CFG"] = args.quant_cfg
    os.environ["QUANT_DATASET"] = args.quant_dataset
    os.environ["QUANT_CALIB_SIZE"] = str(args.quant_calib_size)

    # Quark fake-quant uses observers that are incompatible with torch.compile + CUDA graph.
    # Enforce eager to avoid dynamo graph breaks during warmup.
    if args.quant_cfg is not None:
        args.enforce_eager = True

    # Run the server
    uvloop.run(run_server(args))


if __name__ == "__main__":
    main()
