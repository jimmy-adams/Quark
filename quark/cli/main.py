#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
'''
========================================================
AMD Quark Command Line Interface
========================================================

--------------------------------------------------------
Notes
--------------------------------------------------------
- help screens for subcommands come up if you move the -h to after the command name

python main.py -h                -- gives main help menu and lists subparsers
python main.py torch-llm-ptq -h  -- gives help menu for torch-llm-ptq command

--------------------------------------------------------
Asumptions
--------------------------------------------------------

 - Quark is already installed and can be called on with #import quark
 - Same for dependencies like #import onnxruntime

--------------------------------------------------------
Example Recipes
--------------------------------------------------------

# Replace with input and output directories of your choice:
MODEL_DIR=/scratch/agerdela/models/Llama-3.1-8b/
OUTPUT_DIR=my_output_dir/

# Simple Torch PTQ Perplexity eval.
python main.py torch-llm-ptq --model_dir $MODEL_DIR --skip_quantization

# MX Quantization
python main.py torch-llm-ptq --model_dir /scratch/agerdela/models/Llama-3.1-8b/ --output_dir $OUTPUT_DIR --quant_scheme w_mxfp8 --num_calib_data 32 --group_size 32
'''

# Gracefully handle package import, as user may not be aware of dependencies.
try:
    import argparse
except ImportError:
    print("AMD Quark CLI dependencies need to be installed with `pip3 install -r requirements.txt`.")
    exit(1)

# Subcommand parsers, defined in separate files.
import quark.cli.onnx_ptq as onnx_ptq
import quark.cli.torch_llm_ptq as torch_llm_ptq


def get_cli_parser() -> argparse.ArgumentParser:
    """
This function registers all subcommand parsers with the central parser, and return the master parser.
Subcommand parsers are defined in separate files.
Subcommand parsers have a consistent structure, set by the BaseQuarkCLICommand class, which they inherit from.
    """

    # Create the top-level parser.
    parser = argparse.ArgumentParser(prog='quark-cli', description="AMD Quark Model Optimizer CLI")
    subparsers = parser.add_subparsers(required=True,
                                       title='subcommands',
                                       description='Available Quark CLI commands',
                                       help='-h after command for additional help')

    onnx_ptq_parser = subparsers.add_parser('onnx-ptq', help='ONNX workflow Post-Training Quantization')
    onnx_ptq.OnnxPTQ_CLI.register_subcommand(onnx_ptq_parser)
    onnx_ptq_parser.set_defaults(func=onnx_ptq.OnnxPTQ_CLI)

    torch_llm_ptq_parser = subparsers.add_parser('torch-llm-ptq', help='PyTorch LLM Post-Training Quantization')
    torch_llm_ptq.TorchLLM_PTQ_CLI.register_subcommand(torch_llm_ptq_parser)
    torch_llm_ptq_parser.set_defaults(func=torch_llm_ptq.TorchLLM_PTQ_CLI)

    return parser


def main(raw_args=None) -> None:
    """
The entry-point to the Quark CLI. This function globally captures a list of user-provided command-line arguments,
and feeds those forward into the appropriate subcommand's parser.
    """

    parser = get_cli_parser()
    args, unknown_args = parser.parse_known_args(raw_args)

    assert (hasattr(args, "func"))  # Check if my_subparser.set_defaults(func=my_function) is set up properly.

    # Instantiate and run the command
    # Assumes register_subcommand uses set_defaults(func=CommandClass)
    command_instance = args.func(parser, args, unknown_args)
    command_instance.run()


if __name__ == "__main__":
    main()
