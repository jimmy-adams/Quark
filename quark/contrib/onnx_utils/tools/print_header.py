# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.

import argparse

import ryzenai_onnx_utils.proto.external_data_pb2 as external_data


def print_header_content(header: external_data.Header) -> None:
    """Print the content of the header proto in a readable format."""
    print("=" * 60)
    print("HEADER CONTENT")
    print("=" * 60)

    # Print external data info
    print("\nEXTERNAL DATA:")
    print(f"  Filename: {header.external_data.filename}")
    print(f"  NPU: {header.external_data.npu}")
    print(f"  GPU: {header.external_data.gpu}")
    print(f"  Embedding: {header.external_data.embedding}")

    # Print operators
    print(f"\nOPERATORS ({len(header.operators)} total):")
    for name, op in header.operators.items():
        print(f"  {name}:")
        print(f"    Op Type: {op.op_type}")
        print(f"    Data Tensors: {len(op.data)}")
        for i, tensor in enumerate(op.data):
            print(f"      Tensor {i}:")
            print(f"        Offset: {tensor.offset}")
            print(f"        Size: {tensor.size}")
            print(f"        Shape: {list(tensor.shape)}")
            print(f"        Data Type: {tensor.data_type}")

    # Print op metadata
    print(f"\nOP METADATA ({len(header.op_metadata)} total):")
    for op_type, metadata in header.op_metadata.items():
        print(f"  {op_type}:")
        print(f"    Max NPU Buffer Size: {metadata.max_npu_buffer_size}")
        print(f"    First Node: {metadata.first}")
        print(f"    Last Node: {metadata.last}")

    # Print layers
    print(f"\nLAYERS ({len(header.layers)} total):")
    for i, layer in enumerate(header.layers):
        print(f"  Layer {i}:")
        print(f"    Offset: {layer.offset}")
        print(f"    Size: {layer.size}")
        print(f"    Operators: {list(layer.operators)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-f",
        "--header_file_name",
        type=str,
        required=True,
        help="Path to the header file containing external data information.",
    )
    args = parser.parse_args()

    # Read header file
    with open(args.header_file_name, "rb") as f:
        header_bytes = f.read()

    header = external_data.Header()
    header.ParseFromString(header_bytes)
    print_header_content(header)
