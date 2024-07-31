#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import torch
from quark.torch.utils.pack import create_pack_method


def test_pack_unpack():
    # change num for test
    num = 512
    N = 8 * num

    quant_algo = "awq"
    dtype_list = ["int4", "uint4", "int8", "uint8", "other"]

    int32_int4_tensor1 = torch.randint(-8, 7, (N, N * 3))
    int32_int4_tensor2 = torch.randint(-8, 7, (N,))

    int32_uint4_tensor1 = torch.randint(0, 15, (N, N * 3))
    int32_uint4_tensor2 = torch.randint(0, 15, (N,))

    int32_int8_tensor1 = torch.randint(-2 ** 7, 2 ** 7 - 1, (N, N * 3))
    int32_int8_tensor2 = torch.randint(-2 ** 7, 2 ** 7 - 1, (N,))

    int32_uint8_tensor1 = torch.randint(0, 2 ** 8 - 1, (N, N * 3))
    int32_uint8_tensor2 = torch.randint(0, 2 ** 8 - 1, (N,))

    other_tensor1 = torch.randn(N, N * 3)
    other_tensor2 = torch.randn(N,)


    tensor_list = [int32_int4_tensor1, int32_int4_tensor2, int32_uint4_tensor1, int32_uint4_tensor2, int32_int8_tensor1, int32_int8_tensor2, int32_uint8_tensor1, int32_uint8_tensor2, other_tensor1, other_tensor2]

    for i in range(len(tensor_list)):
        pack_method = create_pack_method(quant_algo, dtype_list[i // 2])
        for reorder_or_not in [True, False]:
            packed_tensor = pack_method.pack(to_pack=tensor_list[i], reorder=reorder_or_not)
            unpacked_tensor = pack_method.unpack(packed_tensor, reorder=reorder_or_not)
            assert torch.equal(tensor_list[i], unpacked_tensor)

    bad_tensor = torch.randint(-8, 7, (128, 128 * 3, 128))
    pack_method = create_pack_method(quant_algo, "uint4")

    try:
        packed_tensor = pack_method.pack(to_pack=bad_tensor, reorder=True)
    except ValueError as e:
        assert str(e) == "Pack_4_bits: Only support 1 and 2 dimensions tensor"
    else:
        raise ValueError("ValueError of pack_4_bits is not raised")

    try:
        unpacked_tensor = pack_method.unpack(bad_tensor, reorder=False)
    except ValueError as e:
        assert str(e) == "Unpack_4_bits: Only support 1 and 2 dimensions tensor"
    else:
        raise ValueError("ValueError of Unpack_4_bits is not raised")

if __name__ == "__main__":
    test_pack_unpack()
