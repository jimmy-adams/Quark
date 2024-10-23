#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import torch
from quark.torch.utils.pack import create_pack_method
import pytest

@pytest.mark.parametrize("qscheme", [
    "per_group"
])
def test_pack_unpack(qscheme):
    # change num for test
    N = 6
    M = 128 * N

    dtype_list = ["int4", "uint4", "int8", "uint8", "other"]

    int32_int4_tensor1 = torch.randint(-8, 7, (M, N * 3))
    int32_int4_tensor2 = torch.randint(-8, 7, (M,))

    int32_uint4_tensor1 = torch.randint(0, 15, (M, N * 3))
    int32_uint4_tensor2 = torch.randint(0, 15, (M,))

    int32_int8_tensor1 = torch.randint(-2 ** 7, 2 ** 7 - 1, (M, N * 3))
    int32_int8_tensor2 = torch.randint(-2 ** 7, 2 ** 7 - 1, (M,))

    int32_uint8_tensor1 = torch.randint(0, 2 ** 8 - 1, (M, N * 3))
    int32_uint8_tensor2 = torch.randint(0, 2 ** 8 - 1, (M,))

    other_tensor1 = torch.randn(M, N * 3)
    other_tensor2 = torch.randn(M,)


    tensor_list = [int32_int4_tensor1, int32_int4_tensor2, int32_uint4_tensor1, int32_uint4_tensor2, int32_int8_tensor1, int32_int8_tensor2, int32_uint8_tensor1, int32_uint8_tensor2, other_tensor1, other_tensor2]

    for i in range(len(tensor_list)):
        pack_method = create_pack_method(qscheme, dtype_list[i // 2])
        for reorder_or_not in [True, False]:
            packed_tensor = pack_method.pack(to_pack=tensor_list[i], reorder=reorder_or_not)
            unpacked_tensor = pack_method.unpack(packed_tensor, reorder=reorder_or_not)
            assert torch.equal(tensor_list[i], unpacked_tensor)

    bad_tensor = torch.randint(-8, 7, (128, 128 * 3, 128))
    pack_method = create_pack_method(qscheme, "uint4")

    try:
        packed_tensor = pack_method.pack(to_pack=bad_tensor, reorder=True)
    except ValueError as e:
        assert str(e) == "Pack: Only supports tensors with dimensions not greater than 2."
    else:
        raise ValueError("ValueError of pack is not raised")

    try:
        unpacked_tensor = pack_method.unpack(bad_tensor, reorder=False)
    except ValueError as e:
        assert str(e) == "Unpack: Only supports tensors with dimensions not greater than 2."
    else:
        raise ValueError("ValueError of Unpack is not raised")

if __name__ == "__main__":
    test_pack_unpack("per_group")
