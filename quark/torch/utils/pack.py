#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from typing import Union, Optional
import torch


# do nothing, but need transpose if awq
class PackMethod:

    def __init__(self, quant_algo: Optional[str], dtype: str) -> None:
        self.quant_algo = quant_algo
        self.dtype = dtype

    def pack(self, to_pack: torch.Tensor, reorder: bool) -> torch.Tensor:
        if self.quant_algo == "awq":
            to_pack = to_pack.t().contiguous()
        return to_pack

    def unpack(self, packed: torch.Tensor, reorder: bool) -> torch.Tensor:
        if self.quant_algo == "awq":
            packed = packed.t().contiguous()
        return packed


class Pack_4_bits(PackMethod):

    def __init__(self, quant_algo: Optional[str], dtype: str) -> None:
        super().__init__(quant_algo, dtype)

    def pack(self, to_pack: torch.Tensor, reorder: bool = True) -> torch.Tensor:
        if self.quant_algo == "awq":
            to_pack = to_pack.t().contiguous()

        if reorder:
            order_map = [0, 2, 4, 6, 1, 3, 5, 7]
        else:
            order_map = [0, 1, 2, 3, 4, 5, 6, 7]
        pack_num = 8
        if to_pack.ndim == 2:
            packed = torch.zeros(to_pack.shape[0],
                                 to_pack.shape[1] // pack_num,
                                 dtype=torch.int32,
                                 device=to_pack.device)
            new_c = to_pack.shape[1] // pack_num
            for c in range(new_c):
                for i in range(pack_num):
                    packed_col = to_pack[:, c * pack_num + order_map[
                        i]]  # when it is -3, high_position is 11111111,cause |= generate errors, so We can't use int4 directly
                    if self.dtype == "int4":
                        packed_col = packed_col & 0x0F  # int4, uint4 applicable
                    packed[:, c] |= packed_col << (i * 4)
        elif to_pack.ndim == 1:
            packed = torch.zeros(to_pack.shape[0] // pack_num, dtype=torch.int32, device=to_pack.device)
            new_c = to_pack.shape[0] // pack_num
            for c in range(new_c):
                for i in range(pack_num):
                    packed_col = to_pack[c * pack_num + order_map[
                        i]]  # when it is -3, high_position is 11111111,cause |= generate errors, so We can't use int4 directly
                    if self.dtype == "int4":
                        packed_col = packed_col & 0x0F  # int4, uint4 applicable
                    packed[c] |= packed_col << (i * 4)
        else:
            raise ValueError("Only support 1 and 2 dimensions tensor")
        return packed

    def restore_order(self, unpacked: torch.Tensor) -> torch.Tensor:
        order_tensor = torch.arange(
            unpacked.shape[-1],
            dtype=torch.int32,
            device=unpacked.device,
        )
        ORDER = [0, 4, 1, 5, 2, 6, 3, 7]
        order_tensor = order_tensor.view(-1, 8)
        order_tensor = order_tensor[:, ORDER].view(-1)
        unpacked = unpacked[:, order_tensor]
        return unpacked

    def unpack(self, to_unpack: torch.Tensor, reorder: bool = True) -> torch.Tensor:
        shifts = torch.arange(0, 32, 4, device=to_unpack.device)
        unpacked = torch.bitwise_right_shift(to_unpack[:, :, None], shifts[None, None, :]).to(torch.int8)
        unpacked = unpacked.view(unpacked.shape[0], -1)
        if reorder:
            unpacked = self.restore_order(unpacked)
        unpacked = torch.bitwise_and(unpacked, 15)
        # Using -3 as an example, we have to restore 00001101 to 11111101, so we can check the fourth digit of the unzipped number, and if the fourth digit == 1 it proves that the number is negative
        if self.dtype == "int4":
            mask = (unpacked & 0x08).bool()
            unpacked[mask] = unpacked[mask] | 0xF0
        if self.quant_algo == "awq":
            unpacked = unpacked.t().contiguous()
        return unpacked


class Pack_8_bits(PackMethod):

    def __init__(self, quant_algo: Optional[str], dtype: str) -> None:
        super().__init__(quant_algo, dtype)

    def pack(self, to_pack: torch.Tensor, reorder: bool) -> torch.Tensor:
        if self.quant_algo == "awq":
            to_pack = to_pack.t().contiguous()
        if self.dtype == "uint8":
            return to_pack.to(torch.uint8).contiguous()
        else:
            return to_pack.to(torch.int8).contiguous()

    def unpack(self, packed: torch.Tensor, reorder: bool) -> torch.Tensor:
        if self.quant_algo == "awq":
            packed = packed.t().contiguous()
        return packed


def create_pack_method(quant_algo: Optional[str], dtype: str) -> Union[PackMethod, Pack_8_bits, Pack_4_bits]:
    # awq need transpose
    if dtype == "int4" or dtype == "uint4":
        return Pack_4_bits(quant_algo, dtype)
    elif dtype == "int8" or dtype == "uint8":
        return Pack_8_bits(quant_algo, dtype)
    else:
        return PackMethod(quant_algo, dtype)
