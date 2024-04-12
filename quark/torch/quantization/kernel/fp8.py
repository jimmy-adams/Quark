#
# Copyright 2019 Xilinx Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import numpy as np


class OFP8:
    """https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1 """
    CONFIG = {
        "e5m2": {
            "e": 5,
            "m": 2,
            "bias": 2**(5 - 1) - 1,
            "emax": 2**5 - 1
        },  # fp8
        "e4m3": {
            "e": 4,
            "m": 3,
            "bias": 2**(4 - 1) - 1,
            "emax": 2**4 - 1,
            "maxval": 448,
        },  # fp8
        "e8m23": {
            "e": 8,
            "m": 23,
            "bias": 2**(8 - 1) - 1,
            "emax": 2**8 - 1,
            "eshift": 23,
            "mshift": 20,
            "sshift": 31,
            "emask": 0xFF
        },  # fp32
        "e8m7": {
            "e": 8,
            "m": 7,
            "bias": 2**(8 - 1) - 1,
            "emax": 2**8 - 1,
            "eshift": 23,
            "mshift": 20,
            "sshift": 31,
            "emask": 0xFF
        },  # bf16
        "e5m10": {
            "e": 5,
            "m": 10,
            "bias": 2**(5 - 1) - 1,
            "emax": 2**5 - 1,
            "eshift": 10,
            "mshift": 7,
            "sshift": 15,
            "emask": 0x1F
        },  # fp16
    }
    TORCH_MAP = {
        torch.bfloat16: {
            'config': "e8m7",
            'npbase': np.uint32
        },
        torch.float16: {
            'config': "e5m10",
            'npbase': np.uint16
        },
        torch.float: {
            'config': "e8m23",
            'npbase': np.uint32
        },
    }

    def __repr__(self):
        return "FP16/BF16/FP32 <-> OFP8 conversion"

    @classmethod
    @torch.no_grad()
    def quantize(cls, tensor: torch.Tensor, to_dtype="e4m3", debug=False) -> torch.Tensor:
        """ only supports e4m3 currently
            does not support e5m2 yet """
        tensor.requires_grad = False
        src_config = cls.CONFIG[cls.TORCH_MAP[tensor.dtype]['config']]
        dst_config = cls.CONFIG[to_dtype]

        scale = tensor.abs().max() / dst_config["maxval"]
        tensor = tensor / scale

        device = tensor.device
        e = ((tensor.view(torch.int16) >> src_config["eshift"]) & src_config["emask"]).to(torch.uint8)
        m = ((tensor.view(torch.int16) >> src_config["mshift"]) & 0x7).to(torch.uint8)
        s = ((tensor.view(torch.int16) >> src_config["sshift"]) & 0x1).to(torch.uint8)

        idx_subnormal = torch.where(e == 0)

        e = e - src_config["bias"] + dst_config["bias"]
        e = torch.clamp(e, min=0, max=dst_config["emax"])

        e[idx_subnormal] = 0
        m[idx_subnormal] = 0

        f8 = s << 7
        f8 = f8 + (e << 3)
        f8 = f8 + (m << 0)
        if debug:
            print(f"{e=}")
            print(f"{m=}")
            print(f"{s=}")
            print(f"{idx_subnormal=}")
            print(f"{f8=}")

        f8 = f8.to(device)
        return f8, scale

    @classmethod
    def dequantize(cls, tensor: torch.Tensor, scale=None, to_dtype=torch.float) -> torch.Tensor:
        """ fp8 -> fp32 r bf16 or fp16
         currently only support e4m3 as input """
        # print("dequantize ", "-"*20)

        device = tensor.device

        e = (tensor >> 3) & 0xF
        m = (tensor >> 0) & 0x7
        s = (tensor >> 7) & 0x1

        src_config = cls.CONFIG["e4m3"]
        fe = 2**(e - src_config["bias"])

        fm = (m & 0x1).to(torch.float) * 0.125
        fm = fm + ((m >> 1) & 0x1).to(torch.float) * 0.25
        fm = fm + ((m >> 2) & 0x1).to(torch.float) * 0.5
        fm = fm + 1.0
        fm = fm * fe.to(torch.float)
        fm = fm * (torch.ones(fm.shape).to(device) * (-1.0))**s
        fm = fm.to(device).to(to_dtype)
        if scale is not None:
            fm = fm * scale
        # print(f"{fm=}")
        # nfm = torch.isnan(fm)
        # print(f"{torch.where(nfm==True)}")
        # torch.nan_to_num(fm, nan=0.0)
        return fm
