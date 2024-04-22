#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations
from typing import TypeVar, List, OrderedDict

K = TypeVar('K')
V = TypeVar('V')


class DefaultOrderedDict(OrderedDict[K, List[V]]):

    def __missing__(self, key: K) -> List[V]:
        value: List[V] = []
        self[key] = value
        return value
