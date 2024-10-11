#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Part of this file is licensed under Apache 2.0.

import importlib
import importlib.metadata
from typing import Tuple

from quark.shares.utils.log import ScreenLogger

logger = ScreenLogger(__name__)


def _is_package_available(pkg_name: str) -> Tuple[bool, str]:  # pragma: no cover
    # This function is licensed under Apache 2.0, Copyright 2022 The HuggingFace Team. All rights reserved.

    # Check if the package spec exists and grab its version to avoid importing a local directory
    package_exists = importlib.util.find_spec(pkg_name) is not None
    package_version = "N/A"
    if package_exists:
        try:
            # Primary method to get the package version
            package_version = importlib.metadata.version(pkg_name)
        except importlib.metadata.PackageNotFoundError:
            # Fallback method: Only for "torch" and versions containing "dev"
            if pkg_name == "torch":
                try:
                    package = importlib.import_module(pkg_name)
                    temp_version = getattr(package, "__version__", "N/A")
                    # Check if the version contains "dev"
                    if "dev" in temp_version:
                        package_version = temp_version
                        package_exists = True
                    else:
                        package_exists = False
                except ImportError:
                    # If the package can't be imported, it's not available
                    package_exists = False
            else:
                # For packages other than "torch", don't attempt the fallback and set as not available
                package_exists = False
        logger.debug(f"Detected {pkg_name} version: {package_version}")

    return package_exists, package_version


_torch_available, _ = _is_package_available("torch")  # pragma: no cover


def is_torch_available() -> bool:  # pragma: no cover
    return _torch_available
