#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from pathlib import Path
from typing import Optional, Union

from pydantic import BaseModel as PydanticBaseModel
from pydantic import Field


class EngineConfig(PydanticBaseModel):
    output_dir: Union[Path, str] | None = Field(None, description="Path where final output get saved.")
    log_severity_level: int = Field(
        1,
        description=(
            "Logging level. Default is 3. Available options: 0: DEBUG, 1: INFO, 2: WARNING, 3: ERROR, 4: CRITICAL"
        ),
    )
