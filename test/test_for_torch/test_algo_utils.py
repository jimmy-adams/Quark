#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import tempfile
import os

from quark.torch.quantization.config.config import SmoothQuantConfig

# Test case using pytest
def test_algo_config_base_load_from_file():
    # Create a temporary JSON file to simulate loading from file
    temp_file = tempfile.NamedTemporaryFile(delete=False, mode='w', suffix='.json')
    temp_file.write('{"scaling_layers":[{"prev_op": "self_attn_layer_norm"}], "model_decoder_layers": "model.decoder.layers"}')
    temp_file.close()

    try:
        config = SmoothQuantConfig()

        # Load configuration from the temporary file
        loaded_config = config.load_from_file(temp_file.name)

        # Assertions to verify correctness
        assert loaded_config.model_decoder_layers == "model.decoder.layers"
    finally:
        # Clean up the temporary file
        os.unlink(temp_file.name)
