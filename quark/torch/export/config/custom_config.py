#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from quark.torch.export.config.config import ExporterConfig, JsonExporterConfig, OnnxExporterConfig

# Up_proj gate_proj merge config
MERGE_REALQ_CONFIG = JsonExporterConfig(weight_merge_groups=[["*up_proj", "*gate_proj"],
                                                             ["*q_proj", "*k_proj", "*v_proj"]],
                                        kv_cache_group=["*q_proj", "*k_proj", "*v_proj"],
                                        weight_format="real_quantized",
                                        pack_method="reorder")

NO_MERGE_REALQ_CONFIG = JsonExporterConfig(kv_cache_group=["*q_proj", "*k_proj", "*v_proj"],
                                           weight_format="real_quantized",
                                           pack_method="reorder")

# default exporter config
DEFAULT_EXPORTER_CONFIG = ExporterConfig(json_export_config=MERGE_REALQ_CONFIG, onnx_export_config=OnnxExporterConfig())

# empty exporter config
EMPTY_EXPORTER_CONFIG = ExporterConfig(json_export_config=NO_MERGE_REALQ_CONFIG,
                                       onnx_export_config=OnnxExporterConfig())
