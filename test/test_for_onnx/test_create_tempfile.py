#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import os
from pathlib import Path
import unittest
from quark.onnx.quant_utils import create_tmp_dir, TMP_DIR
from quark.shares.utils.log import ScreenLogger

logger = ScreenLogger(__name__)
logger.info(f"The default TMP_DIR is: {TMP_DIR}")

class TestCreateTmpDir(unittest.TestCase):

    def test_created_under_cur_dir(self, path: str = 'unittest.TestCreateTmpDir.'):
        TMP_DIR = '.'
        logger.info(f"the specified path is {os.getcwd()}/{TMP_DIR}")
        with create_tmp_dir(prefix=path) as tmp_dir:
            abs_path = os.path.join(os.getcwd(), tmp_dir)
            self.assertTrue(os.path.exists(abs_path), f"tmp_dir {abs_path} is NOT created properly.")

    def test_created_under_assigned_dir(self, path: str = 'unittest.TestCreateTmpDir.'):
        parent_path = str(Path(os.getcwd()).parent)
        TMP_DIR = parent_path
        logger.info(f"the specified path is {os.getcwd()}/{TMP_DIR}")
        with create_tmp_dir(prefix=path) as tmp_dir:
            self.assertTrue(os.path.exists(tmp_dir), f"tmp_dir {tmp_dir} is NOT created properly.")

if __name__ == '__main__':
    unittest.main()
