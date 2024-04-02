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


import os
import sys


def find_pdb_trace(start_dir):
    res = True
    for dirpath, dirnames, filenames in os.walk(start_dir):
        for filename in filenames:
            if filename.endswith('.py') and filename != os.path.basename(
                    __file__):
                file_path = os.path.join(dirpath, filename)
                with open(file_path, 'r') as file:
                    lines = file.readlines()
                    for i, line in enumerate(lines, start=1):
                        if 'pdb.set_trace()' in line and not line.lstrip(
                        ).startswith('#'):
                            print(
                                f"Found pdb.set_trace() in {file_path} at line {i}"
                            )
                            res = False
                        if 'breakpoint()' in line and not line.lstrip(
                        ).startswith('#'):
                            print(
                                f"Found breakpoint() in {file_path} at line {i}"
                            )
                            res = False
    return res


start_dir = sys.argv[1]
if find_pdb_trace(start_dir):
    exit(0)
exit(1)
