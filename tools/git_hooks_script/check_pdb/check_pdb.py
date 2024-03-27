#!/usr/bin/env python3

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
