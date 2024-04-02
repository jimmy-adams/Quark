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
import shutil
import subprocess
import sys
import torch

import setuptools.command.develop
import setuptools.command.install
from setuptools import find_packages, setup
from distutils import core
from distutils.core import Distribution
from distutils.errors import DistutilsArgError

INSTALL = False
DEVELOP = False
BDIST = False
EMIT_WARNING = False
CUDA_AVAILABLE = False
HIP_AVAILABLE = False
#MACROS = []
package_name = "quark"
version = open("quark/version.txt", "r").read().strip()
brief_version = version
build_update_message = """
  To install:
    $ python setup.py install
  To develop locally:
    $ python setup.py develop
  To make a wheel package:
    $ python setup.py sdist bdist_wheel -d $YOUR_TARGET

"""


def os_path_join(*args, **kwargs):
    p = os.path.join(*args, **kwargs)
    p = os.path.normpath(p)
    return p


def os_mkdir(path):
    path = os.path.normpath(path)
    return os.mkdir(path)


def os_path_exists(path):
    path = os.path.normpath(path)
    return os.path.exists(path)


def os_unlink(path):
    path = os.path.normpath(path)
    return os.unlink(path)


def os_symlink(src, tag):
    src = os.path.normpath(src)
    tag = os.path.normpath(tag)
    return os.symlink(src, tag)


def os_path_dirname(path):
    path = os.path.normpath(path)
    res_path = os.path.dirname(path)
    return os.path.normpath(res_path)


def os_path_realpath(path):
    path = os.path.normpath(path)
    res_path = os.path.realpath(path)
    return os.path.normpath(res_path)


def os_listdir(path):
    path = os.path.normpath(path)
    return os.listdir(path)


def os_path_abspath(path):
    path = os.path.normpath(path)
    res_path = os.path.abspath(path)
    return os.path.normpath(res_path)


class install(setuptools.command.install.install):

    def run(self):
        setuptools.command.install.install.run(self)


class develop(setuptools.command.develop.develop):

    def run(self):
        setuptools.command.develop.develop.run(self)


def check_env_args():
    #global INSTALL, DEVELOP, BDIST, EMIT_WARNING, CUDA_AVAILABLE
    global INSTALL, DEVELOP, BDIST, EMIT_WARNING, CUDA_AVAILABLE, HIP_AVAILABLE
    #if torch.cuda.is_available() and "CUDA_HOME" in os.environ:
    if "CUDA_HOME" in os.environ:
        CUDA_AVAILABLE = True
        #MACROS += [("WITH_CUDA", None)]
    elif "ROCM_HOME" in os.environ:
        HIP_AVAILABLE = True
    else:
        CUDA_AVAILABLE = False
        # print("CUDA is not available, or CUDA_HOME not found in the environment "
        #       "so building without GPU support.")
        print(
            "CUDA and (HIP) is not available, or CUDA_HOME (ROCM_HOME) not found in the environment "
            "so building without GPU support."
            "This should be a path which contains include/cuda.h (include/hip/hip_runtime.h)"
        )
        '''
    print("CUDA_HOME not found in the environment so building "
          "without GPU support. To build with GPU support "
          "please define the CUDA_HOME environment variable. "
          "This should be a path which contains include/cuda.h")
    '''

    if "install" in sys.argv:
        INSTALL = True
    elif "develop" in sys.argv:
        DEVELOP = True
    elif "bdist_wheel" in sys.argv:
        BDIST = True
    else:
        args = []
        args.append(sys.argv[0])
        args += ["sdist", "bdist_wheel"]
        sys.argv = args
        BDIST = True
        EMIT_WARNING = True


def clean_install_info():
    try:
        for dir_name in [
                'build',
                'dist',
                "quark" + '.egg-info',
        ]:
            if os_path_exists(dir_name):
                shutil.rmtree(dir_name)
    except Exception:
        print("failed to do the cleaning, please clean up manully")


def build_config_setup():
    # global INSTALL, DEVELOP, BDIST, CUDA_AVAILABLE
    global INSTALL, DEVELOP, BDIST, CUDA_AVAILABLE, HIP_AVAILABLE

    install_requires = []
    if not DEVELOP:
        install_requires += [
            "transformers==4.37.2", "accelerate", "sentencepiece", "protobuf",
            "datasets", "evaluate>=0.4.0"
        ]
    extensions = []
    if not BDIST:
        cmdclass = {"install": install, "develop": develop}

    return extensions, cmdclass, install_requires


def get_version():
    global version
    sha = "unknown"
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                      cwd=cwd).decode("ascii").strip()
    except Exception:
        print('Failed to get git commit ID.')
    if sha != "unknown":
        version += "+" + sha[:7]
    else:
        version += "+" + "unknown"
    return sha


if __name__ == '__main__':
    dist = Distribution()
    dist.script_name = sys.argv[0]
    dist.script_args = sys.argv[1:]
    try:
        is_valid_args = dist.parse_command_line()
    except DistutilsArgError as msg:
        raise SystemExit(f"{core.gen_usage(dist.script_name)}\nerror:{msg}")

    if not is_valid_args:
        sys.exit()

    check_env_args()
    extensions, cmdclass, install_requires = build_config_setup()
    cwd = os_path_dirname(os_path_abspath(__file__))
    sha = get_version()
    version_path = os_path_join(cwd, "quark", "version.py")
    with open(version_path, "w") as f:
        f.write(f"__version__ = '{version}'\n")
        f.write(f"git_version = '{sha}'\n")

    setup(
        name=package_name,
        version=brief_version,
        description="A library Quark in pytorch",
        url="fill in later",
        author="AMD Compression Team",
        author_email=
        "wei.luo@amd.com, xinjun.niu@amd.com, k.wang@amd.com, zhaofeng.zhang@amd.com",
        license="AMD",
        packages=find_packages(),
        ext_modules=extensions,
        cmdclass=cmdclass,
        install_requires=install_requires,
        python_requires='>=3.6.8')

    if BDIST:
        print(f"Building wheel {package_name}--{version}")

    clean_install_info()
    if EMIT_WARNING:
        print(80 * "#")
        print(build_update_message)

    if INSTALL or DEVELOP:
        for file_name in ['pre-commit', 'pre-push']:
            source_file = os.path.abspath(
                os.path.join(cwd, "./tools/git_hooks_script/", file_name))
            target_file = os.path.abspath(
                os.path.join(cwd, "./.git/hooks", file_name))
            shutil.copy(source_file, target_file)
            if os.path.exists(target_file):
                print(f"git hook file {target_file} copy success")
            else:
                print("git hook copy fail")
