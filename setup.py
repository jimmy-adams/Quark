#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import os
import shutil
import subprocess
import sys
from datetime import datetime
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
package_name = "quark"
version = open("quark/version.txt", "r").read().strip()
is_nightly = os.getenv('NIGHTLY', 'false').lower() == 'true'

build_update_message = """
  To install:
    $ python setup.py install
  To develop locally:
    $ python setup.py develop
  To make a wheel package:
    $ python setup.py sdist bdist_wheel -d $YOUR_TARGET
  To make a wheel package with specific python version and specific platform:
    $ python setup.py sdist bdist_wheel -d $YOUR_TARGET --python-tag py39 --plat-name=linux_x86_64
"""


def os_path_join(*args, **kwargs):
    p = os.path.join(*args, **kwargs)
    p = os.path.normpath(p)
    return p


def os_path_exists(path):
    path = os.path.normpath(path)
    return os.path.exists(path)


def os_path_dirname(path):
    path = os.path.normpath(path)
    res_path = os.path.dirname(path)
    return os.path.normpath(res_path)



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
    global INSTALL, DEVELOP, BDIST, EMIT_WARNING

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
        print("[QUARK-SETUP-INFO] Failed to complete the cleaning of install information; please clean up manually.")


def build_config_setup():
    global INSTALL, DEVELOP, BDIST

    install_requires = []
    if not DEVELOP:
        install_requires += [
            "transformers==4.37.2", "accelerate", "sentencepiece", "protobuf", "datasets", "evaluate>=0.4.0", "ninja", "zstandard"
        ]
    if not BDIST:
        cmdclass = {"install": install, "develop": develop}
    else:
        cmdclass = {}
    return cmdclass, install_requires


def get_git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode("ascii").strip()
    except subprocess.CalledProcessError:
        return "unknown"


def get_version(is_nightly=False):
    global version
    git_hash = get_git_hash()
    if is_nightly:
        dev_suffix = f".dev{datetime.now().strftime('%Y%m%d')}"
        return f"{version}{dev_suffix}+{git_hash}"
    return f"{version}+{git_hash}"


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
    cmdclass, install_requires = build_config_setup()
    cwd = os_path_dirname(os_path_abspath(__file__))
    sha = get_git_hash()
    version_path = os_path_join(cwd, "quark", "version.py")
    with open(version_path, "w") as f:
        f.write(f"__version__ = '{version}'\n")
        f.write(f"git_version = '{sha}'\n")

    setup(name=package_name,
          version=get_version(is_nightly),
          description="The deep learning model compression toolkit.",
          url="https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark",
          author="AMD Compression Team",
          author_email="wei.luo@amd.com, xinjun.niu@amd.com, k.wang@amd.com, zhaofeng.zhang@amd.com, hongwei.meng@amd.com, zhao.lin@amd.com",
          license="MIT",
          packages=find_packages(include=['quark', 'quark.*']), # Only include folder 'quark'
          include_package_data=True,
          cmdclass=cmdclass,
          install_requires=install_requires,
          python_requires='>=3.9.0',
          )

    if BDIST:
        print(f"[QUARK-SETUP-INFO] Building wheel {package_name}--{version}")
    clean_install_info()
    if EMIT_WARNING:
        print(80 * "#")
        print(build_update_message)
