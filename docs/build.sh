#!/bin/bash
cp -f ../quark/torch/README.md ./source/md_sources/quark_torch_main.md
sed -i "s|../../docs/source/md_sources/install\.md|./install.html|g" ./source/md_sources/quark_torch_main.md
sed -i "s|../../docs/source/md_sources/quick_start\.md|./quick_start.html|g" ./source/md_sources/quark_torch_main.md
sed -i "s|../../docs/source/md_sources/example\.md|./example.html|g" ./source/md_sources/quark_torch_main.md
sed -i "s|../../examples/torch/language_modeling/README.md|https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/tree/main/examples/torch/language_modeling|g" ./source/md_sources/quark_torch_main.md

make clean
sphinx-build -M html ./source/ ../_docs_build/


