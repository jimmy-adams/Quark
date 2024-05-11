#!/bin/bash
set -e

cp -f ../quark/torch/README.md ./source/md_sources/quark_torch_main_gen.md
cp -f ../examples/torch/language_modeling/README.md ./source/md_sources/quark_torch_llm_example_gen.md
cp  ./source/md_sources/example.md   ./source/md_sources/example_gen.md
cp  ./source/md_sources/user_guide.md   ./source/md_sources/user_guide_gen.md

sed -i "s|../../docs/source/md_sources/install\.md|./install.html|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|../../docs/source/md_sources/quick_start\.md|./quick_start.html|g" ./source/md_sources/quark_torch_main_gen.md
# sed -i "s|../../docs/source/md_sources/example\.md|./example.html|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|../../examples/torch/language_modeling/README.md|./quark_torch_llm_example_gen.html|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|./../../../docs/source/md_sources/user_guide.md|./user_guide_gen.html|g" ./source/md_sources/quark_torch_llm_example_gen.md
sed -i "s|../../../examples/torch/language_modeling/README.md|./quark_torch_llm_example_gen.html|g" ./source/md_sources/example_gen.md
sed -i "s|https://pages.gitenterprise.xilinx.com/AMDNeuralOpt/Quark/|../index.html|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|./../../examples/torch/language_modeling/|./quark_torch_llm_example_gen.html|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|./../../docs/source/md_sources/user_guide.md|./user_guide_gen.html|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/blob/main/examples/torch/language_modeling\b|./quark_torch_llm_example_gen.html|g" ./source/md_sources/user_guide_gen.md
sed -i "s|../../examples/torch/language_modeling/|./quark_torch_llm_example_gen.html|g" ./source/md_sources/quark_torch_main_gen.md

make clean
sphinx-build -M html ./source/ ../_docs_build/

rm ./source/md_sources/*_gen.md
