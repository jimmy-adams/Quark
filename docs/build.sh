#!/bin/bash
set -e

cp -f ../README.md ./source/md_sources/quark_torch_main_gen.md
cp -f ../examples/torch/language_modeling/README.md ./source/md_sources/quark_torch_llm_example_gen.md
cp  ./source/md_sources/example.md   ./source/md_sources/example_gen.md
cp  ./source/md_sources/user_guide.md   ./source/md_sources/user_guide_gen.md
cp  ./source/md_sources/user_guide_config_description.md   ./source/md_sources/user_guide_config_description_gen.md
cp  ./source/md_sources/user_guide_dataloader.md   ./source/md_sources/user_guide_dataloader_gen.md
cp  ./source/md_sources/user_guide_exporting.md   ./source/md_sources/user_guide_exporting_gen.md
cp  ./source/md_sources/user_guide_feature_description.md   ./source/md_sources/user_guide_feature_description_gen.md
cp  ./source/md_sources/user_guide_quick_start.md   ./source/md_sources/user_guide_quick_start_gen.md
cp  ./source/md_sources/faq.md   ./source/md_sources/faq_gen.md

sed -i "s|docs/source/md_sources/install\.md|./install.html|g" ./source/md_sources/quark_torch_main_gen.md
# sed -i "s|../../docs/source/md_sources/example\.md|./example.html|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|examples/torch/language_modeling/README.md|./quark_torch_llm_example_gen.html|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|./../../../docs/source/md_sources/user_guide.md|./user_guide_gen.html|g" ./source/md_sources/quark_torch_llm_example_gen.md
sed -i "s|../../../examples/torch/language_modeling/README.md|./quark_torch_llm_example_gen.html|g" ./source/md_sources/example_gen.md
sed -i "s|../../../examples/torch/language_modeling/README.md|./quark_torch_llm_example_gen.html|g" ./source/md_sources/user_guide_dataloader_gen.md
sed -i "s|https://pages.gitenterprise.xilinx.com/AMDNeuralOpt/Quark/docs|../index.html|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|examples/torch/language_modeling/|./quark_torch_llm_example_gen.html|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|docs/source/md_sources/user_guide.md|./user_guide_gen.html|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|docs/source/md_sources/faq.md|./faq_gen.html|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/blob/main/examples/torch/language_modeling\b|./quark_torch_llm_example_gen.html|g" ./source/md_sources/user_guide_gen.md
sed -i "s|examples/torch/language_modeling/|./quark_torch_llm_example_gen.html|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|user_guide_config_description.md|./user_guide_config_description_gen.html|g" ./source/md_sources/user_guide_gen.md
sed -i "s|user_guide_dataloader.md|./user_guide_dataloader_gen.html|g" ./source/md_sources/user_guide_gen.md
sed -i "s|user_guide_exporting.md|./user_guide_exporting_gen.html|g" ./source/md_sources/user_guide_gen.md
sed -i "s|user_guide_feature_description.md|./user_guide_feature_description_gen.html|g" ./source/md_sources/user_guide_gen.md
sed -i "s|user_guide_quick_start.md|./user_guide_quick_start_gen.html|g" ./source/md_sources/user_guide_gen.md

make clean
sphinx-build -M html ./source/ ../_docs_build/

rm ./source/md_sources/*_gen.md
rm -rf ./source/autoapi
