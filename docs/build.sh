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
cp  ./source/md_sources/tutorial.md   ./source/md_sources/tutorial_gen.md
cp  ./source/md_sources/tutorial_gguf.md   ./source/md_sources/tutorial_gguf_gen.md
cp  ./source/md_sources/tutorial_mx.md   ./source/md_sources/tutorial_mx_gen.md
cp  ./source/md_sources/faq.md   ./source/md_sources/faq_gen.md

sed -i "s|docs/source/md_sources/install\.md|./install.md|g" ./source/md_sources/quark_torch_main_gen.md
# sed -i "s|../../docs/source/md_sources/example\.md|./example.md|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|examples/torch/language_modeling/README.md|./quark_torch_llm_example_gen.md|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|./../../../docs/source/md_sources/user_guide.md|./user_guide_gen.md|g" ./source/md_sources/quark_torch_llm_example_gen.md
sed -i "s|../../../examples/torch/language_modeling/README.md|./quark_torch_llm_example_gen.md|g" ./source/md_sources/example_gen.md
sed -i "s|../../../examples/torch/language_modeling/README.md|./quark_torch_llm_example_gen.md|g" ./source/md_sources/user_guide_dataloader_gen.md
sed -i "s|https://pages.gitenterprise.xilinx.com/AMDNeuralOpt/Quark/docs|../index.md|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|examples/torch/language_modeling/|./quark_torch_llm_example_gen.md|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|docs/source/md_sources/user_guide.md|./user_guide_gen.md|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|docs/source/md_sources/faq.md|./faq_gen.md|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|https://gitenterprise.xilinx.com/AMDNeuralOpt/Quark/blob/main/examples/torch/language_modeling\b|./quark_torch_llm_example_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|examples/torch/language_modeling/|./quark_torch_llm_example_gen.md|g" ./source/md_sources/quark_torch_main_gen.md
sed -i "s|user_guide_config_description.md|./user_guide_config_description_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|user_guide_dataloader.md|./user_guide_dataloader_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|user_guide_exporting.md|./user_guide_exporting_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|user_guide_feature_description.md|./user_guide_feature_description_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|user_guide_quick_start.md|./user_guide_quick_start_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|tutorial_mx.md|./tutorial_mx_gen.md|g" ./source/md_sources/tutorial_gen.md
sed -i "s|tutorial_gguf.md|./tutorial_gguf_gen.md|g" ./source/md_sources/tutorial_gen.md
sed -i "s|user_guide_exporting.md|./user_guide_exporting_gen.md|g" ./source/md_sources/tutorial_gguf_gen.md
sed -i "s|../../../examples/torch/language_modeling/README.md|./quark_torch_llm_example_gen.md|g" ./source/md_sources/tutorial_gguf_gen.md

if [ "$CONVERT_TO_RST" = "true" ]; then
  IMAGE_NAME="pandoc/core"
  if ! docker image inspect $IMAGE_NAME > /dev/null 2>&1; then
      echo "Docker image $IMAGE_NAME does not exist. Pulling..."
      docker pull pandoc/core
  else
      echo "Docker image $IMAGE_NAME exists."
  fi

  
  SOURCE_DIR="./source/md_sources"
  DEST_DIR="./source/rst_sources"
  rm -rf $DEST_DIR 
  mkdir -p $DEST_DIR
  
  echo "Start to convert ..."
  for mdfile in $SOURCE_DIR/*.md; do
      filename=$(basename -- "$mdfile")
      filename="${filename%.*}"
  
      docker run --rm -v "$(pwd):/data" -u $(id -u):$(id -g) pandoc/core "$mdfile" -o "$DEST_DIR/$filename.rst"
  done
  
  echo "Conversion completed."

else
  echo "Start to build documents..."
  make clean

  sphinx-build -M html ./source/ ../_docs_build/

  rm -rf ./source/autoapi
fi

rm ./source/md_sources/*_gen.md
