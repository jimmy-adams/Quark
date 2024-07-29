#!/bin/bash
set -e

# Quark Overview
cp -f ../README.md ./source/md_sources/quark_main_gen.md
# install
cp -f ./source/md_sources/install.md ./source/md_sources/install_gen.md
# User guide 
cp -f ./source/md_sources/user_guide.md   ./source/md_sources/user_guide_gen.md
# User guide Pytorch
cp -f ./source/md_sources/pytorch/user_guide_config_description.md   ./source/md_sources/user_guide_config_description_pytorch_gen.md
cp -f ./source/md_sources/pytorch/user_guide_dataloader.md   ./source/md_sources/user_guide_dataloader_pytorch_gen.md
cp -f ./source/md_sources/pytorch/user_guide_exporting.md   ./source/md_sources/user_guide_exporting_pytorch_gen.md
cp -f ./source/md_sources/pytorch/user_guide_feature_description.md   ./source/md_sources/user_guide_feature_description_pytorch_gen.md
cp -f ./source/md_sources/pytorch/user_guide_quick_start.md   ./source/md_sources/user_guide_quick_start_pytorch_gen.md
# User guide ONNX
cp -f ./source/md_sources/onnx/user_guide_config_description.md   ./source/md_sources/user_guide_config_description_onnx_gen.md
cp -f ./source/md_sources/onnx/user_guide_dataloader.md   ./source/md_sources/user_guide_dataloader_onnx_gen.md
cp -f ./source/md_sources/onnx/user_guide_feature_description.md   ./source/md_sources/user_guide_feature_description_onnx_gen.md
cp -f ./source/md_sources/onnx/user_guide_quick_start.md   ./source/md_sources/user_guide_quick_start_onnx_gen.md
cp -f ./source/md_sources/onnx/user_guide_optional_utilities.md   ./source/md_sources/user_guide_optional_utilities_onnx_gen.md
cp -f ./source/md_sources/onnx/user_guide_supported_optype_datatype.md   ./source/md_sources/user_guide_supported_optype_datatype_onnx_gen.md
cp -f ./source/md_sources/onnx/user_guide_tools.md   ./source/md_sources/user_guide_tools_onnx_gen.md
cp -f ./source/md_sources/onnx/user_guide_accuracy_improvement.md   ./source/md_sources/user_guide_accuracy_improvement_onnx_gen.md
cp -f ./source/md_sources/onnx/appendix_full_quant_config_features.md ./source/md_sources/appendix_full_quant_config_features_onnx_gen.md
# Example
cp -f ./source/md_sources/example.md ./source/md_sources/example_gen.md
cp -f ../examples/torch/language_modeling/README.md ./source/md_sources/quark_torch_llm_example_gen.md
cp -f ../examples/onnx/image_classification/README.md ./source/md_sources/quark_onnx_image_classification_example_gen.md
# faq
cp -f ./source/md_sources/faq.md ./source/md_sources/faq_gen.md
# tutorial
cp  ./source/md_sources/tutorial.md   ./source/md_sources/tutorial_gen.md
cp  ./source/md_sources/pytorch/tutorial_gguf.md   ./source/md_sources/tutorial_gguf_pytorch_gen.md
cp  ./source/md_sources/pytorch/tutorial_mx.md   ./source/md_sources/tutorial_mx_pytorch_gen.md

# Quark Overview
sed -i "s|docs/source/md_sources/install.md|./install_gen.md|g" ./source/md_sources/quark_main_gen.md # install
sed -i "s|docs/source/md_sources/user_guide.md|./user_guide_gen.md|g" ./source/md_sources/quark_main_gen.md # user guide
sed -i "s|docs/source/md_sources/example.md|./example_gen.md|g" ./source/md_sources/quark_main_gen.md # examples
sed -i "s|examples/torch/language_modeling/README.md|./quark_torch_llm_example_gen.md|g" ./source/md_sources/quark_main_gen.md # example torch
sed -i "s|examples/onnx/image_classification/README.md|./quark_onnx_image_classification_example_gen.md|g" ./source/md_sources/quark_main_gen.md # example onnx
sed -i "s|docs/source/md_sources/faq.md|./faq_gen.md|g" ./source/md_sources/quark_main_gen.md # FAQ
sed -i "s|https://pages.gitenterprise.xilinx.com/AMDNeuralOpt/Quark/docs|../index.md|g" ./source/md_sources/quark_main_gen.md # index
# user guide torch
sed -i "s|./pytorch/user_guide_config_description.md|./user_guide_config_description_pytorch_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|./pytorch/user_guide_dataloader.md|./user_guide_dataloader_pytorch_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|./pytorch/user_guide_exporting.md|./user_guide_exporting_pytorch_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|./pytorch/user_guide_feature_description.md|./user_guide_feature_description_pytorch_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|./pytorch/user_guide_quick_start.md|./user_guide_quick_start_pytorch_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|../../../examples/torch/language_modeling/README.md|./quark_torch_llm_example_gen.md|g" ./source/md_sources/user_guide_dataloader_pytorch_gen.md
# user guide onnx
sed -i "s|./onnx/user_guide_config_description_onnx.md|./user_guide_config_description_onnx_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|./onnx/user_guide_dataloader_onnx.md|./user_guide_dataloader_onnx_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|./onnx/user_guide_feature_description_onnx.md|./user_guide_feature_description_onnx_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|./onnx/user_guide_quick_start_onnx.md|./user_guide_quick_start_onnx_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|./onnx/user_guide_optional_utilities_onnx.md|./user_guide_optional_utilities_onnx_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|./onnx/user_guide_tools_onnx.md|./user_guide_tools_onnx_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|./onnx/user_guide_supported_optype_datatype_onnx.md|./user_guide_supported_optype_datatype_onnx_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|./onnx/user_guide_accuracy_improvement_onnx.md|./user_guide_accuracy_improvement_onnx_gen.md|g" ./source/md_sources/user_guide_gen.md
sed -i "s|./source/md_sources/appendix_full_quant_config_features.md|./appendix_full_quant_config_features_onnx_gen.md|g" ./source/md_sources/user_guide_feature_description_onnx_gen.md
# example
sed -i "s|../../../examples/torch/language_modeling/README.md|./quark_torch_llm_example_gen.md|g" ./source/md_sources/example_gen.md
sed -i "s|../../../examples/onnx/image_classification/README.md|./quark_onnx_image_classification_example_gen.md|g" ./source/md_sources/example_gen.md
sed -i "s|./../../../docs/source/md_sources/user_guide.md|./user_guide_gen.md|g" ./source/md_sources/quark_torch_llm_example_gen.md
# tutorial
sed -i "s|./pytorch/tutorial_gguf.md|./tutorial_gguf_pytorch_gen.md|g" ./source/md_sources/tutorial_gen.md
sed -i "s|./pytorch/tutorial_mx.md|./tutorial_mx_pytorch_gen.md|g" ./source/md_sources/tutorial_gen.md
sed -i "s|./pytorch/user_guide_exporting.md|./user_guide_exporting_pytorch_gen.md|g" ./source/md_sources/tutorial_gguf_pytorch_gen.md
sed -i "s|../../../examples/torch/language_modeling/README.md|./quark_torch_llm_example_gen.md|g" ./source/md_sources/tutorial_gguf_pytorch_gen.md
sed -i "s|../install.md|../install_gen.md|g" ./source/md_sources/tutorial_mx_pytorch_gen.md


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
