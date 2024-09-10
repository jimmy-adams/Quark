#!/bin/bash
set -e

echo "[QUARK-INFO] Delete cache files..."

if [ -e "./_docs" ]; then
  rm -rf ./_docs
fi

cp -r ./source _docs
# Delete unused files
rm -f ./_docs/readme_for_zip.md

if [ -e "../_docs_build" ]; then
  rm -rf ../_docs_build
fi

echo "[QUARK-INFO] Copy files..."
# Quark Overview
cp -f ../README.rst ./_docs/quark_overview.rst
# Example
cp -f ../examples/torch/language_modeling/README.rst ./_docs/quark_example_torch_llm_gen.rst
cp -f ../examples/torch/diffusers/README.rst ./_docs/quark_example_torch_diffusers_gen.rst
cp -f ../examples/torch/vision/README.rst ./_docs/quark_example_torch_vision_gen.rst
cp -f ../examples/torch/extensions/pytorch_light/README.rst ./_docs/quark_example_torch_pytorch_light_gen.rst
cp -f ../examples/torch/extensions/brevitas/README.rst ./_docs/quark_example_torch_brevitas_gen.rst
cp -f ../examples/onnx/image_classification/README.rst ./_docs/quark_example_onnx_image_classification_gen.rst
cp -f ../examples/onnx/accuracy_improvement/adaround/README.rst ./_docs/quark_examples_onnx_adaround_gen.rst
cp -f ../examples/onnx/accuracy_improvement/adaquant/README.rst ./_docs/quark_example_onnx_adaquant_gen.rst
cp -f ../examples/onnx/accuracy_improvement/cle/README.rst ./_docs/quark_example_onnx_cle_gen.rst
cp -f ../examples/onnx/accuracy_improvement/BFP/README.rst ./_docs/quark_example_onnx_BFP_gen.rst
cp -f ../examples/onnx/accuracy_improvement/mixed_precision/README.rst ./_docs/quark_onnx_example_mixed_precision_gen.rst
cp -f ../examples/onnx/accuracy_improvement/gptq/README.rst ./_docs/quark_example_onnx_gptq_gen.rst
cp -f ../quark/version.txt ./_docs/version.txt

echo "[QUARK-INFO] Relocate links..."
# Quark Overview
sed -i "s|https://pages.gitenterprise.xilinx.com/AMDNeuralOpt/Quark/docs|./index.rst|g" ./_docs/quark_overview.rst
sed -i "s|./docs/source/install|./install|g" ./_docs/quark_overview.rst
sed -i "s|./docs/source/example|./example|g" ./_docs/quark_overview.rst
sed -i "s|./docs/source/faq|./faq|g" ./_docs/quark_overview.rst
# Example
sed -i "s|../../examples/torch/language_modeling/README|./quark_example_torch_llm_gen|g" ./_docs/example.rst
sed -i "s|../../examples/torch/diffusers/README|./quark_example_torch_diffusers_gen|g" ./_docs/example.rst
sed -i "s|../../examples/torch/vision/README|./quark_example_torch_vision_gen|g" ./_docs/example.rst
sed -i "s|../../examples/torch/extensions/pytorch_light/README|./quark_example_torch_pytorch_light_gen|g" ./_docs/example.rst
sed -i "s|../../examples/torch/extensions/brevitas/README|./quark_example_torch_brevitas_gen|g" ./_docs/example.rst
sed -i "s|../../examples/onnx/image_classification/README|./quark_example_onnx_image_classification_gen|g" ./_docs/example.rst
sed -i "s|../../examples/onnx/accuracy_improvement/adaround/README|./quark_examples_onnx_adaround_gen|g" ./_docs/example.rst
sed -i "s|../../examples/onnx/accuracy_improvement/adaquant/README|./quark_example_onnx_adaquant_gen|g" ./_docs/example.rst
sed -i "s|../../examples/onnx/accuracy_improvement/BFP/README|./quark_example_onnx_BFP_gen|g" ./_docs/example.rst
sed -i "s|../../examples/onnx/accuracy_improvement/cle/README|./quark_example_onnx_cle_gen|g" ./_docs/example.rst
sed -i "s|../../examples/onnx/accuracy_improvement/mixed_precision/README|./quark_onnx_example_mixed_precision_gen|g" ./_docs/example.rst
sed -i "s|../../examples/onnx/accuracy_improvement/gptq/README|./quark_example_onnx_gptq_gen|g" ./_docs/example.rst

find ./_docs -type f -name "*.rst" | while IFS= read -r mdfile; do
  sed -i 's|\.rst>`__|\.html>`__|g' $mdfile
  sed -i 's|\.rst#\(.*\)>`__|\.html#\1>`__|g' $mdfile

done

echo "[QUARK-INFO] Build documents..."
sphinx-build -M html ./_docs/ ../_docs_build/

echo "[QUARK-INFO] Move config.py..."
rm -f ./_docs/conf.py
mv ./_docs/conf_for_github.py ./_docs/conf.py
