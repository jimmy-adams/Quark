import os
import re

current_directory = os.getcwd()
model_list = ["Facebook_Opt_125m", "Qwen_Qwen1.5-0.5B", "Meta_Llama_2_7b", "Meta_Llama_3_8B"]
data_res = dict()
test_title_list = []

for file_name in os.listdir(current_directory):
    if file_name.endswith('.log'):
        for model_name in model_list:
            if model_name not in data_res.keys():
                data_res[model_name] = {}
            if model_name in file_name:
                test_name = file_name.split(model_name + "_")[-1].split(".log")[0]
                if test_name not in test_title_list:
                    test_title_list.append(test_name)
                with open(file_name, 'r') as f:
                    content = f.read()
                    res = re.findall(r"Perplexity:(.*)\n", content)
                    if len(res) > 0:
                        print(model_name, test_name, res[0].strip())
                        data_res[model_name][test_name] = res[0].strip()
                    else:
                        data_res[model_name][test_name] = ""
test_title_list.sort()
test_title_list.reverse()
print(test_title_list)

# ori 14 configs
# format_title_list = ['Without_Quantization', 'W_UInt4_Per_Group_Asym', 'W_UInt4_A_Bfloat16_Per_Group_Asym', 'W_Int4_Per_Group_Sym', 'W_Int4_Per_Channel_Sym', 'W_Int8_A_Int8_Per_Tensor_Sym_Dynamic', 'W_Int8_A_Int8_Per_Tensor_Sym', 'W_FP8_A_FP8_O_FP8', 'W_FP8_A_FP8_KV_Cache_FP8', 'Only_W_FP8_A_FP8', 'Only_KV_Cache_FP8', 'W_UInt4_Per_Group_Asym_with_SmoothQuant', 'W_UInt4_Per_Group_Asym_with_GPTQ', 'W_UInt4_Per_Group_Asym_with_AWQ']
# now 11 configs
format_title_list = ['Without_Quantization', 'W_UInt4_A_Bfloat16_Per_Group_Asym', 'W_Int4_Per_Group_Sym', 'W_Int4_Per_Channel_Sym', 'W_Int8_A_Int8_Per_Tensor_Sym_Dynamic', 'W_Int8_A_Int8_Per_Tensor_Sym', 'W_FP8_A_FP8_O_FP8', 'W_FP8_A_FP8_KV_Cache_FP8', 'W_UInt4_Per_Group_Asym_with_SmoothQuant', 'W_UInt4_Per_Group_Asym_with_GPTQ', 'W_UInt4_Per_Group_Asym_with_AWQ']

print(len(format_title_list), len(test_title_list))
assert(len(format_title_list) == len(test_title_list))

res = "||" + "|".join(format_title_list) + "\n"

for k in range(len(format_title_list) + 1):
    res = res + "|---------"

res = res + "\n"

for model_name in model_list:
    res = res + model_name
    for key in format_title_list:
        res = res + "|" + data_res[model_name][key]
    res = res + "\n"
    print(res)

with open("result.md", "w") as f:
    f.write(res)
