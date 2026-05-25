"""
    minerU支持GPU加速
"""

import torch

print(f"是否支持GPU:{torch.cuda.is_available()}")
print(f"设备名:{torch.cuda.get_device_name()}")

# 1.默认找gpu加速
# 2.默认把用到和解析相关的模型都缓存到本地的c盘用户目录的.cache目录下
# 2.1 修改方式有两种： 1）自己从.cache目录中拷贝到指定的目录中 2） 执行这个命令之前，通过环境变量设置指定的模型下载目录 HF_HOME/MODELSCOPE_CACHE
# 2.2 下载模型的命令：mineru-models-download   注意：会自动生成mineru.json

# 2.3 魔塔社区下载地址: https://modelscope.cn/models/OpenDataLab/PDF-Extract-Kit-1.0/files
# 2.3.1 命令下载PDF处理完整模型: modelscope download --model OpenDataLab/PDF-Extract-Kit-1.0 --local_dir D:\ai_models\modelscope_cache\models\OpenDataLab\PDF-Extract-Kit-1___0
# 2.3.2 命令下载minerU完整模型: modelscope download --model OpenDataLab/MinerU2.5-Pro-2604-1.2B --local_dir D:\ai_models\modelscope_cache\models\OpenDataLab\MinerU2___5-Pro-2604-1___2B
# 3.默认使用解析后端是混合模式（hybrid:pineline+vlm）
# mineru -p <input_path> -o <output_path> --source local -b pipeline
# mineru -p "D:\ws\py_ws\20260316\project\01\shopkeeper_brain\knowledge\processor\import_process\import_temp_dir\万用表的使用.pdf" -o "D:\ws\py_ws\20260316\project\01\shopkeeper_brain\knowledge\processor\import_process\output_temp_dir" --source local -b pipeline


# 4. 下载bge-reranker-large
# modelscope download --model BAAI/bge-reranker-large --local_dir D:/ai_models/modelscope_cache/models/BAAI/bge-reranker-large
