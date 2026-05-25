from dotenv import load_dotenv
from transformers import AutoTokenizer
import os
import pandas as pd

load_dotenv(override=True)
# 1. 设置镜像源
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 2. 加载分词器
print("正在加载模型...")
# 1. 独立加载 BGE-M3 的分词器
# 这会从 Hugging Face 下载 vocab.json 和 tokenizer_config.json
# 如果本地有缓存，加载会非常快
model_name = os.getenv('BGE_M3_PATH', 'BAAI/bge-m3')
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 3. 获取词表
vocab = tokenizer.get_vocab() # 获取 {词: ID} 字典

# 4. 转换为 DataFrame 方便查看
# 我们把它反转成 ID -> 词 的格式
data = []
for token, token_id in vocab.items():
    data.append({'ID': token_id, 'Token': token})

df = pd.DataFrame(data)
# 按 ID 排序
df = df.sort_values('ID').reset_index(drop=True)

# 5. 导出到 Excel
file_name = "BGE-M3-词表.xlsx"
df.to_excel(file_name, index=False)
print(f"✅ 导出成功！请在当前文件夹查看：{file_name}")

# 顺便打印前 10 行看看
print(df.head(10))