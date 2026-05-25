import os, logging
from typing import Optional, List

from transformers import AutoTokenizer

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
from dotenv import load_dotenv
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

load_dotenv()

bge_m3_ef: Optional[BGEM3EmbeddingFunction] = None


def get_beg_m3_embedding_model():
    global bge_m3_ef

    # 1.判断
    if bge_m3_ef is not None:
        return bge_m3_ef

    # 2. 获取嵌入模型参数
    model_name = os.getenv('BGE_M3_PATH', 'BAAI/bge-m3')
    device = os.getenv('BGE_DEVICE', 'cpu')
    use_fp16_str = os.getenv('BGE_FP16', 'False')
    use_fp16 = use_fp16_str.lower() in ('true', '1', 'yes')
    try:
        # 3. 定义嵌入模型对象 # 默认维度1024
        bge_m3_ef = BGEM3EmbeddingFunction(
            model_name=model_name,
            device=device,
            use_fp16=use_fp16
        )
    except Exception as e:
        return None

    # 4. 返回
    return bge_m3_ef


def generate_hybrid_embeddings(embedding_model: BGEM3EmbeddingFunction, embedding_documents: List[str]):
    """
    为文本生成向量嵌入
    :param embedding_model: 嵌入模型(这里使用BGEM3)
    :param embedding_documents: 要生成嵌入的文本列表
    :return: 包含dense和sparse向量的字典
    """
    try:
        # 1. 生成嵌入
        embedding_result = embedding_model.encode_documents(embedding_documents)

        processed_sparse_result = []
        # 2. 遍历每一个文档
        for index in range(len(embedding_documents)):
            # 2.1 解构csr矩阵&获取稀疏向量
            csr_array = embedding_result['sparse']
            # a) 行索引
            ind_ptr = csr_array.indptr

            # b) 获取行索引的起始值
            start_ind_ptr = ind_ptr[index]
            end_ind_ptr = ind_ptr[index + 1]

            # c) 获取token_id
            token_id = csr_array.indices[start_ind_ptr:end_ind_ptr].tolist()

            # d) 获取权重
            weight = csr_array.data[start_ind_ptr:end_ind_ptr].tolist()

            # 2.2 获取稀疏向量
            sparse_vector = dict(zip(token_id, weight))

            processed_sparse_result.append(sparse_vector)

        # 3. 返回
        return {
            "dense": [den.tolist() for den in embedding_result["dense"]],
            "sparse": processed_sparse_result
        }
    except Exception as e:
        return None


# if __name__ == '__main__':
#     model = get_beg_m3_embedding_model()
#
#     dict = generate_hybrid_embeddings(model, embedding_documents=["我是中国人", "我喜欢自由"])
#
#     print(dict)

if __name__ == '__main__':
    # 1. 获取嵌入模型
    embedding_model = get_beg_m3_embedding_model()
    list = ["我喜欢自由", "我是中国人"]
    # 2. 嵌入item_name
    embedding_result = embedding_model.encode_documents(list)

    # 3. 获取稠密和稀疏向量
    for index in range(len(list)):
        dense = embedding_result['dense'][index].tolist()
        start_index = embedding_result['sparse'].indptr[index]
        end_index = embedding_result['sparse'].indptr[index + 1]
        weights = embedding_result['sparse'].data[start_index:end_index].tolist()
        tokenIds = embedding_result['sparse'].indices[start_index:end_index].tolist()
        sparse = dict(zip(tokenIds, weights))
        print("\n" * 2)
        print(f"{'ID':<10} | {'Weight':<10} |")
        print("-" * 50)
        for tid, weight in zip(tokenIds, weights):
            print(f"{tid:<10} | {weight:<10} |")

        # 1. 独立加载 BGE-M3 的分词器
        # 这会从 Hugging Face 下载 vocab.json 和 tokenizer_config.json
        # 如果本地有缓存，加载会非常快
        model_name = os.getenv('BGE_M3_PATH', 'BAAI/bge-m3')
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        # 2. 获取嵌入结果 (你之前的代码)
        # embedding_result = embedding_model.encode_documents(["我喜欢自由"])
        # ... 获取 tokenIds 和 weights 的代码 ...
        # 假设 tokenIds 和 weights 已经获取到了
        # tokenIds = [...]
        # weights = [...]

        # 3. 使用独立加载的 tokenizer 进行反查
        # convert_ids_to_tokens 是 transformers 库的标准方法
        tokens = tokenizer.convert_ids_to_tokens(tokenIds)
        print("-" * 50)
        # 4. 打印结果
        print(f"{'ID':<10} | {'Weight':<10} | {'Token'}")
        print("-" * 40)
        for tid, weight, token in zip(tokenIds, weights, tokens):
            print(f"{tid:<10} | {weight:<10} | {token}")


        # 将 ID 列表还原为文本（自动处理特殊符号）
        text = tokenizer.decode(tokenIds)
        print(f"还原后的文本: {text}")
        # 输出示例: " 我 喜欢 自由" (注意前面可能有个空格)


# if __name__ == '__main__':
#     model_name = os.getenv('BGE_M3_PATH', 'BAAI/bge-m3')
#     tokenizer = AutoTokenizer.from_pretrained(model_name)
#     # 接下来就可以正常使用了
#     tokens = tokenizer.convert_ids_to_tokens([150737, 4183, 13983, 50809])
#     print(tokens)
