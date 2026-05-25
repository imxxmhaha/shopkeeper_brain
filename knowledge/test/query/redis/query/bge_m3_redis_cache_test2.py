import struct
import hashlib
from urllib.parse import quote_plus
import numpy as np
import redis
from redis import Redis
from redis.commands.search.field import VectorField, TextField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from knowledge.utils.bge_m3_embedding_util import get_beg_m3_embedding_model


class BgeM3RedisCache:
    def __init__(self, redis_url='redis://192.168.10.111:6379', index_name='qa_index', default_tag="default"):
        self.model = get_beg_m3_embedding_model()
        self.dim = 1024
        self.redis_client = self.obtain_Redis_client()
        self.index_name = index_name
        self.default_tag = default_tag
        self._create_index()

    def obtain_Redis_client(self) -> Redis:
        host = "192.168.10.111"
        port = 6379
        password = "myredis#xxm"
        safe_password = quote_plus(password)
        redis_url = f"redis://:{safe_password}@{host}:{port}"
        return redis.from_url(redis_url, decode_responses=False)

    def _create_index(self):
        """创建向量索引（如果不存在则重建）"""
        try:
            self.redis_client.ft(self.index_name).info()
            self.redis_client.ft(self.index_name).dropindex()
        except Exception:
            pass

        fields = [
            TextField("question"),
            TextField("answer"),
            TextField("tag"),
            VectorField("vector", "HNSW", {
                "TYPE": "FLOAT32",
                "DIM": self.dim,
                "DISTANCE_METRIC": "COSINE"
            })
        ]
        definition = IndexDefinition(prefix=["qa:"], index_type=IndexType.HASH)
        self.redis_client.ft(self.index_name).create_index(fields, definition=definition)

    def _text_to_vector_bytes(self, text):
        """将文本转为 BGE-M3 向量并打包成二进制"""
        vec = self.model.encode_documents([text])["dense"][0]
        return struct.pack(f'<{self.dim}f', *vec.astype(np.float32))

    def add_qa(self, question, answer, tag=None):
        """存入问答对"""
        final_tag = tag or self.default_tag
        query_and_tag = f"{final_tag}:{question}"
        question_md5 = hashlib.md5(query_and_tag.encode('utf-8')).hexdigest()
        key = f"qa:{question_md5}"

        vector_bytes = self._text_to_vector_bytes(question)

        self.redis_client.hset(key, mapping={
            "question": question,
            "answer": answer,
            "vector": vector_bytes,
            "tag": final_tag
        })

    def search_with_tag(self, query, top_k=3, filter_tag=None):
        """语义检索 + 标签过滤"""
        query_vec = self._text_to_vector_bytes(query)
        target_tag = filter_tag or self.default_tag

        # 使用 TextField 的精确匹配语法 @tag:(value)
        base_query_str = f'(@tag:({target_tag}))=>[KNN {top_k} @vector $query_vec AS vector_score]'
        q = Query(base_query_str) \
            .return_fields("question", "answer", "tag", "vector_score") \
            .sort_by("vector_score") \
            .paging(0, top_k)

        q_params = {"query_vec": query_vec}
        results = self.redis_client.ft(self.index_name).search(q, q_params)

        result_list = []
        for doc in results.docs:
            similarity = 1 - float(doc.vector_score)
            result_list.append({
                "question": doc.question,
                "answer": doc.answer,
                "tag": doc.tag,
                "similarity": similarity
            })

        return result_list

    def search(self, query, top_k=3):
        """语义检索（不带标签过滤）"""
        query_vec = self._text_to_vector_bytes(query)
        base_query = f'*=>[KNN {top_k} @vector $query_vec AS score]'
        q = Query(base_query) \
            .return_fields("question", "answer", "score") \
            .sort_by("score") \
            .paging(0, top_k)

        q_params = {"query_vec": query_vec}
        results = self.redis_client.ft(self.index_name).search(q, q_params)

        result_list = []
        for doc in results.docs:
            similarity = 1 - float(doc.score)
            result_list.append({
                "question": doc.question,
                "answer": doc.answer,
                "similarity": similarity
            })

        return result_list


if __name__ == '__main__':
    # 先清空旧数据
    host = "192.168.10.111"
    port = 6379
    password = "myredis#xxm"
    safe_password = quote_plus(password)
    redis_url = f"redis://:{safe_password}@{host}:{port}"
    temp_client = redis.from_url(redis_url, decode_responses=False)

    keys = temp_client.keys("qa:*")
    if keys:
        temp_client.delete(*keys)
        print(f"已清空 {len(keys)} 条旧数据")
    temp_client.close()

    # 创建缓存实例
    cache = BgeM3RedisCache(default_tag="tenant_default")

    # 添加测试数据
    cache.add_qa("怎么办理退货？", "请在订单页面点击申请售后。", tag="tenant_A")
    cache.add_qa("怎么办理退货？", "请联系VIP客服处理。", tag="tenant_VIP")

    # 测试带标签的查询
    print("\n=== 测试 tenant_A 标签 ===")
    origin_query = "如何退货"
    results_a = cache.search_with_tag(origin_query, filter_tag="tenant_A")
    for r in results_a:
        print(f"原始问题: {origin_query}")
        print(f"问题: {r['question']}")
        print(f"答案: {r['answer']}")
        print(f"标签: {r['tag']}")
        print(f"相似度: {r['similarity']:.4f}\n")

    print("=== 测试 tenant_VIP 标签 ===")
    origin_query = "如何退货"
    results_vip = cache.search_with_tag(origin_query, filter_tag="tenant_VIP")
    for r in results_vip:
        print(f"原始问题: {origin_query}")
        print(f"问题: {r['question']}")
        print(f"答案: {r['answer']}")
        print(f"标签: {r['tag']}")
        print(f"相似度: {r['similarity']:.4f}\n")

    # 测试不带标签的查询
    # print("=== 测试不带标签过滤 ===")
    # results_all = cache.search("我想退货")
    # for r in results_all:
    #     print(f"问题: {r['question']}")
    #     print(f"答案: {r['answer']}")
    #     print(f"相似度: {r['similarity']:.4f}\n")
