import os
import struct
from urllib.parse import quote_plus

import numpy as np
import redis
from redis import Redis
from redis.commands.search.field import VectorField, TextField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

from knowledge.utils.bge_m3_embedding_util import get_beg_m3_embedding_model


class BgeM3RedisCache:
    def __init__(self, redis_url='redis://192.168.10.111:6379', index_name='qa_index'):
        redis_client = self.obtain_Redis_client()
        # 1. 初始化 BGE-M3 模型
        self.model = get_beg_m3_embedding_model()
        # BGE-M3 的稠密向量维度是 1024
        self.dim = 1024

        # 2. 连接 Redis
        # self.redis_client = redis.Redis.from_url(redis_url, decode_responses=False)
        self.redis_client = redis_client
        self.index_name = index_name
        self._create_index()

    def obtain_Redis_client(self) -> Redis:
        host = "192.168.10.111"
        port = 6379
        password = "myredis#xxm"  # 包含特殊字符 #
        # 2. 关键步骤：对密码进行 URL 编码
        # # 会被转换为 %23，防止 URL 解析错误
        safe_password = quote_plus(password)
        # 3. 构建 Redis URL
        # 格式: redis://[:密码]@主机:端口
        redis_url = f"redis://:{safe_password}@{host}:{port}"
        # 1. 手动创建 Redis 客户端
        redis_client = redis.from_url(redis_url, decode_responses=False)
        return redis_client

    def _create_index(self):
        """创建向量索引（如果不存在）"""
        try:
            self.redis_client.ft(self.index_name).info()
            print(f"索引 {self.index_name} 已存在。")
            self.redis_client.ft(self.index_name).dropindex()
            print(f"正在创建索引 {self.index_name}...")
            fields = [
                TextField("question"),
                TextField("answer"),
                VectorField("vector", "HNSW", {
                    "TYPE": "FLOAT32",
                    "DIM": self.dim,
                    "DISTANCE_METRIC": "COSINE"
                })
            ]
            definition = IndexDefinition(prefix=["qa:"], index_type=IndexType.HASH)
            self.redis_client.ft(self.index_name).create_index(fields, definition=definition)
        except:
            print(f"正在创建索引 {self.index_name}...")
            fields = [
                TextField("question"),
                TextField("answer"),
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
        # 强制转为 float32 并打包为小端序二进制
        return struct.pack(f'<{self.dim}f', *vec.astype(np.float32))

    def add_qa(self, question, answer):
        """存入问答对"""
        vector_bytes = self._text_to_vector_bytes(question)
        key = f"qa:{hash(question)}"
        self.redis_client.hset(key, mapping={
            "question": question,
            "answer": answer,
            "vector": vector_bytes
        })
        print(f"已存入: {question}")

    def search(self, query, top_k=3):
        """语义检索"""
        query_vec = self._text_to_vector_bytes(query)
        # 构建 KNN 查询语句
        base_query = f'*=>[KNN {top_k} @vector $query_vec AS score]'
        q = Query(base_query).return_fields("question", "answer", "score").sort_by("score").paging(0, top_k)
        q_params = {"query_vec": query_vec}

        results = self.redis_client.ft(self.index_name).search(q, q_params)

        print(f"\n--- 提问: {query} ---")
        for doc in results.docs:
            # Redis 返回的 score 是余弦距离，相似度 = 1 - score
            similarity = 1 - float(doc.score)
            print(f"匹配问题: {doc.question} | 相似度: {similarity:.4f} | 答案: {doc.answer}")


if __name__ == '__main__':
    cache = BgeM3RedisCache()

    # 存入一些测试数据（包含语义相似但说法不同的问题）
    # cache.add_qa("怎么办理退货？", "请在订单页面点击申请售后，选择退货退款。")
    # cache.add_qa("如何申请退款？", "请在订单页面点击申请售后，选择退货退款。")
    # cache.add_qa("快递多久能到？", "正常情况下，下单后3天左右送达。")

    # 测试语义检索
    # cache.search("我想把买的东西退了")
    # cache.search("物流太慢了，什么时候发货？")
    # cache.search("怎么办理退货？")
    # cache.search("快递多久能到？")
    cache.search("请问快递多长时间能到呢？")
    cache.search("我想要退货该怎么操作？")
