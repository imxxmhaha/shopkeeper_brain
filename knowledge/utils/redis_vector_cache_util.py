import re
import struct
import hashlib
from urllib.parse import quote_plus
from typing import List, Dict, Optional
import numpy as np
import redis
from redis import Redis
from redis.commands.search.field import VectorField, TextField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

from knowledge.processor.query_process.config import get_config
from knowledge.utils.bge_m3_embedding_util import get_beg_m3_embedding_model
import logging

logger = logging.getLogger(__name__)
config = get_config()

# Redis Search 查询中需要转义的特殊字符（在 @tag:{...} 内部）
_TAG_SPECIAL_CHARS_RE = re.compile(r'([,.<>{}\[\]"\'`:;!@#$%^&*()\-\+=~|\\\/\s])')

class BgeM3RedisCache:
    """基于BGE-M3和Redis的向量缓存工具类"""

    def __init__(self):
        """
        初始化Redis向量缓存

        Args:
            host: Redis主机地址
            port: Redis端口
            password: Redis密码
            index_name: 索引名称
            default_tag: 默认标签
        """
        self.model = get_beg_m3_embedding_model()
        self.dim = 1024
        self.host = config.redis_host
        self.port = config.redis_port
        self.password = config.redis_password
        self.redis_client = self._obtain_redis_client()
        self.index_name = config.redis_index_name
        self.default_tag = config.redis_default_tag
        self._create_index()

    def _obtain_redis_client(self) -> Redis:
        """获取Redis客户端连接"""
        safe_password = quote_plus(self.password)
        redis_url = f"redis://:{safe_password}@{self.host}:{self.port}"
        return redis.from_url(redis_url, decode_responses=False)

    def _create_index(self):
        """创建向量索引（如果已存在则直接返回）"""
        try:
            self.redis_client.ft(self.index_name).info()
            # 索引已存在，删除后重建以确保TagField配置正确
            self.redis_client.ft(self.index_name).dropindex()
        except Exception:
            pass

        from redis.commands.search.field import TagField

        fields = [
            TextField("question"),
            TextField("answer"),
            # 关键：使用TagField而不是TextField，并指定逗号为分隔符
            # 注意：TagField 默认只使用指定的分隔符，空格不会被视为分隔符
            TagField("tag", separator=","),
            VectorField("vector", "HNSW", {
                "TYPE": "FLOAT32",
                "DIM": self.dim,
                "DISTANCE_METRIC": "COSINE"
            })
        ]
        definition = IndexDefinition(prefix=["qa:"], index_type=IndexType.HASH)
        self.redis_client.ft(self.index_name).create_index(fields, definition=definition)


    def _text_to_vector_bytes(self, text: str) -> bytes:
        """将文本转为BGE-M3向量并打包成二进制"""
        vec = self.model.encode_documents([text])["dense"][0]
        return struct.pack(f'<{self.dim}f', *vec.astype(np.float32))

    def add_qa(self, question: str, answer: str, tag: Optional[str] = None, ttl: Optional[int] = None) -> str:
        """
        存入问答对

        Args:
            question: 问题文本
            answer: 答案文本
            tag: 标签（可选，可以是字符串或列表）
            ttl: 过期时间（秒），如果为None则不设置过期时间

        Returns:
            存储的key
        """
        # 处理tag为列表的情况
        if isinstance(tag, list):
            final_tags = [t.strip() for t in tag if t and isinstance(t, str)]
            if not final_tags:
                final_tags = [self.default_tag]
        elif isinstance(tag, str) and tag.strip():
            final_tags = [tag.strip()]
        else:
            final_tags = [self.default_tag]

        # 直接使用原始标签，不进行任何转义
        # Redis Search v7.x 的 TagField 支持包含空格的标签

        # 使用第一个标签作为主要标签用于生成key
        primary_tag = final_tags[0]
        query_and_tag = f"{primary_tag}:{question}"
        question_md5 = hashlib.md5(query_and_tag.encode('utf-8')).hexdigest()
        key = f"qa:{question_md5}"

        vector_bytes = self._text_to_vector_bytes(question)

        # Redis Search Tag字段使用逗号作为默认分隔符
        # 存储格式: "tag1,tag2,tag3"
        tags_str = ",".join(final_tags)

        pipe = self.redis_client.pipeline()
        pipe.hset(key, mapping={
            "question": question,
            "answer": answer,
            "vector": vector_bytes,
            "tag": tags_str
        })
        if ttl is not None:
            pipe.expire(key, ttl)
        pipe.execute()
        logger.info(f"save answer to redis cache {question=} , {answer=} , {ttl=}")
        return key

    @staticmethod
    def _escape_tag_value(tag: str) -> str:
        """转义 tag 值中的特殊字符，使其在 Redis Search @tag:{...} 查询中作为整体匹配"""
        return _TAG_SPECIAL_CHARS_RE.sub(r'\\\1', tag)

    def search_with_tag(self, query: str, top_k: int = 3, filter_tag: Optional[str] = None) -> List[Dict]:
        """
        语义检索 + 标签过滤

        Args:
            query: 查询文本
            top_k: 返回结果数量
            filter_tag: 过滤标签（支持单个标签或多个标签用逗号分隔）
                       多个标签时，数据库的tag必须包含所有查询标签才会被匹配

        Returns:
            搜索结果列表
        """
        query_vec = self._text_to_vector_bytes(query)

        # 构建标签过滤条件
        if filter_tag:
            # 如果filter_tag是逗号分隔的多个标签，使用AND逻辑（必须全部包含）
            if ',' in filter_tag:
                tags = [t.strip() for t in filter_tag.split(',') if t.strip()]
                if tags:
                    tag_conditions = " ".join([f'@tag:{{{self._escape_tag_value(t)}}}' for t in tags])
                    base_query_str = f'({tag_conditions})=>[KNN {top_k} @vector $query_vec AS vector_score]'
                else:
                    target_tag = self._escape_tag_value(self.default_tag)
                    base_query_str = f'(@tag:{{{target_tag}}})=>[KNN {top_k} @vector $query_vec AS vector_score]'
            else:
                target_tag = self._escape_tag_value(filter_tag.strip())
                base_query_str = f'(@tag:{{{target_tag}}})=>[KNN {top_k} @vector $query_vec AS vector_score]'
        else:
            target_tag = self._escape_tag_value(self.default_tag)
            base_query_str = f'(@tag:{{{target_tag}}})=>[KNN {top_k} @vector $query_vec AS vector_score]'

        q = Query(base_query_str) \
            .return_fields("question", "answer", "tag", "vector_score") \
            .sort_by("vector_score") \
            .paging(0, top_k)

        q_params = {"query_vec": query_vec}
        results = self.redis_client.ft(self.index_name).search(q, q_params)

        result_list = []
        for doc in results.docs:
            similarity = 1 - float(doc.vector_score)
            # 将存储的tags字符串转换回列表
            tags_str = doc.tag if hasattr(doc, 'tag') else ""
            # 注意：从Redis读取的可能是bytes，需要先decode
            if isinstance(tags_str, bytes):
                tags_str = tags_str.decode('utf-8')
            tags_list = [t.strip() for t in tags_str.split(',') if t.strip()] if tags_str else []

            result_list.append({
                "question": doc.question,
                "answer": doc.answer,
                "tag": tags_list,  # 返回标签列表
                "similarity": similarity
            })

        return result_list

    def search_with_tags(self, query: str, top_k: int = 3, filter_tags: Optional[List[str]] = None) -> List[Dict]:
        """
        语义检索 + 多标签过滤（便捷方法）

        Args:
            query: 查询文本
            top_k: 返回结果数量
            filter_tags: 过滤标签列表

        Returns:
            搜索结果列表
        """
        if filter_tags:
            # 将标签列表转换为逗号分隔的字符串
            tags_str = ",".join(filter_tags)
            return self.search_with_tag(query, top_k, tags_str)
        else:
            return self.search_with_tag(query, top_k, None)

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        语义检索（不带标签过滤）

        Args:
            query: 查询文本
            top_k: 返回结果数量

        Returns:
            搜索结果列表
        """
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

    def clear_all_data(self) -> int:
        """
        清空所有QA数据

        Returns:
            删除的数据条数
        """
        keys = self.redis_client.keys("qa:*")
        if keys:
            count = len(keys)
            self.redis_client.delete(*keys)
            return count
        return 0

    def close(self):
        """关闭Redis连接"""
        if self.redis_client:
            self.redis_client.close()


def create_redis_cache(**kwargs) -> BgeM3RedisCache:
    """
    工厂函数：创建Redis向量缓存实例

    Args:
        **kwargs: 传递给BgeM3RedisCache的参数

    Returns:
        BgeM3RedisCache实例
    """
    return BgeM3RedisCache(**kwargs)

