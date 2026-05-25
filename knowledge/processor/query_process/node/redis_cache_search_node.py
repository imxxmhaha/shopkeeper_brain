"""Redis缓存查询节点

用于在LangGraph工作流中查询Redis向量缓存,如果命中则直接返回答案,否则继续后续流程。
"""
import logging
import asyncio
from typing import Dict, Any, Union, Optional

from knowledge.processor.query_process.state import QueryGraphState
from knowledge.processor.query_process.base import BaseNode
from knowledge.utils.redis_vector_cache_util import BgeM3RedisCache
from knowledge.utils.sse_util import push_sse_event, SSEEvent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RedisCacheSearchNode(BaseNode):
    """Redis缓存查询节点

    该节点用于查询Redis向量缓存:
    - 如果命中缓存,直接设置answer并跳过后续搜索流程
    - 如果未命中缓存,继续执行后续的检索流程
    """

    name = "redis_cache_search_node"

    def __init__(self, config=None):
        """初始化Redis缓存查询节点

        Args:
            config: 配置对象
        """
        super().__init__(config)
        self.redis_cache = None

    def _get_redis_cache(self) -> Optional[BgeM3RedisCache]:
        """获取Redis缓存实例(懒加载)

        Returns:
            Redis缓存实例,如果创建失败则返回None
        """
        if self.redis_cache is None:
            try:
                self.redis_cache = BgeM3RedisCache()
            except Exception as e:
                self.logger.error(f"Redis缓存实例创建失败: {e}")
                return None
        return self.redis_cache

    def process(self, state: QueryGraphState) -> Union[QueryGraphState, Dict[str, Any]]:
        """执行Redis缓存查询

        Args:
            state: 查询图状态

        Returns:
            更新后的状态,如果命中缓存则包含answer字段
        """
        # 1. 参数校验
        query = self._validate_and_get_query(state)
        if not query:
            self.logger.warning("查询文本为空,跳过Redis缓存查询")
            return state

        # 2. 获取item_names标签(从state或配置中获取)
        item_names = state.get(self.config.redis_default_tag or "item_names")

        # 3. 查询Redis缓存
        redis_cache = self._get_redis_cache()
        if redis_cache is None:
            self.logger.warning("Redis缓存不可用,跳过缓存查询")
            return state

        try:
            # 4. 执行带标签的缓存查询
            results = redis_cache.search_with_tags(
                query=query,
                top_k=1,
                filter_tags=item_names
            )

            # 5. 判断是否命中缓存
            if results and len(results) > 0:
                best_match = results[0]
                similarity = best_match.get("similarity", 0)

                # 6. 设置相似度阈值(可配置)
                min_similarity = float(self.config.redis_min_similarity) if hasattr(self.config, 'redis_min_similarity') else 0.85

                if similarity >= min_similarity:
                    answer = best_match.get("answer", "")
                    if answer:
                        self.logger.info(
                            f"Redis缓存命中 | 查询: {query[:50]}... | 相似度: {similarity:.4f} | 标签: {item_names}"
                        )

                        # 7. 流式模式:逐字推送缓存答案
                        task_id = state.get("task_id")
                        is_stream = state.get("is_stream", False)

                        if is_stream and task_id:
                            self._stream_cached_answer(answer, task_id)

                        # 8. 直接返回答案,跳过后续搜索流程
                        return {
                            "answer": answer,
                            "cache_hit": True,
                            "cache_similarity": similarity,
                            "cache_source": "redis"
                        }
                    else:
                        self.logger.warning("缓存命中但答案为空")
                else:
                    self.logger.info(
                        f"Redis缓存相似度不足 | 查询: {query[:50]}... | 相似度: {similarity:.4f} < 阈值: {min_similarity}"
                    )
            else:
                self.logger.info(f"Redis缓存未命中 | 查询: {query[:50]}...")

        except Exception as e:
            self.logger.error(f"Redis缓存查询异常: {e}", exc_info=True)
        finally:
            redis_cache.close()
        # 9. 未命中缓存,继续后续流程
        return {"cache_hit": False}

    def _stream_cached_answer(self, answer: str, task_id: str, chunk_size: int = 50):
        """分块推送缓存答案

        Args:
            answer: 完整答案
            task_id: 任务ID
            chunk_size: 每块字符数,默认50
        """
        try:
            import time
            # 按chunk_size分块
            for i in range(0, len(answer), chunk_size):
                chunk = answer[i:i + chunk_size]
                push_sse_event(task_id, SSEEvent.DELTA, {"delta": chunk})
                # 模拟流式输出的延迟，提升用户体验
                time.sleep(0.05)

            self.logger.info(f"Redis缓存答案分块推送完成 | task_id: {task_id}")
        except Exception as e:
            self.logger.error(f"分块推送缓存答案失败: {e}", exc_info=True)


    def _validate_and_get_query(self, state: QueryGraphState) -> Optional[str]:
        """验证并获取查询文本

        优先使用rewritten_query,其次使用original_query

        Args:
            state: 查询图状态

        Returns:
            查询文本,如果不存在则返回None
        """
        # 优先使用重写后的查询
        rewritten_query = state.get("rewritten_query", "")
        if rewritten_query and isinstance(rewritten_query, str):
            return rewritten_query.strip()

        # 其次使用原始查询
        original_query = state.get("original_query", "")
        if original_query and isinstance(original_query, str):
            return original_query.strip()

        return None


if __name__ == '__main__':
    """测试Redis缓存查询节点"""
    from knowledge.processor.query_process.config import get_config

    # 创建测试状态
    test_state = {
        "original_query": "RS-12 数字万用表如何测量直流电压?",
        "rewritten_query": "RS-12 数字万用表如何测量直流电压?",
        "item_names": ["RS PRO RS-12 数字万用表"],
        "session_id": "test_session",
        "task_id": "test_task_001",
        "is_stream": False,
    }

    # 创建节点实例
    config = get_config()
    node = RedisCacheSearchNode(config=config)

    # 执行测试
    print("=" * 60)
    print("测试Redis缓存查询节点")
    print("=" * 60)
    print(f"查询: {test_state['rewritten_query']}")
    print(f"标签: {test_state['item_names']}")
    print("-" * 60)

    result = node.process(test_state)

    print("\n【结果】:")
    print(f"缓存命中: {result.get('cache_hit', False)}")
    if result.get('cache_hit'):
        print(f"答案: {result.get('answer', '')}")
        print(f"相似度: {result.get('cache_similarity', 0):.4f}")
        print(f"来源: {result.get('cache_source', '')}")
    else:
        print("未命中缓存,将继续后续搜索流程")

    print("\n" + "=" * 60)

