"""
导入流程节点基类

定义统一的节点接口规范，提供通用功能
"""
from abc import ABC, abstractmethod
from typing import TypeVar, Optional

from knowledge.processor.query_process.config import QueryConfig, get_config
from knowledge.processor.query_process.exceptions import QueryProcessError
from knowledge.utils.logging_config import LoggerMixin
from knowledge.utils.sse_util import push_sse_event, SSEEvent
from knowledge.utils.task_util import add_running_task, add_done_task, get_done_task_list, get_running_task_list, \
    get_task_status, update_task_status, TASK_STATUS_COMPLETED

T = TypeVar("T")  # 泛型状态类型

'''
    类似于java的模板方法模式: 
        抽象类BaseNode: 模板方法
            1. 模板方法 __call__() 定义统一的业务流程算法: 异常、日志、前置/后置增强
            2. 具体业务逻辑如: process()设置为抽象方法, 由具备特定功能的子类具体实现
            3. LangGraph.invoke({"key": "value"}) ==> 触发 BaseNode子类(state) ==> 调用到 BaseNode#__call__()
        总结：
            __call__ 方法在这里是为了让 BaseNode 对象表现得像一个函数（Callable），
            从而符合 LangGraph 对节点的调用规范，同时利用它实现了AOP（面向切面编程）的效果，
            统一处理了日志、错误捕获等通用逻辑，而无需在每个子类的 process 方法里重复编写这些代码。
'''


class BaseNode(LoggerMixin, ABC):
    """
    导入流程节点基类

    所有节点类都应继承此基类，实现 process 方法。
    基类提供统一的日志、任务追踪和错误处理。

    使用示例:
        class MyNode(BaseNode):
            name = "my_node"

            def process(self, state):
                # 实现具体逻辑
                return state

        # 作为 LangGraph 节点使用
        node = MyNode()
        workflow.add_node("my_node", node)
    """

    name: str = "base_node"  # 节点名称，子类应覆盖

    def __init__(self, config: Optional[QueryConfig] = None):
        """
        初始化节点
        Args:
            config: 配置对象，默认使用全局配置
        """
        self.config = config or get_config()
        self.logger = self.init_logger()

    def __call__(self, state: T) -> T:
        """节点执行入口。

        LangGraph 调用节点时会调用此方法。
        提供统一的日志输出、任务追踪和异常处理。

        Args:
            state: 图状态字典。

        Returns:
            更新后的状态字典。

        Raises:
            QueryProcessError: 节点执行失败时抛出。
        """

        task_id = state.get("task_id", "")
        is_stream = state.get("is_stream", False)

        try:
            self.logger.info(f"--- {self.name} 开始 ---")
            if task_id:
                add_running_task(task_id, self.name)
                if is_stream:
                    self._push_progress(task_id)

            result = self.process(state)
            self.logger.info(f"--- {self.name} 完成 ---")
            if task_id:
                add_done_task(task_id, self.name)
                if is_stream:
                    self._push_progress(task_id)

                    if self.name == "answer_output_node":
                        update_task_status(task_id, TASK_STATUS_COMPLETED)
                        self._push_final(task_id=task_id, answer=state.get("answer", ""))

            return result
        except Exception as e:
            self.logger.error(f"{self.name} 执行失败: {e}")
            raise QueryProcessError(
                message=str(e),
                node_name=self.name,
                cause=e
            )

    @staticmethod
    def _push_progress(task_id: str):
        push_sse_event(task_id, SSEEvent.PROGRESS, {
            "status": get_task_status(task_id),
            "done_list": get_done_task_list(task_id),
            "running_list": get_running_task_list(task_id),
        })

    @staticmethod
    def _push_final(task_id: str, answer: str):
        push_sse_event(task_id, SSEEvent.FINAL, {
            "status": get_task_status(task_id),
            "done_list": get_done_task_list(task_id),
            "running_list": get_running_task_list(task_id),
            "answer": answer or ""
        })

    @abstractmethod
    def process(self, state: T) -> T:
        """节点核心处理逻辑。

        子类必须实现此方法。

        Args:
            state: 图状态字典。

        Returns:
            更新后的状态字典。
        """
        pass
