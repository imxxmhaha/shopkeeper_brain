"""
导入流程节点基类

定义统一的节点接口规范，提供通用功能
"""
import os
from abc import ABC, abstractmethod
from typing import TypeVar, Optional
from knowledge.utils.logging_config import LoggerMixin
import logging
from knowledge.processor.import_process.config import ImportConfig, get_config
from knowledge.processor.import_process.exceptions import ImportProcessError
from knowledge.utils.task_util import add_running_task, add_done_task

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

    def __init__(self, config: Optional[ImportConfig] = None):
        """
        初始化节点

        Args:
            config: 配置对象，默认使用全局配置
        """
        self.config = config or get_config()

        # --- 1.  获取当前实例的真实类名和所在文件名 ---
        # cls = self.__class__
        # current_class_name = cls.__name__
        # # 优雅提取文件名
        # module_path = getattr(cls, "__module__", "")
        # current_filename = f"{module_path.split('.')[-1]}.py" if module_path else "unknown.py"
        #
        # # --- 2. 获取基础 logger ---
        # base_logger = logging.getLogger(f"import.{self.name}")
        #
        # # 3. 使用 LoggerAdapter 包装，将类名和文件名作为额外上下文自动注入
        # # 注意：这里使用 'src_file' 避开了 logging 内置的只读属性 'filename'
        # self.logger = logging.LoggerAdapter(base_logger, {
        #     'classname': current_class_name,
        #     'src_file': current_filename
        # })

        self.logger = self.init_logger()



    def __call__(self, state: T) -> T:
        """
        节点执行入口
        LangGraph 调用节点时会调用此方法。
        提供统一的日志输出、任务追踪和异常处理。
        Args:
            state: 图状态字典
        Returns:
            更新后的状态字典
        Raises:
            ImportProcessError: 节点执行失败时抛出
        """
        self.logger.info(f"--- {self.name} 开始 ---")
        task_id = state.get("task_id", "")
        try:
            # 1. 开始准备执行节点
            self.logger.info(f"--- {self.name} 开始 ---")
            if task_id:
                # 1.1 更新节点状态
                add_running_task(task_id, self.name)

            # 2. 执行节点
            result = self.process(state)

            # 3. 执行节点成功
            self.logger.info(f"--- {self.name} 完成 ---")
            if task_id:
                # 3.1 更新状态
                add_done_task(task_id, self.name)

            return result
        except ImportProcessError:
            # 已经是自定义异常，直接抛出
            raise
        except Exception as e:
            self.logger.error(f"{self.name} 执行失败: {e}")
            raise ImportProcessError(
                message=str(e),
                node_name=self.name,
                cause=e
            )

    @abstractmethod
    def process(self, state: T) -> T:
        pass
