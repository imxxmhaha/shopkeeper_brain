import inspect
import logging
import colorlog
import os
import re

# =================================================================================
# 1. 配置常量区 (集中管理，一目了然)
# =================================================================================
LOG_COLORS = {
    'DEBUG': 'cyan',
    'INFO': 'green',
    'WARNING': 'yellow',
    'ERROR': 'red',
    'CRITICAL': 'red,bg_white',
}

CONSOLE_FORMAT = (
    '%(log_color)s'
    '[%(asctime)s] '
    '[%(levelname)8s] '
    '[%(src_file)s:%(lineno)d] '  # 控制台显示源文件名
    '[%(classname)s] '
    '- %(message)s'
    '%(reset)s'
)

FILE_FORMAT = (
    '[%(asctime)s] '
    '[%(levelname)8s] '
    '[%(src_file)s:%(lineno)d] '  # 控制台显示源文件名
    '[%(classname)s] '  # 控制台显示源文件名
    '- %(message)s'
)

DATE_FORMAT = '%Y-%m-%d %H:%M:%S'


# =================================================================================
# 2. 核心工具类 (逻辑清晰，职责单一)
# =================================================================================

class _SmartFormatter(colorlog.ColoredFormatter):
    """
    内部工具类：支持自动剥离 ANSI 颜色码。
    通过构造函数参数决定是否保留颜色，比 hasattr 判断更优雅。
    """
    # ANSI 转义序列正则
    _ANSI_ESCAPE_PATTERN = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')

    def __init__(self, fmt: str, datefmt: str, strip_ansi: bool = False, **kwargs):
        super().__init__(fmt, datefmt=datefmt, **kwargs)
        self._strip_ansi = strip_ansi

    def format(self, record: logging.LogRecord) -> str:
        # 1. 注入自定义字段
        record.classname = getattr(record, 'classname', 'N/A')
        record.src_file = getattr(record, 'src_file', record.filename)

        # 2. 父类格式化 (生成带颜色的字符串)
        log_msg = super().format(record)

        # 3. 如果需要，剥离 ANSI 码
        if self._strip_ansi:
            log_msg = self._ANSI_ESCAPE_PATTERN.sub('', log_msg)

        return log_msg


class LoggerMixin:
    """便捷日志混入类"""

    def log_step(self, step_name: str, message: str = ""):
        log_msg = f"[{step_name}]"
        if message:
            log_msg += f" {message}"
        self.logger.info(log_msg)

    def init_logger(self) -> logging.LoggerAdapter:
        # --- 1.  获取当前实例的真实类名和所在文件名 ---
        cls = self.__class__
        current_class_name = cls.__name__
        # 优雅提取文件名
        module_path = getattr(cls, "__module__", "")
        current_filename = f"{module_path.split('.')[-1]}.py" if module_path else "unknown.py"

        # --- 2. 获取基础 logger ---
        logger_name = getattr(self, "name", current_class_name)
        base_logger = logging.getLogger(f"import.{logger_name}")

        # 3. 使用 LoggerAdapter 包装，将类名和文件名作为额外上下文自动注入
        # 注意：这里使用 'src_file' 避开了 logging 内置的只读属性 'filename'
        adapter = logging.LoggerAdapter(base_logger, {'classname': current_class_name, 'src_file': current_filename})
        adapter.info(f">>>LoggerMixin#init_logger init {logger_name} logger success")
        return adapter


def get_contextual_frame_logger(cls):
    # 1. 获取当前调用栈
    # 0 是当前行, 1 是 get_logger 内部, 2 就是调用 get_logger 的那一层（比如 DocumentSpliterNode 的方法）
    frame = inspect.currentframe().f_back.f_back

    # 2. 提取调用者的类名 (DocumentSpliterNode)
    caller_class_name = "UnknownCaller"

    # 3. 提取当前工具类的信息 (MarkdownSplitter.split_long_section)
    current_class_name = cls.__name__
    # 假设 split_long_section 是类方法或静态方法，我们手动拼接方法名（或者通过 frame 提取）
    # 这里为了灵活，我们直接拿调用时的函数名，或者直接写死当前类名
    method_name = frame.f_code.co_name  # 获取调用者的方法名（可选）
    actual_executor = f"{current_class_name}.{method_name}"  # 你期望的后缀

    # 提取文件名（依然使用当前工具类的文件名，方便定位代码）
    module_path = getattr(cls, "__module__", "")
    current_filename = f"{module_path.split('.')[-1]}.py" if module_path else "unknown.py"

    try:
        # 2. 智能向上回溯，最多找 5 层（防止死循环）
        # f_back 就是往回找一层调用者
        for _ in range(5):
            if frame is None:
                break
            frame = frame.f_back

            # 3. 检查当前帧的局部变量中是否有 'self'，并且它看起来像个类实例
            if frame and 'self' in frame.f_locals:
                instance = frame.f_locals['self']
                # 排除掉 logging 模块自身的一些内部类，确保找到的是业务代码的调用者
                if not isinstance(instance, (logging.Logger, logging.LoggerAdapter)):
                    caller_class_name = instance.__class__.__name__
                    break
    finally:
        # 4. 良好习惯：手动释放 frame 引用，防止内存循环引用
        del frame

    # 4. 组合成你想要的格式：调用者#实际执行者
    log_classname = f"{caller_class_name}#{actual_executor}"

    # 5. 生成带组合上下文的 Logger
    base_logger = logging.getLogger(f"import.{current_class_name}")
    return logging.LoggerAdapter(base_logger, {
        'classname': log_classname,  # 注入组合后的类名
        'src_file': current_filename
    })


# =================================================================================
# 3. 全局配置初始化 (单次执行，模块级作用域)
# =================================================================================
def _setup_logging(file_type: str = "import"):
    file_name = 'import_process.log'
    if file_type == 'query':
        file_name = 'query_process.log'

    if getattr(logging, '_is_configured', False):
        return
    logging._is_configured = True

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # 清理可能存在的旧处理器
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # --- 控制台处理器 (保留颜色) ---
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = _SmartFormatter(
        fmt=CONSOLE_FORMAT,
        datefmt=DATE_FORMAT,
        strip_ansi=False,  # 控制台不剥离
        log_colors=LOG_COLORS
    )
    console_handler.setFormatter(console_formatter)

    # --- 文件处理器 (剥离颜色) ---
    try:

        # 1. 尝试从 .env 获取 LOG_DIR_PATH
        custom_log_dir = os.getenv('LOG_DIR_PATH')

        if custom_log_dir:
            # 如果 .env 中设置了路径，直接使用
            log_dir = custom_log_dir
        else:
            # 2. 如果未设置，回退到项目根目录下的 logs 文件夹
            # __file__ 是当前文件 (logging_config.py)，向上找两级即项目根目录
            # __file__ 是当前文件，向上找两级是项目根目录，再向上找一级就是上级目录
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            log_dir = os.path.join(base_dir, 'logs')
            os.makedirs(log_dir, exist_ok=True)

        file_handler = logging.FileHandler(
            os.path.join(log_dir, file_name),
            encoding='utf-8'
        )
        file_handler.setLevel(logging.INFO)
        file_formatter = _SmartFormatter(
            fmt=FILE_FORMAT,
            datefmt=DATE_FORMAT,
            strip_ansi=True  # 文件剥离颜色
        )
        file_handler.setFormatter(file_formatter)

    except Exception as e:
        print(f"日志文件初始化失败: {e}")
        file_handler = None

    # --- 注册处理器 ---
    root_logger.addHandler(console_handler)
    if file_handler:
        root_logger.addHandler(file_handler)


# 执行配置
# _setup_logging()
