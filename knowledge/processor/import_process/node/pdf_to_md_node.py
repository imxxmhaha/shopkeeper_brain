import json
import subprocess
import time
from pathlib import Path

from knowledge.processor.import_process.base import BaseNode
from knowledge.processor.import_process.exceptions import ValidationError, FileProcessingError
from knowledge.processor.import_process.state import ImportGraphState


class PdfToMdNode(BaseNode):
    name = "pdf_to_md_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """
        解析pdf流程
        Args:
            state: 值域上下文

        Returns:
            处理之后的上下文值域
        """
        # 1. 参数校验
        pathed_import_file_path, pathed_file_dir = self._validate_state_inputs_path(state)
        # 2. 利用MinerU工具解析pdf为md
        exe_mineru_process_code = self._execute_mineru(pathed_import_file_path, pathed_file_dir)
        if exe_mineru_process_code != 0:
            raise FileProcessingError("MinerU解析PDF失败", self.name)

        # 3. 获取md的path
        md_path = self._obtain_md_path(pathed_import_file_path, pathed_file_dir)
        # 4. 更新state字典里面的md_path
        state["md_path"] = md_path
        # 5. 填充值域上下文 state 并返回
        return state


    def _validate_state_inputs_path(self, state: ImportGraphState) -> tuple[Path, Path]:
        """
        参数校验
        Args:
            state: 该节点收到的状态
        Returns:
            标准化之后的输入文件路径、输出目录
        """
        self.log_step("step1", "对状态的路径输入进行校验")
        # 1. 获取输入文件路径
        import_file_path = state.get("import_file_path", "")
        # 2. 获取解析后的输出目录
        file_dir = state.get("file_dir", "")

        # 3. 校验输入文件路径非空判断
        if not import_file_path:
            raise ValidationError("输入文件路径为空", self.name)

        # 4. 使用Path对象进行路径处理
        pathed_import_file_path = Path(import_file_path)

        # 5. 校验是否是真实的路径
        if not pathed_import_file_path.exists():
            raise FileProcessingError("解析文件路径有误", self.name)

        # 6. 判断输出目录是否为空
        if not file_dir:
            # 默认目录做兜底
            file_dir = pathed_import_file_path.parent

        # 7. 标准化输出目录
        pathed_file_dir = Path(file_dir)
        self.logger.info(f"上传文件的路径:{import_file_path}")
        self.logger.info(f"输出目录:{file_dir}")
        # 8. 返回 输出文件以及输出目录的标准path
        return pathed_import_file_path, pathed_file_dir

    def _execute_mineru(self, pathed_import_file_path, pathed_file_dir):
        """
            执行命令行
        Args:
            pathed_import_file_path: 解析后的文件路径
            pathed_file_dir: 解析后的文件输出目录
        Returns:
            mineru -p <input_path> -o <output_path> --source local
        """
        self.log_step("step2", "执行MinerU解析PDF")
        process_start_time = time.time()
        # 1. 构建命令行
        cmd = ["mineru", "-p", str(pathed_import_file_path), "-o", str(pathed_file_dir), "--source", "local", "-b", "pipeline"]
        # 2. 执行命令行(子进程执行命令行)
        self.logger.info(f"执行命令行:{cmd}")
        proc = subprocess.Popen(args=cmd,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                errors="replace",  # 替换成 ? 或者空心的菱形
                                text=True,  # 输出的内容是字符串  不是字节
                                encoding="utf-8",  # 输出的字符编码
                                bufsize=1,  # 按行缓存区输出
                                )

        # 3. 获取命令行执行结果
        for line in proc.stdout:
            self.logger.info(f"执行mineru产生的日志结果:{line}")

        # 4. 等待命令行执行完成, 得到状态码是0, 代表子进程成功执行完成. 反之, 没有纸吸管成功
        proc_wait_code = proc.wait()
        process_end_time = time.time()
        if proc_wait_code == 0:
            self.logger.info(
                f"执行mineru的返回状态码:{proc_wait_code} 耗时:{process_end_time - process_start_time:.2f}s, PDF文件:{pathed_import_file_path.name}")
        else:
            self.logger.error(f"执行mineru的返回状态码:{proc_wait_code}, PDF文件:{pathed_import_file_path.name}")
        # 5. 返回状态码
        return proc_wait_code

    def _obtain_md_path(self, pathed_import_file_path, pathed_file_dir):
        r"""
        获取md的path
            pathed_import_file_path: D:\ws\py_ws\20260316\project\01\shopkeeper_brain\knowledge\processor\import_process\import_temp_dir\万用表的使用.pdf
            pathed_file_dir: D:\ws\py_ws\20260316\project\01\shopkeeper_brain\knowledge\processor\import_process\import_temp_dir
        Args:
            pathed_import_file_path: 解析后的文件路径
            pathed_file_dir: 解析后的文件输出目录
        Returns:
            md_path: md文件的路径
        """
        self.log_step("step3", "获取md文件路径")
        md_file_name = pathed_import_file_path.stem + ".md"
        md_path = pathed_file_dir/ pathed_import_file_path.stem/ "auto" / md_file_name
        self.logger.info(f"md文件路径:{md_path}")
        return str(md_path)


if __name__ == '__main__':
    # setup_logging()
    pdf_to_md_node = PdfToMdNode()
    state = {
        "file_dir": r"D:\ws\py_ws\20260316\project\01\shopkeeper_brain\knowledge\processor\import_process\import_temp_dir",
        "import_file_path": r"D:\ws\py_ws\20260316\project\01\shopkeeper_brain\knowledge\processor\import_process\import_temp_dir\万用表的使用.pdf"
    }
    state = pdf_to_md_node(state)
    print(json.dumps(state, ensure_ascii=False, indent=4))
