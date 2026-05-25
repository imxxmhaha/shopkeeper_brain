"""
    ![alt文本](图片路径)
    # 示例
    ![万用表正面图](images/image_0.png)
    ![](./images/photo.jpg)

    对MD文件的图片做转换
        1. 图片的描述内容
             图片生成摘要: VLM处理
        2. 图片地址的转换(本地->minio的访问url)

    处理流程：
        将 Markdown 文档切片（Chunking）并向量化入库，同时解析并保留图片对应的文本描述。
    设计意图：
        在将上下文投喂给大语言模型（LLM）时，补全视觉信息的语义缺失，确保模型能基于完整的图文信息进行推理。
    预期收益：
        嵌入精准：丰富 Chunk 的语义特征，提升向量空间的表征能力。
        检索精准：提高基于语义检索的命中率与相关性。
        生成精准：为 LLM 提供无损的上下文，最大化最终问答的准确性。
"""
import base64
import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Tuple, List, Dict, Deque, Any

from openai import OpenAI

from knowledge.processor.import_process.base import BaseNode
from knowledge.processor.import_process.config import get_config, ImportConfig
from knowledge.processor.import_process.exceptions import ValidationError, ImageProcessingError
from knowledge.processor.import_process.state import ImportGraphState
from knowledge.utils import re_md_util
from knowledge.utils.minio_util import get_minio_client


class MarkDownImageNode(BaseNode):
    """
        处理MD图片节点类
    """
    name = "md_img_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """

        Args:
            state: 上一个节点处理之后state的更新了md_path的状态

        Returns:
            返回state: 更新md_content=process_md
        """
        config = get_config()
        # 1. 处理文件路径(1.1 md内容 1.2 md的path 1.3 图片目录)
        md_content, md_path_obj, image_dir = self._get_md_content_and_path(state)
        if not image_dir.exists():
            self.logger.warn(f"文件 {md_path_obj.name}: pdf中暂无图片")
            state["md_content"] = md_content
            return state

        # 2. 扫描并处理图片(最复杂)
        target_images_info_list = self._scan_and_filter_images(md_content, image_dir, config)
        self.logger.info(f"scan_and_filter_images#target_images_info_list:{target_images_info_list}")

        # Step 3. 通过VML获取图片描述摘要 生成图片总结
        image_summaries = self._generate_image_summaries(
            md_path_obj.stem,
            target_images_info_list,
            config.requests_per_minute,
            config
        )

        # 4. 图片上传到minio,
        # 4.1 回写(图片描述和图片地址) 写回到md_content中
        # 4.2 vlm生成的摘要信息回写到 图片的![] (alt中)
        # 初始化 MinIO 客户端
        minio_client = get_minio_client()
        new_md_content = self._upload_images_and_replace_links(
            minio_client,
            md_path_obj.stem,
            target_images_info_list,
            image_summaries,
            md_content,
            config
        )
        state["md_content"] = new_md_content

        # Step 5: 备份生成新的 Markdown 文件
        new_md_file_path = self._backup_new_md_file(state["md_path"], new_md_content)
        state["md_path"] = new_md_file_path

        # 6. 返回state
        return state

    def _upload_images_and_replace_links(
            self,
            minio_client,
            document_stem: str,
            target_images_info_list: List[Tuple[str, str, Tuple[str, str, str]]],
            image_summaries: Dict[str, str],
            md_content: str,
            config
    ) -> str:
        """
        将图片上传至 MinIO 并替换 Markdown 中的本地链接。
        Args:
            minio_client: MinIO 客户端实例。
            document_stem (str): 文档文件名。
            target_images_info_list (List): 图片信息列表。
            image_summaries (Dict): 图片摘要字典。
            md_content (str): 原始 Markdown 内容。
            config: 配置对象。

        Returns:
            str: 替换链接后的 Markdown 内容。
        """
        self.log_step( "step4#_upload_images_and_replace_links","上传图片并替换链接")
        # 1. 上传本地图片到minio获取到远程图片链接{"filename":"remote_url"}
        self.log_step( "step4.1#_do_upload_minio","上传图片到minio")
        uploaded_urls = self._do_upload_minio(config, document_stem, minio_client, target_images_info_list)

        # 2. 替换Markdown 中的图片链接 以及![vml获取的摘要]
        self.log_step( "step4.2#replace_md_images","替换本地图片链接以及摘要")
        new_md_content = re_md_util.replace_md_images(md_content, uploaded_urls, image_summaries)
        return new_md_content

    #
    def _do_upload_minio(self, config, document_stem: str, minio_client,
                         target_images_info_list: list[tuple[str, str, tuple[str, str, str]]]) -> dict[Any, Any]:

        uploaded_urls = {}
        # 1. 遍历上传 图片到 minio
        for image_name, image_path, _ in target_images_info_list:
            object_name = f"{document_stem}/{image_name}"
            if minio_client:
                try:
                    minio_client.fput_object(
                        config.minio_bucket,
                        object_name,
                        image_path,
                    )
                    remote_url = config.get_minio_base_url() + "/" + config.minio_bucket + "/" + object_name
                    self.logger.info(f"{image_name}图片上传到minio成功")
                    uploaded_urls[image_name] = remote_url
                    self.logger.info(f"图片上传成功: {image_name} -> {remote_url}")
                except Exception as e:
                    self.logger.warning(f"图片上传失败 {image_name}: {e}")
                    self.logger.warning(f"{image_name}上传到minio失败")
                    uploaded_urls[image_name] = "http://minio_mock/" + document_stem + "/" + image_name  # 可选

        self.logger.info(f"成功替换了 {len(uploaded_urls)} 张图片的链接。")
        self.logger.info(f"替换的链接: {uploaded_urls}")
        return uploaded_urls

    def _get_md_content_and_path(self, state: ImportGraphState) -> Tuple[str, Path, Path]:
        """
            获取md文件内容
        Args:
            state:

        Returns:
            md_content: md的内容
            md_path: md的路径
            image_dir: 图片目录
        """
        self.log_step("step1-self._get_md_content_and_path", "读取md文件内容以及图片目录")

        # 1. 获取md_path
        md_path = state.get("md_path", "")

        # 2. 校验md_path是否为空
        if not md_path:
            raise ValidationError("md_path is None", self.name)

        # 3. 校验路径是否有效
        md_path_obj = Path(md_path)
        if not md_path_obj.exists():
            raise ValidationError("md_path is invalid", self.name)

        # 4. 读取md内容
        lines = []
        with open(md_path_obj, "r", encoding="utf-8") as f:
            for line in f:
                lines.append(line)

        # 将所有行拼接成完整的 Markdown 内容
        md_content = "".join(lines)

        # 5. 获取图片目录
        image_dir = md_path_obj.parent / "images"

        return md_content, md_path_obj, image_dir

    def _scan_and_filter_images(self, md_content: str, image_dir: Path, config: ImportConfig) -> List[
        Tuple[str, str, Tuple[str, str, str]]]:
        """
            扫描并处理图片
            返回所有有效图片的丰富信息: [(images_name,image_path,图片的上下文)]
            图片上下文: 上文  图片  下文
                找上下文策略:
                    1. 先找到当前图片最近的一个标题(定位标配的位置以及标题的内容)
                    2. 找到图片位置索引与标题位置的索引
                    3. 定位到两个索引之间区域的内容
                    4. 按照段落、最大字符数选择从这个区域中最终留下多少

        Args:
            md_content: md内容
            md_path_obj: md路径
            image_dir: 图片文件夹

        Returns:

        """
        self.log_step("step2-self._scan_and_filter_images#扫描筛选图片", f"扫描图片文件目录:{image_dir}")
        target_images = []
        # 2.1. 遍历文件夹中的所有项目
        for img_name in os.listdir(image_dir):
            # 2.1.1 拼接完整的文件路径 转成Path对象
            img_path = os.path.join(image_dir, img_name)

            # 2.1.2 确保这是一个文件（而不是子文件夹），并且后缀名符合要求（不区分大小写）
            if os.path.isfile(img_path) and img_name.lower().endswith(tuple(config.image_extensions)):
                self.logger.info(f"正在处理图片: {img_path}")

                # 2.2 提取上下文
                # 在 Markdown 内容中查找该图片的引用上下文
                contexts_list = self._find_image_contexts_in_md(md_content, img_name)

                if not contexts_list:
                    self.logger.warning(f"图片 {img_name} 未在文档中被引用，跳过。")
                    continue

                # 取第一个引用处的上下文用于生成摘要
                primary_context = contexts_list[0]
                # 2.3 存储到列表中
                target_images.append((img_name, img_path, primary_context))
            else:
                # 跳过非目标文件
                self.logger.info(f"跳过非图片文件: {img_path}")

        return target_images

    def _find_image_contexts_in_md(self, md_content,
                                   img_name,
                                   max_chars: int = 100
                                   ) -> List[Tuple[str, str, str]]:
        """
            从MD文档提取图片上下文信息
            思路: 使用正则查找图片在md的位置
        Args:
            md_content: 要操作的md
            img_name: 要定位的图片名字

        Returns:

        """
        self.log_step("step2.1-self._find_image_contexts_in_md#提取上下文", f"扫描图片名称:{img_name}")
        contexts_list = []
        # 定义正则的规则(从md中国找到图片)
        # 标准的图片在md中的语法结构: ![图片描述](images/aaa.jpg"提示")
        content_lines = md_content.split("\n")
        for line_index, line in enumerate(content_lines):
            #  正则处理图片描述, 图片名称, 提示内容
            is_match_image_info = re_md_util.is_match_image_info(line, img_name)
            if not is_match_image_info:
                continue

            # 提取图片描述, 图片名称, 提示内容
            # alt, name, title = re_md_util.extract_image_info(line, img_name)
            # self.logger.info(f"图片描述: {alt}, 图片名称: {name}, 提示内容: {title}")

            # 找图片上文
            # 找标题
            head_title = ""  # 初始化md标题
            head_index = -1  # 初始化标题索引
            for i in range(line_index - 1, -1, -1):
                if re_md_util.is_match_md_title(content_lines[i]):
                    head_title = content_lines[i]
                    head_index = i
                    break

            # 找到需要截取的上文索引
            pre_content_start_index = head_index + 1
            pre_content_end_index = line_index
            pre_lines = content_lines[pre_content_start_index: pre_content_end_index]
            pre_paragraphs = self._extract_paragraphs_with_limit(
                pre_lines, max_chars, direction="backward"
            )

            # 向下查找下文边界
            next_heading_idx = len(content_lines)
            for i in range(line_index + 1, len(content_lines)):
                if re_md_util.is_match_md_title(content_lines[i]):
                    next_heading_idx = i
                    break

            post_lines = content_lines[line_index + 1:next_heading_idx]
            post_paragraphs = self._extract_paragraphs_with_limit(
                post_lines, max_chars, direction="forward"
            )

            contexts_list.append((head_title, pre_paragraphs, post_paragraphs))

        return contexts_list

    def _extract_paragraphs_with_limit(
            self,
            lines: List[str],
            max_chars: int,
            direction: str = "forward"
    ) -> str:
        """
        从给定的行列表中提取完整段落，总字符数不超过 max_chars。
        """
        self.log_step("step2.2-self._extract_paragraphs_with_limit#提取段落限制字数", f"上下文:{lines}")

        # 1. 将连续的非空行合并为段落，并过滤掉纯图片行
        paragraphs = []
        current_para = []

        for line in lines:
            stripped = line.strip()
            if not stripped:
                # 遇到空行，结算当前段落
                if current_para:
                    paragraphs.append("\n".join(current_para))
                    current_para = []
            elif re_md_util.is_image_line(line):
                # 遇到图片行，跳过并结算当前段落
                if current_para:
                    paragraphs.append("\n".join(current_para))
                    current_para = []
            else:
                # 普通文本行，加入当前段落
                current_para.append(stripped)

        # 结算最后一个段落
        if current_para:
            paragraphs.append("\n".join(current_para))

        if not paragraphs:
            return ""

        # 2. 根据方向处理段落顺序
        # 如果是从后往前取，先反转段落列表
        if direction == "backward":
            paragraphs.reverse()

        # 3. 在字符数限制内尽量多取完整段落
        selected = []
        total_chars = 0

        for para in paragraphs:
            para_len = len(para)
            # 如果加上当前段落会超限，且已经选了段落，则停止
            if total_chars + para_len > max_chars and selected:
                break
            selected.append(para)
            total_chars += para_len

        # 4. 如果是 backward 模式，取完后需要把结果反转回正常的阅读顺序
        if direction == "backward":
            selected.reverse()

        return "\n\n".join(selected)

    def _generate_image_summaries(
            self,
            document_stem: str,
            target_images_info_list: List[Tuple[str, str, Tuple[str, str, str]]],
            requests_per_minute: int,
            config
    ) -> Dict[str, str]:
        """
        调用多模态模型为图片生成内容摘要。
        Args:
            document_stem (str): 文档文件名（不含扩展名）。
            target_images_info_list (List): 待处理图片信息列表。
            requests_per_minute (int): API 请求速率限制。
            config: 全局配置对象。

        Returns:
            Dict[str, str]: 图片文件名到摘要的映射。
        """
        self.log_step("step3#self._generate_image_summaries", "调用VLM生成图片总结")
        image_summaries = {}
        request_timestamps: Deque[float] = deque()
        # 1. 构建openAI客户端
        try:
            client = OpenAI(api_key=config.openai_api_key, base_url=config.openai_api_base)
        except Exception as e:
            self.logger.error(f"构建openai失败: {e}")

        # 2. 发送请求(提取摘要)
        for img_name, img_path, context_tuple in target_images_info_list:
            self.logger.debug(f"正在生成{img_name}的摘要 ")
            # 应用速率限制
            self._enforce_rate_limit(request_timestamps, requests_per_minute)
            summary_text = self._call_vlm_for_summary(
                client,
                config.vl_model,
                img_path,
                document_stem,
                context_tuple
            )
            # 3. 构建字典映射 图片:摘要
            image_summaries[img_name] = summary_text

        # 4. 返回映射表
        return image_summaries

    def _call_vlm_for_summary(
            self,
            client,
            model_name: str,
            image_path: str,
            doc_title: str,
            context_tuple: Tuple[str, str, str]
    ) -> str:
        """
        调用 VLM 接口生成图片描述。

        Args:
            client: OpenAI 客户端实例。
            model_name (str): 模型名称。
            image_path (str): 图片文件路径。
            doc_title (str): 文档标题。
            context_tuple (Tuple[str, str, str]): 上下文三元组。

        Returns:
            str: 生成的图片摘要。
        """
        self.log_step("step3.2#self._call_vlm_for_summary", "do调用VLM生成图片总结")
        # 读取并 Base64 编码
        try:
            with open(image_path, "rb") as image_file:
                base64_image = base64.b64encode(image_file.read()).decode("utf-8")
        except IOError as e:
            self.logger.error(f"无法读取图片文件 {image_path}: {e}")
            return "图片读取失败"

        section_heading, pre_text, post_text = context_tuple

        # 构造 Prompt
        context_parts = []
        if section_heading:
            context_parts.append(f"所属章节标题：{section_heading}")
        if pre_text:
            context_parts.append(f"图片上文：{pre_text}")
        if post_text:
            context_parts.append(f"图片下文：{post_text}")

        context_info = "\n".join(context_parts) if context_parts else "无可用上下文"

        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"""任务：为Markdown文档中的图片生成一个简短的中文标题。
背景信息：
1. 所属文档标题："{doc_title}"
2. 图片上下文：
   {context_info}
请结合图片视觉内容和上述上下文信息，用中文简要总结这张图片的内容，
生成一个精准的中文标题（不要包含"图片"二字）。""",
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=100,
                temperature=0.3
            )
            summary = response.choices[0].message.content.strip().replace("\n", " ")
            self.logger.info(f"图片摘要生成成功 {image_path}: {summary}")
            return summary
        except Exception as e:
            self.logger.warning(f"图片摘要生成失败 {image_path}: {e}")
            return "图片描述"

    def _enforce_rate_limit(
            self,
            request_timestamps: Deque[float],
            max_requests: int,
            window_seconds: int = 60
    ):
        """
        强制执行 API 请求速率限制。

        Args:
            request_timestamps (Deque[float]): 请求时间戳队列。
            max_requests (int): 窗口内最大请求数。
            window_seconds (int, optional): 时间窗口大小（秒）。
        """
        self.log_step("step3.1#self._enforce_rate_limit", "生成摘要-流控处理")
        current_time = time.time()

        # 移除窗口外的时间戳
        while request_timestamps and \
                current_time - request_timestamps[0] >= window_seconds:
            request_timestamps.popleft()

        # 达到上限则等待
        if len(request_timestamps) >= max_requests:
            sleep_duration = window_seconds - (current_time - request_timestamps[0])
            if sleep_duration > 0:
                self.logger.info(f"达到速率限制，暂停 {sleep_duration:.2f} 秒...")
                time.sleep(sleep_duration)

            current_time = time.time()
            while request_timestamps and \
                    current_time - request_timestamps[0] >= window_seconds:
                request_timestamps.popleft()

        request_timestamps.append(current_time)

    def _backup_new_md_file(
            self,
            original_md_path_str: str,
            new_md_content: str
    ) -> str:
        """
        将处理后的 Markdown 内容写入新文件。

        Args:
            original_md_path_str (str): 原始文件路径。
            new_md_content (str): 新的 Markdown 内容。

        Returns:
            str: 新文件的绝对路径。
        """
        self.log_step("step_5#_backup_new_md_file", "备份新文件")

        original_path = Path(original_md_path_str)
        new_file_path = original_path.with_name(
            f"{original_path.stem}_new{original_path.suffix}"
        )

        try:
            with open(new_file_path, "w", encoding="utf-8") as f:
                f.write(new_md_content)
            self.logger.info(f"处理后的文件已备份至: {new_file_path}")
        except IOError as e:
            self.logger.error(f"写入新文件失败 {new_file_path}: {e}")
            raise ImageProcessingError(f"文件写入失败: {e}", node_name=self.name)

        return str(new_file_path)


if __name__ == '__main__':
    # setup_logging()
    # 1. 构建该节点需要的state
    test_state = {
        "is_pdf_read_enabled": True,
        "import_file_path": "D:\\ws\\py_ws\\20260316\\project\\01\\shopkeeper_brain\\knowledge\\processor\\import_process\\import_temp_dir\\万用表的使用.pdf",
        "file_dir": "D:\\ws\\py_ws\\20260316\\project\\01\\shopkeeper_brain\\knowledge\\processor\\import_process\\import_temp_dir",
        "pdf_path": "D:\\ws\\py_ws\\20260316\\project\\01\\shopkeeper_brain\\knowledge\\processor\\import_process\\import_temp_dir\\万用表的使用.pdf",
        "file_title": "万用表的使用",
        "md_path": "D:\\ws\\py_ws\\20260316\\project\\01\\shopkeeper_brain\\knowledge\\processor\\import_process\\import_temp_dir\\万用表的使用\\hybrid_auto\\万用表的使用.md"
    }

    mark_down_image_node = MarkDownImageNode()
    processed_state = mark_down_image_node(test_state)
    print(json.dumps(processed_state, ensure_ascii=False, indent=4))
