import json
import os
from typing import Tuple, List, Dict, Any

from knowledge.processor.import_process.base import BaseNode
from knowledge.processor.import_process.config import get_config
from knowledge.processor.import_process.state import ImportGraphState
from knowledge.utils.md_spliter_util import MarkdownSplitter

"""
    1. 粗切: 按照标题切分
        当前标题, 父标题, 文档名称, 标题内部正文
        
    2. 精切:
        1. 拆分: 递归文本切分器对 粗切内容 超过最大文本长度的部分 进一步切分
        2. 合并: 对于小文本进行语义合并
"""


class DocumentSpliterNode(BaseNode):
    name = "document_split_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        # 加载--->打散（1. 嵌入模型语义更准确 2.注入元数据 3.多路召回 4.性能、成本低----->减少LLM的幻觉，提高检索质量）---->组合:LLM就想成人的脑子
        # 1. 参数准备
        md_content, file_title, max_content_length, min_content_length = self._get_inputs(state)
        # 2. 初切: 根据标题切割(核心)
        sections = MarkdownSplitter.split_by_headings(md_content, file_title)

        # 3. 精切处理【长切短合】: (切分 or 合并)
        final_sections = self.split_and_merge(sections, max_content_length, min_content_length)

        # 4. 组装
        chunks = self._assemble_chunk(final_sections)

        # 5. 更新state:chunks
        state['chunks'] = chunks

        # 6. 日志统计
        self._log_summary(md_content, chunks, max_content_length)

        # 7. 备份
        self._backup_chunks(state, chunks)
        return state

    def _get_inputs(self, state: ImportGraphState) -> Tuple[str, str, int, int]:

        self.log_step("step1#_get_inputs", "切分文档的参数校验以及获取...")

        config = get_config()
        # 1. 获取md_content
        md_content = state.get('md_content')

        # 2. 统一换行符
        if md_content:
            md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")

        # 3. 获取文件标题
        file_title = state.get('file_title')

        # 4. 校验最大最小值
        if config.max_content_length <= 0 or config.min_content_length <= 0 or config.max_content_length <= config.min_content_length:
            raise ValueError(f"切片长度参数校验失败")
        return md_content, file_title, config.max_content_length, config.min_content_length

    def split_and_merge(self, sections: List[Dict[str, Any]], max_content_length: int, min_content_length: int) -> List[
        Dict[str, Any]]:
        """

        Args:
            sections: 根据一级标题切分后的所有section（章节）块
            max_content_length: 每一个section的content内容【title+body】长度最多不能超过指定 :将标题注入到内容中（标题注入：明确定位这一块的归属）
            min_content_length: 每一个section的content内容 长度如果比min_content_length小，尝试进行合并（合并：同源）

        Returns:
            List[section]

        """
        self.log_step("step3", "切分及合并...")

        # 1. 长切: 长文本切分
        current_sections = []
        for section in sections:
            current_sections.extend(MarkdownSplitter.split_long_section(section, max_content_length))

        # 2. 短合: 短文本合并(2.1 递归切分器切分以及原来文档中的标题下的内容比较小)
        final_sections = MarkdownSplitter.merge_short_section(current_sections, min_content_length, max_content_length)
        print(json.dumps(final_sections, ensure_ascii=False, indent=4))
        # 3. 返回
        return final_sections

    def _assemble_chunk(self, final_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
         最终组合chunk
        Args:
            final_chunks:

        Returns:

        """

        self.log_step("step4", "组装最终的切片信息...")
        chunks = []
        for chunk in final_chunks:

            # 1. 获取chunk的信息
            title = chunk.get('title')
            file_title = chunk.get('file_title')
            parent_title = chunk.get('parent_title')
            body = chunk.get('body')
            content = f"{title}\n\n{body}"

            # 2. 构建最终chunk对象
            assemble_chunk = {
                "title": title,
                "file_title": file_title,
                "parent_title": parent_title,
                "content": content,
            }

            # 3.判断part是否存在
            if "part" in chunk:
                assemble_chunk['part'] = chunk.get('part')

            chunks.append(assemble_chunk)

        return chunks

        # ------------------------------------------------------------------ #
        #                       日志 & 备份                                    #
        # ------------------------------------------------------------------ #

    def _log_summary(self, raw_content: str, chunks: List[dict], max_length: int):
        """输出切分统计信息"""
        self.log_step("step5", "输出统计")

        lines_count = raw_content.count("\n") + 1
        self.logger.info(f"原文档行数: {lines_count}")
        self.logger.info(f"最终切分章节数: {len(chunks)}")
        self.logger.info(f"最大切片长度: {max_length}")

        if chunks:
            self.logger.info("章节预览:")
            for i, sec in enumerate(chunks[:5]):
                title = sec.get("title", "")[:30]
                self.logger.info(f"  {i + 1}. {title}...")
            if len(chunks) > 5:
                self.logger.info(f"  ... 还有 {len(chunks) - 5} 个章节")

    def _backup_chunks(self, state: ImportGraphState, sections: List[dict]):
        """将切分结果备份到 JSON 文件"""
        self.log_step("step6", "备份切片")

        local_dir = state.get("file_dir", "")
        if not local_dir:
            self.logger.debug("未设置 file_dir，跳过备份")
            return

        try:
            os.makedirs(local_dir, exist_ok=True)
            output_path = os.path.join(local_dir, "chunks.json")
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(sections, f, ensure_ascii=False, indent=2)
            self.logger.info(f"已备份到: {output_path}")

        except Exception as e:
            self.logger.warning(f"备份失败: {e}")


if __name__ == '__main__':
    # setup_logging()
    file_path = r"D:\ws\py_ws\20260316\project\01\shopkeeper_brain\docs\万用表的使用\auto\万用表的使用_new.md"
    with open(file_path, "r", encoding="utf-8") as f:
        test_md_content = f.read()
    # 1. 构建该节点需要的state
    test_state = {
        "is_pdf_read_enabled": True,
        "import_file_path": "D:\\ws\\py_ws\\20260316\\project\\01\\shopkeeper_brain\\knowledge\\processor\\import_process\\import_temp_dir\\万用表的使用.pdf",
        "file_dir": "D:\\ws\\py_ws\\20260316\\project\\01\\shopkeeper_brain\\knowledge\\processor\\import_process\\import_temp_dir",
        "pdf_path": "D:\\ws\\py_ws\\20260316\\project\\01\\shopkeeper_brain\\knowledge\\processor\\import_process\\import_temp_dir\\万用表的使用.pdf",
        "file_title": "万用表的使用",
        "md_path": "D:\\ws\\py_ws\\20260316\\project\\01\\shopkeeper_brain\\knowledge\\processor\\import_process\\import_temp_dir\\万用表的使用\\auto\\万用表的使用.md",
        "md_content": test_md_content
    }

    document_spliter_node = DocumentSpliterNode()
    processed_state = document_spliter_node(test_state)
    print("===============" * 3)
    print(json.dumps(processed_state, ensure_ascii=False, indent=4))
