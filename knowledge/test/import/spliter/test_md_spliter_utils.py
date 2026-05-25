import json
import os

from knowledge.processor.import_process.config import get_config
from knowledge.utils.md_spliter_util import MarkdownSplitter


def test_split_by_headings(test_md_content, file_title):
    # 1. 准备测试数据 (模拟复杂的 Markdown 内容)
#     test_md_content = """
# # 第一章：基础介绍
# 这是第一章的正文内容。
# 这里有一些介绍性的文字。
#
# ## 1.1 小节
# 这是 1.1 的内容。
#
# ```python
# # 这是一个 Python 注释，绝对不可以被识别成标题！
# def hello():
#     print("# 这也不是标题")
# ```
#
# ### 1.1.1 更深的层级
# 这里是 1.1.1 的内容。
# # 第二章：进阶用法
# 这是第二章的正文。
# 结尾内容。
# """
#
#     file_title = "万用表使用指南"

    print(f"--- 开始处理文件: {file_title} ---")

    # 调用静态方法
    result = MarkdownSplitter.split_by_headings(test_md_content, file_title)

    # 1. 控制台打印结果 (格式化 JSON)
    print(json.dumps(result, ensure_ascii=False, indent=4))

    # 2. 写入文件以便查看
    output_filename = "test_output.json"
    try:
        with open(output_filename, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=4)
        print(f"\n✅ 测试成功！结果已写入: {output_filename}")
    except Exception as e:
        print(f"\n❌ 文件写入失败: {e}")

def test_split_and_merge(test_md_content, file_title):
    print(f"--- 开始处理文件: {file_title} ---")
    # 调用静态方法
    sections = MarkdownSplitter.split_by_headings(test_md_content, file_title)
    config = get_config()
    # 1. 长切: 长文本切分
    current_sections = []
    for section in sections:
        current_sections.extend(MarkdownSplitter.split_long_section(section, config.max_content_length))

    # 2. 短合: 短文本合并(2.1 递归切分器切分以及原来文档中的标题下的内容比较小)
    final_sections = MarkdownSplitter.merge_short_section(current_sections, config.min_content_length, config.max_content_length)
    print(json.dumps(final_sections, ensure_ascii=False, indent=4))


def run_test_split_by_headings(file_path: str):
    # file_path = r"D:\ws\py_ws\20260316\project\01\shopkeeper_brain\knowledge\test\import\spliter\test_hierarchy.md"
    with open(file_path, "r", encoding="utf-8") as f:
        test_md_content = f.read()
    test_split_by_headings(test_md_content, "万用表使用指南")

def run_test_split_and_merge(file_path: str):
    # file_path = r"D:\ws\py_ws\20260316\project\01\shopkeeper_brain\knowledge\test\import\spliter\test_hierarchy.md"
    with open(file_path, "r", encoding="utf-8") as f:
        test_md_content = f.read()
    test_split_and_merge(test_md_content, "万用表使用指南")


if __name__ == "__main__":
    # file_path = r"D:\ws\py_ws\20260316\project\01\shopkeeper_brain\knowledge\test\import\spliter\test_spilt_1.md"
    file_path = r"D:\ws\py_ws\20260316\project\01\shopkeeper_brain\docs\万用表的使用\hybrid_auto\万用表的使用_new.md"
    # 测试分割标题
    # run_test_split_by_headings(file_path)
    # 测试分割标题 & 长切短合
    run_test_split_and_merge(file_path)