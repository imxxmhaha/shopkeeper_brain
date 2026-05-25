import logging
import re
from typing import Dict, Any
from typing import List
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

from knowledge.processor.import_process.exceptions import FileProcessingError
from knowledge.utils.logging_config import get_contextual_frame_logger


# 为工具类创建一个独立的 Logger
# 这样至少能保证显示是哪个工具文件打的日志


class MarkdownTableLinearizer:

    """
    解决：HTML复杂合并单元格、无表头KV表、左上角空置交叉表、原生MD表
    """

    HTML_TABLE_PATTERN = re.compile(r"<table.*?>.*?</table>", re.IGNORECASE | re.DOTALL)
    MD_TABLE_PATTERN = re.compile(
        r'((?:^[ \t]*\|.*\|[ \t]*\n)'
        r'(?:^[ \t]*\|[ \t]*[-:]+[-| :]*\|[ \t]*\n)'
        r'(?:^[ \t]*\|.*\|[ \t]*(?:\n|$))*)',
        re.MULTILINE
    )

    @classmethod
    def process(cls, content: str) -> str:
        if not content:
            return content

        if "<table" in content.lower():
            content = cls.HTML_TABLE_PATTERN.sub(cls._replace_html_table, content)

        if "|" in content:
            content = cls.MD_TABLE_PATTERN.sub(cls._replace_md_table, content)

        return content

    @classmethod
    def _replace_html_table(cls, match) -> str:
        html_content = match.group(0)
        soup = BeautifulSoup(html_content, "html.parser")
        table = soup.find("table")
        if not table: return html_content

        rows = table.find_all("tr")
        if not rows: return html_content

        # 嗅探 HTML 中是否使用了标准的 <th> 表头标签
        has_th = len(table.find_all("th")) > 0

        grid = []
        for _ in range(len(rows)):
            grid.append([])

        for row_idx, row in enumerate(rows):
            col_idx = 0
            for cell in row.find_all(['td', 'th']):
                while col_idx < len(grid[row_idx]) and grid[row_idx][col_idx] is not None:
                    col_idx += 1

                rowspan = int(cell.get('rowspan', 1))
                colspan = int(cell.get('colspan', 1))
                # 使用 separator 保证 <br> 换行能变成空格，不会粘连
                text = cell.get_text(separator=" ", strip=True)

                for r in range(row_idx, row_idx + rowspan):
                    while len(grid) <= r: grid.append([])
                    while len(grid[r]) < col_idx + colspan: grid[r].append(None)
                    for c in range(col_idx, col_idx + colspan):
                        grid[r][c] = text
                col_idx += colspan

        return cls._grid_to_text(grid, is_md=False, has_th=has_th)

    @classmethod
    def _replace_md_table(cls, match) -> str:
        md_text = match.group(0).strip()
        lines = md_text.split('\n')
        grid = []
        for line in lines:
            if re.match(r'^[ \t]*\|[ \t\-|:]+\|[ \t]*$', line): continue
            cells = [cell.strip() for cell in line.strip('|').split('|')]
            grid.append(cells)
        # Markdown 表格天生自带表头结构
        return cls._grid_to_text(grid, is_md=True, has_th=False)

    @classmethod
    def _grid_to_text(cls, grid: List[List[str]], is_md: bool, has_th: bool) -> str:
        if not grid or not grid[0]: return ""

        cols_count = max(len(r) for r in grid)
        # 补齐不规则行的列数，防越界
        for r in grid:
            while len(r) < cols_count: r.append("")

        is_header_row = False
        if is_md or has_th:
            is_header_row = True
        # 重点防御：如果左上角是空的，这绝对是一个交叉表头！绝不能当废数据丢弃！
        elif grid[0][0] == "":
            is_header_row = True
        # 一般大于两列的表格，第一行基本都是表头
        elif cols_count > 2:
            is_header_row = True

        res = []

        if not is_header_row and cols_count == 2:
            # 【策略 1：纯 K-V 表格】
            for r in grid:
                k, v = r[0], r[1]
                if k or v:
                    k_str = k if k else "未知属性"
                    v_str = v if v else "无"
                    res.append(f"- 【{k_str}】：{v_str}。")
        else:
            # 【策略 2：带有表头定义的标准/交叉表格】
            headers = grid[0]
            for r in grid[1:]:
                # 跳过完全空的数据行
                if not any(r): continue

                subject = r[0] if r[0] else "未知项目"
                subject_header = headers[0] if headers[0] else ""

                props = []
                for c in range(1, cols_count):
                    head = headers[c] if headers[c] else f"属性{c}"
                    val = r[c] if r[c] else ""

                    if val and val not in ('-', '/', '\\', '无'):
                        props.append(f"{head}为{val}")

                if props:
                    prop_str = "，".join(props)
                    if subject_header:
                        res.append(f"- 【{subject}】(对应{subject_header})：{prop_str}。")
                    else:
                        # 针对左上角为空的情况，隐藏对应关系描述
                        res.append(f"- 【{subject}】：{prop_str}。")
                else:
                    if subject != "未知项目":
                        res.append(f"- 【{subject}】")

        return "\n\n" + "\n".join(res) + "\n\n"


class MarkdownSplitter:

    @classmethod
    def log(cls):
        return get_contextual_frame_logger(cls)

    @classmethod
    def split_by_headings_ks(cls, md_content: str, file_title: str) -> List[dict]:
        """
    根据MD的标题（1-6）级标题进行切分
    Args:
        md_content: md内容
        file_title: 文档名字

    Returns:
    Tuple[List[dict], bool]
        List[dict]:sections
        bool: md文档是否有标题

         {
        "title": "# 第一章",
        "body": "正文内容...",
        "file_title": "万用表",
        "parent_title": "# 第一章"  父标题会更新
        }

        """
        cls.log().info("根据标题进行切分...")
        # 1. 定义变量
        in_fence = False
        body_lines = []
        sections = []
        current_level = 0
        current_title = ""
        hierarchy = [""] * 7  # 7个长度 但是第一个（0）不用 =

        # 2. 定义正则表达式(group1:标题的语法符号#【最少1个# 最多6个#】)
        heading_re = re.compile(r"^\s*(#{1,6})\s+(.+)")

        # 3. 切分
        content_lines = md_content.split("\n")

        def _flush():
            """
             封装section对象
            Returns:
            """

            body = "\n".join(body_lines)
            if current_title or body:
                parent_title = ""
                for i in range(current_level - 1, 0, -1):
                    if hierarchy[i]:
                        parent_title = hierarchy[i]
                        break

                if not parent_title:
                    parent_title = current_title if current_title else file_title

                return sections.append({
                    "title": current_title if current_title else file_title,
                    "body": body,
                    "file_title": file_title,
                    "parent_title": parent_title
                })

        for content_line in content_lines:
            # 3.1 判断是否存在代码块围栏
            if content_line.strip().startswith("```") or content_line.strip().startswith("~~~"):
                in_fence = not in_fence

            match = heading_re.match(content_line) if not in_fence else None  # None:假的值

            if match:
                _flush()

                level = len(match.group(1))  # 当前标题的级别
                current_level = level  # 当前标题的级别
                current_title = content_line
                hierarchy[level] = current_title  # 当前标题的名字

                for i in range(level + 1, 7):  # 清空
                    hierarchy[i] = ""

                body_lines = []
            else:
                # 除了标题行以外全都收集起来
                body_lines.append(content_line)

        _flush()

        return sections

    """
    Markdown 文档按标题切分工具类
    整合了代码围栏状态判断与严格的父子层级栈逻辑
    """

    @classmethod
    def split_by_headings(cls, md_content: str, file_title: str) -> List[Dict]:
        if not md_content:
            return []

        lines = md_content.split('\n')
        sections = []

        # 栈结构：记录标题的层级路径 [(level, title_str), ...]
        # 初始状态：栈里只有根节点（文件名，层级为0）
        stack = [(0, "")]

        # 当前正在处理的节点信息
        curr_title = ""
        curr_body = []
        curr_parent_title = ""

        # 状态标志：判断当前是否处于代码块围栏内部
        in_code_block = False

        # 正则：匹配 1-6 级标题
        heading_pattern = re.compile(r'^(#{1,6})\s+(.*)')

        def save_section():
            if curr_title or curr_body:
                default_parent_title = ""
                if not curr_parent_title:
                    default_parent_title = curr_title if curr_title else file_title
                """内部闭包函数：将当前累积的段落保存为字典并加入结果集"""
                sections.append({
                    "title": curr_title if curr_title else file_title,
                    "body": "\n".join(curr_body).strip(),
                    "file_title": file_title,
                    "parent_title": curr_parent_title if curr_parent_title else default_parent_title
                })

        for line in lines:
            stripped_line = line.strip()

            # 1. 代码块围栏检测 (兼容 ```python, ```js, ``` 等各种写法)
            if stripped_line.startswith("```") or stripped_line.startswith("~~~"):
                in_code_block = not in_code_block  # 切换代码块状态

            match = heading_pattern.match(line) if not in_code_block else None

            # 2. 标题识别（只有在非代码块状态下才进行正则匹配）
            if match:
                # --- 核心步骤 A：保存“旧”标题 ---
                # 遇到新标题，意味着上一段内容正式结束，将其保存
                save_section()

                hashes, title_text = match.groups()
                new_level = len(hashes)
                new_title = f"{'#' * new_level} {title_text}"

                # --- 核心步骤 B：寻找当前新标题的父标题 ---
                # 复制一份栈来进行回溯判断（不直接修改原栈，防止影响后续逻辑）
                temp_stack = stack.copy()
                # 只要栈顶的层级 >= 当前新标题的层级，说明栈顶不可能是父级（是兄弟或子辈），必须弹出
                while len(temp_stack) > 1 and temp_stack[-1][0] >= new_level:
                    temp_stack.pop()
                # 此时栈顶的元素，就是当前新标题真正的父标题
                new_parent_title = temp_stack[-1][1]
                curr_parent_title = new_parent_title  # 记录下当前标题的父亲，留给下一次保存时用

                # --- 核心步骤 C：更新状态为“新”标题 ---
                stack.append((new_level, new_title))  # 将新标题压入栈，作为后续子标题的潜在父亲
                curr_title = new_title
                curr_body = []

            else:
                # 3. 添加当前标题下的 普通行或代码块内的行，正常累加到正文
                curr_body.append(line)

        # 循环结束后，处理文档中的最后一段
        save_section()

        return sections

    @classmethod
    def split_long_section(cls, section: Dict[str, Any], max_content_length: int) -> List[Dict[str, Any]]:
        """
        只要满足条件的才会切（当前section的内容达到了max_content_length）
        Args:
            section:
            max_content_length:

        Returns:

        """

        cls.log().info("MarkdownSplitter#split_long_section:进行长内容的切分")

        # 1. 获取section对象属性
        title = section.get('title')  # 不可能空
        body = section.get('body')  # 有可能是空
        file_title = section.get('file_title')  # 不可能是空
        parent_title = section.get('parent_title')  # 不可能是空

        # 2. 判断表格
        if "<table>" in body:
            cls.log().info("检测到了表格数据...")
            body = MarkdownTableLinearizer.process(body)
            section['body'] = body

        # 3. 对标题做校验(感觉)
        TITLE_MAX_LENGTH = 50
        if len(title) > TITLE_MAX_LENGTH:
            cls.log().warning(f"检测文件{file_title}对应的{title}长度过长...")
            title = title[:50]

        # 4. 拼接title前缀
        title_prefix = f"{title}\n\n"

        # 5. 计算总长度(len(title_prefix)+len(body))
        total_length = len(title_prefix) + len(body)

        # 6. 判断小于或者刚好满足阈值（section内容比较短）
        if total_length <= max_content_length:
            return [section]

        # 7.计算body可用的长度
        body_length = max_content_length - len(title_prefix)

        if body_length <= 0:
            return [section]

        # 8. 切分   # 7.1 对谁切【body】 # 7.2 用谁切[1)手写 2)langchain提供的切分器:TextSpliter/TokenSpliter/LengthSpliter/）:chunkoverlap:块与块之间的重叠/:通用的递归切分器【"\n\n",'\n',' ',''[兜底：一个一个字符]】]
        # 8.1 定义递归的文档切分器对象
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=body_length,
                                                       chunk_overlap=0,
                                                       separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";",
                                                                   " ", ""],
                                                       keep_separator=False
                                                       )
        # 8.2 进行切割
        texts = text_splitter.split_text(body)

        # 8.3 判断【长度：0 ：场景：body没有：长度：1:场景：标题下面的内容很少】
        if len(texts) <= 1:
            return [section]

        sub_section = []
        for index, text in enumerate(texts):
            sub_section.append({
                "title": title + "-" + f"{index + 1}",
                "body": text,
                "file_title": file_title,
                "parent_title": parent_title,
                "part": f"{index + 1}"  # 标记序号
            })

        # 8.4 返回
        return sub_section

    @classmethod
    def merge_short_section(cls, current_sections: List[Dict[str, Any]], min_content_length: int, max_content_length: int) -> \
            List[Dict[str, Any]]:
        """
        贪心累加算法:

        两个局限性：
        1. 撑破最小的阈值：大一点不用管
        2. 孤儿小块：也不用管（大量都是小块）
        Args:
            current_sections: 当前需要合并的候选部分文档快
            min_content_length: 小于文档最小阈值的文档快, 需要进行合并
            max_content_length: 大于文档最大阈值的文档块, 不允许合并
        Returns:

        """
        cls.log().info("MarkdownSplitter#merge_short_section:进行短内容的合并")
        # 1. 定义变量
        current_section = current_sections[0]
        final_sections = []  # 最终的箱子
        next_sections = current_sections[1:]
        # 2. 遍历以及合并
        for index, next_section in enumerate(next_sections):
            # 同源
            same_parent = (current_section['parent_title'] == next_section['parent_title'])
            # 计算合并后的预估长度 (加上中间拼接的换行符长度)
            merged_length = len(current_section.get('body')) + len(next_section.get('body')) + 2

            if same_parent and len(
                    current_section.get('body')) < min_content_length and merged_length <= max_content_length:
                # body的合并(更新当前的section的body)
                current_section['body'] = (
                        current_section.get('body').rstrip() + "\n\n" + next_section.get('body').lstrip()
                )

                # 更新current_title  简单的能涵盖住合并进来的内容, 方便后续part处理, 以及title处理
                current_section['title'] = current_section['parent_title']
                current_section['part'] = 0
            else:
                #  将原来current_section进行封箱
                final_sections.append(current_section)
                #  更新next_section
                current_section = next_section

        # 最后一个人（封装起来）
        final_sections.append(current_section)

        # 4. 对所有section的part做处理 (为每一个父标题设置对应的part计数器)
        part_counter = {}
        result = []
        for final_section in final_sections:
            if "part" in final_section:
                # 获取section的父标题
                parent_title = final_section.get('parent_title')

                # 给计数器赋值
                part_counter[parent_title] = part_counter.get(parent_title, 0) + 1

                # 获取计数器的值
                new_part = part_counter[parent_title]

                final_section['part'] = new_part

                final_section['title'] = parent_title + f"- {new_part}"

            result.append(final_section)

        return result
