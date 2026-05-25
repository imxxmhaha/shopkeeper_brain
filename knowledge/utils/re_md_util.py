import re

def is_image_line(line: str) -> bool:
    """判断一行文本是否为 Markdown 图片格式"""
    # 预编译正则可以提升性能（如果在类外部预编译更好）
    return bool(re.match(r"^!\[.*?\]\(.*?\)$", line.strip()))

def is_match_md_title(md_content: str) -> bool:
    """
    判断 Markdown 文本中是否包含标题（支持带缩进的标题）。
    """
    # 1. 快速失败：如果缺少必要参数，直接返回 False
    if not md_content:
        return False

    # 2. 优化正则判断
    # ^\s*      -> 允许行首有 0 个或多个空格（兼容缩进的标题）
    # #{1,6}    -> 匹配 1 到 6 个 # 号
    # \s+       -> # 号后面必须紧跟至少一个空格（符合标准 Markdown 语法）
    # re.MULTILINE -> 让 ^ 能够匹配每一行的开头，而不仅仅是整个文本的开头
    return bool(re.search(r"^\s*#{1,6}\s+", md_content, re.MULTILINE))

def is_match_image_info(md_content: str, image_filename: str) -> bool:
    """
    判断 Markdown 文本中是否包含指定文件名的图片。
    """
    # 1. 快速失败：如果缺少必要参数，直接返回 False
    if not md_content or not image_filename:
        return False

    # 2. 转义文件名，防止特殊字符影响正则匹配
    escaped_filename = re.escape(image_filename)

    # 3. 构建正则表达式
    # 逻辑拆解：
    # !\[([^\[\]]*)\]         -> 匹配 ![图片描述]
    # \([^()]*?                -> 匹配 (路径前缀 (非贪婪)
    # ({escaped_filename})     -> 精准匹配指定的文件名
    # [^()\"\'\s]*             -> 匹配文件名后的后缀（如查询参数 ?t=123）
    # (?:\s+[\"\']([^\"\']*)[\"\'])? -> 匹配可选的提示内容 "title"
    # \)                       -> 匹配结尾的右括号 )
    pattern = rf'!\[([^\[\]]*)\]\([^()]*?({escaped_filename})[^()\"\'\s]*(?:\s+[\"\']([^\"\']*)[\"\'])?\)'

    # 4. 优化返回逻辑：re.search 找不到会返回 None，直接强转为 bool 即可
    return bool(re.search(pattern, md_content))

def extract_image_info(md_content: str, image_filename: str):
    """
    从 Markdown 文本中精准提取指定文件名的图片信息。

    参数:
        md_content (str): Markdown 文本内容
        image_filename (str): 需要匹配的图片文件名 (例如: "aaa.jpg")

    返回:
        tuple: (alt_text, img_name, title_text)
               如果未匹配到目标图片，则返回 (None, None, None)
    """
    if not md_content or not image_filename:
        return (None, None, None)

    # 转义文件名，防止特殊字符（如 . 或 -）影响正则匹配
    escaped_filename = re.escape(image_filename)

    # 构建正则表达式：
    # 1. ([^\[\]]*)            -> 捕获组1：图片描述 (alt)
    # 2. [^()]*?               -> 非贪婪匹配路径前缀（如 images/）
    # 3. ({escaped_filename})  -> 捕获组2：精准匹配并捕获指定的文件名
    # 4. [^()\"\'\s]*          -> 匹配文件名后的后缀（如查询参数 ?t=123）
    # 5. (?:\s+[\"\']([^\"\']*)[\"\'])? -> 捕获组3：可选的提示内容 (title)
    pattern = rf'!\[([^\[\]]*)\]\([^()]*?({escaped_filename})[^()\"\'\s]*(?:\s+[\"\']([^\"\']*)[\"\'])?\)'

    match = re.search(pattern, md_content)

    if match:
        alt_text = match.group(1)
        img_name = match.group(2)
        title_text = match.group(3)
        return (alt_text, img_name, title_text)

    return (None, None, None)


def replace_md_images(md_content, uploaded_urls, image_summaries):
    """
    替换 Markdown 内容中的图片链接和 alt 摘要信息
    """
    def replace_match(match):
        # match.group(1) 是原始的 alt 文本（可能为空）
        # match.group(2) 是原始的图片路径（例如 ./images/photo.jpg）
        original_alt = match.group(1)
        original_path = match.group(2)

        # 从路径中提取纯文件名（兼容 Windows 和 Linux 路径分隔符）
        # 例如从 ./images/photo.jpg 或 D:\images\photo.jpg 中提取 photo.jpg
        file_name = original_path.replace('\\', '/').split('/')[-1]

        # 获取新的 MinIO 地址，如果没找到则保留原路径
        new_url = uploaded_urls.get(file_name, original_path)
        # 获取摘要信息作为新的 alt 文本，如果没找到则保留原 alt 或留空
        new_alt = image_summaries.get(file_name, original_alt)

        # 返回替换后的完整 Markdown 图片语法
        return f"![{new_alt}]({new_url})"

    # 正则表达式匹配 Markdown 图片语法：![任意字符](任意字符)
    # 使用非贪婪匹配 (.*?) 确保能正确匹配多个图片
    pattern = r'!\[(.*?)\]\((.*?)\)'
    new_content = re.sub(pattern, replace_match, md_content)

    return new_content