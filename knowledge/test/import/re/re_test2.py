import re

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

# 假设这是你的原始 Markdown 内容
md_content = """
# 这是一个测试文档
这是一张测试图片：![](./images/photo.jpg)
这是另一张图片：![旧描述](assets/test.png)
"""

# 模拟你的两个字典数据
uploaded_urls = {
    "photo.jpg": "http://minio-server/bucket/photo_xxx.jpg",
    "test.png": "http://minio-server/bucket/test_yyy.png"
}
image_summaries = {
    "photo.jpg": "这是一张风景照片的AI摘要",
    "test.png": "这是一个测试流程图的摘要"
}

# 执行替换
result = replace_md_images(md_content, uploaded_urls, image_summaries)
print(result)