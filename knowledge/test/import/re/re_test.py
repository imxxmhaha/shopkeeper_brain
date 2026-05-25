import unittest

from knowledge.utils.re_md_utils import is_match_md_title, extract_image_info, is_match_image_info


# 导入你封装好的工具模块

class TestMdUtils(unittest.TestCase):

    # --- 测试标题匹配功能 (is_match_md_title) ---
    def test_is_match_md_title(self):
        # 1. 标准标题
        # self.assertTrue(is_match_md_title("这不是标题"))
        self.assertTrue(is_match_md_title("# 这是一级标题"))
        self.assertTrue(is_match_md_title("## 这是二级标题"))

        # 2. 带缩进的标题 (验证 \s* 是否生效)
        self.assertTrue(is_match_md_title("   ### 带有缩进的三级标题"))
        self.assertTrue(is_match_md_title("\t#### 带有Tab缩进的四级标题"))

        # 3. 多行文本中包含标题 (验证 re.MULTILINE 是否生效)
        multiline_text = "这是一段普通文字\n## 这是一个中间行的标题\n后面还有文字"
        self.assertTrue(is_match_md_title(multiline_text))

        # 4. 伪标题（#后面没有空格，不应匹配）
        self.assertFalse(is_match_md_title("#不空格的写法"))

        # 5. 没有标题的文本
        self.assertFalse(is_match_md_title("这是一段完全没有标题的普通文字。"))

        # 6. 空文本或 None
        self.assertFalse(is_match_md_title(""))
        self.assertFalse(is_match_md_title(None))

    # --- 测试图片信息提取功能 (extract_image_info & is_match_image_info) ---
    def test_extract_image_info(self):
        # 1. 包含描述、路径、提示的完整图片
        md_full = '![图片描述](images/aaa.jpg "提示内容")'
        result = extract_image_info(md_full, "aaa.jpg")
        self.assertEqual(result, ("图片描述", "aaa.jpg", "提示内容"))
        self.assertTrue(is_match_image_info(md_full, "aaa.jpg"))

        # 2. 没有提示内容的图片
        md_no_title = '![纯图片](./bbb.png)'
        result = extract_image_info(md_no_title, "bbb.png")
        self.assertEqual(result, ("纯图片", "bbb.png", None))

        # 3. 带有查询参数的图片链接
        md_with_query = '![带参数](https://example.com/ccc.jpg?v=123 "网络图")'
        result = extract_image_info(md_with_query, "ccc.jpg")
        self.assertEqual(result, ("带参数", "ccc.jpg", "网络图"))

        # 4. 文本中不存在该图片
        result = extract_image_info("这里没有任何图片", "ddd.jpg")
        self.assertEqual(result, (None, None, None))
        self.assertFalse(is_match_image_info("这里没有任何图片", "ddd.jpg"))




if __name__ == '__main__':
    unittest.main()