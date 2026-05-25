import os
import json
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_openai import ChatOpenAI

# ================= 配置区 =================
# 这里以 OpenAI 为例，如果你使用通义千问、Ollama 等，只需替换对应的 LLM 初始化代码
# os.environ["OPENAI_API_KEY"] = "你的API_KEY"  # 替换为你的真实 API Key
# os.environ["OPENAI_API_KEY"] = "sk-5a0a81401f0740ca963115bfca78c0cf"
# os.environ["OPENAI_API_BASE"] = "https://dashscope.aliyuncs.com/compatible-mode/v1"

os.environ["OPENAI_API_KEY"] = "sk-MsSfpw8paxxd3CLnsB2crHe5l5e8yY3u4t2OU3yVPnOAdFbR"
os.environ["OPENAI_API_BASE"] = "https://api.openai-proxy.org/v1"

CHUNKS = [
    "Chunk 1: RS-12数字万用表的电池后盖由两颗十字螺丝固定。",
    "Chunk 2: 拆卸本设备的十字螺丝时，必须使用带有绝缘手柄的金属十字螺丝刀。",
    "Chunk 3: 警告：使用任何金属工具接触仪表内部前，必须先断开测试表笔，否则有触电危险。"
]

# 待处理的文档文本（建议在实际生产中先做文本分块）
# SAMPLE_TEXT = """
# Marie Curie, born in 1867, was a physicist and chemist who conducted pioneering research on radioactivity.
# She was the first woman to win a Nobel Prize. Her husband, Pierre Curie, was a co-winner of her first Nobel Prize.
# She became a professor at the University of Paris in 1906.
# """
SAMPLE_TEXT = "\n".join(CHUNKS)



# ================= 步骤一：让 LLM 充当“架构师”提取候选 Schema =================
def extract_schema_from_text(text, llm):
    print("🔍 步骤一：正在分析文档，提取候选的实体与关系类型...")

    schema_prompt = PromptTemplate.from_template("""
你是一个知识图谱架构师。请阅读以下文档，分析并总结出文档中包含的：
1. 核心实体类型（例如：Person, Technology, Company 等）
2. 核心关系类型（例如：DEVELOPS, WORKS_FOR, LOCATED_IN 等）

请只输出实体类型和关系类型的名称列表，不要抽取具体的三元组。
输出格式要求为严格的 JSON（不要包含 markdown 符号）：
{{"entity_types": ["类型1", "类型2"], "relationship_types": ["关系1", "关系2"]}}

【待分析文档】
{text}
""")

    chain = schema_prompt | llm
    response = chain.invoke({"text": text})

    # 解析大模型返回的 JSON 字符串
    try:
        # 清洗可能存在的 markdown 代码块标记
        content = response.content.replace("```json", "").replace("```", "").strip()
        schema_data = json.loads(content)
        return schema_data.get("entity_types", []), schema_data.get("relationship_types", [])
    except Exception as e:
        print(f"⚠️ 解析 Schema 失败: {e}")
        print(f"原始返回内容: {response.content}")
        return [], []

# ================= 步骤二：使用提取的 Schema 约束抽取三元组 =================
def extract_triplets_with_schema(text, allowed_nodes, allowed_relationships, llm):
    print("\n🏗️ 步骤二：使用提取的 Schema 进行严格的三元组抽取...")
    print(f"约束实体类型: {allowed_nodes}")
    print(f"约束关系类型: {allowed_relationships}")

    # 初始化 LLMGraphTransformer，开启严格模式
    llm_transformer = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=allowed_nodes,
        allowed_relationships=allowed_relationships,
        strict_mode=True  # 强制过滤掉不符合约束的结果
    )

    # 将文本封装为 LangChain 的 Document 对象
    documents = [Document(page_content=text)]

    # 执行抽取
    graph_documents = llm_transformer.convert_to_graph_documents(documents)
    return graph_documents

# ================= 主程序运行 =================
if __name__ == "__main__":
    # 1. 初始化大模型（温度设为0以保证提取结果的稳定性）
    llm = ChatOpenAI(temperature=0, model_name="gpt-4o")

    # 2. 执行第一步：提取 Schema
    nodes, rels = extract_schema_from_text(SAMPLE_TEXT, llm)

    # 3. 执行第二步：约束抽取三元组
    if nodes and rels:
        final_graph_docs = extract_triplets_with_schema(SAMPLE_TEXT, nodes, rels, llm)

        # 4. 打印最终结果
        print("\n✅ 抽取成功！最终生成的知识图谱数据：")
        for doc in final_graph_docs:
            print("\n【提取的实体 (Nodes)】:")
            for node in doc.nodes:
                print(f"  - {node.id} (类型: {node.type})")

            print("\n【提取的关系 (Relationships)】:")
            for rel in doc.relationships:
                print(f"  - ({rel.source.id}) -[{rel.type}]-> ({rel.target.id})")
    else:
        print("\n❌ 未能提取出有效的实体或关系类型，流程终止。")