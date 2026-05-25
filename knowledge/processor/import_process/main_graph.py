import time

from langgraph.constants import END
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph

from knowledge.processor.import_process.node.bge_embedding_chunks_node import BgeEmbeddingChunksNode
from knowledge.processor.import_process.node.document_split_node import DocumentSpliterNode
from knowledge.processor.import_process.node.entry_node import EntryNode
from knowledge.processor.import_process.node.import_milvus_node import ImportMilvusNode
from knowledge.processor.import_process.node.item_name_recognition_node import ItemNameRecognitionNode
from knowledge.processor.import_process.node.kg_graph_node import KnowLedgeGraphNode
from knowledge.processor.import_process.node.md_img_node import MarkDownImageNode
from knowledge.processor.import_process.node.pdf_to_md_node import PdfToMdNode
from knowledge.processor.import_process.state import ImportGraphState


def import_router(state: ImportGraphState) -> any:
    if state.get("is_md_read_enabled"):
        return False

    if state.get("is_pdf_read_enabled"):
        return True

    return None


def obtain_import_graph() -> CompiledStateGraph:
    """
        定义导入业务的graph状态拓扑图 (langgraph构建流水线)
    Returns:
        CompiledStateGraph
    """

    # 1. 定义状态图
    graph = StateGraph(ImportGraphState)  # type:ignore

    # 2. 定义节点(入口、结束节点、自己需要添加的)
    # 2.1 入口节点
    graph.set_entry_point("entry_node")

    # 2.2 添加剩下的节点
    nodes = {
        "entry_node": EntryNode(),
        "pdf_to_md_node": PdfToMdNode(),
        "md_image_node": MarkDownImageNode(),
        "document_split_node": DocumentSpliterNode(),
        "item_name_recognition_node": ItemNameRecognitionNode(),
        "beg_embedding_chunks_node": BgeEmbeddingChunksNode(),
        "import_milvus_node": ImportMilvusNode(),
        "kg_node": KnowLedgeGraphNode()
    }

    for name, node in nodes.items():
        graph.add_node(name, node)

    # 3. 定义边(顺序边、条件边)
    # 3.1 条件边
    # source: 路由开始节点
    # path:   路由函数
    # path_map: 路由函数的返回值所对应的节点
    graph.add_conditional_edges("entry_node", import_router,
                                path_map={True: "pdf_to_md_node", False: "md_image_node", None: END})
    graph.add_edge("pdf_to_md_node", "md_image_node")
    graph.add_edge("md_image_node", "document_split_node")
    graph.add_edge("document_split_node", "item_name_recognition_node")
    graph.add_edge("item_name_recognition_node", "beg_embedding_chunks_node")
    graph.add_edge("beg_embedding_chunks_node", "import_milvus_node")
    graph.add_edge("import_milvus_node", "kg_node")
    graph.add_edge("kg_node", END)

    # 4. 编译(编排)
    return graph.compile()


kb_import__graph_app = obtain_import_graph()

if __name__ == '__main__':
    # setup_logging()
    # 构建state状态
    init_state = {
        "file_dir": r"D:\ws\py_ws\20260316\project\01\shopkeeper_brain\docs",
        "import_file_path": r"D:\ws\py_ws\20260316\project\01\shopkeeper_brain\knowledge\processor\import_process\import_temp_dir\万用表的使用.pdf"
        # "import_file_path": r"D:\ws\py_ws\20260316\project\01\shopkeeper_brain\knowledge\processor\import_process\import_temp_dir\01-RAG-搭建企业私有&个人知识库.md"
    }
    # default_state = create_default_state(**init_state)
    graph = obtain_import_graph()
    final_state = {}
    start_time = time.time()
    # 调用stream(流式获取每一个节点的处理情况 : event事件[节点名字:节点处理后的状态])
    for event in graph.stream(init_state):
        # print(event)
        for node_name, node_state in event.items():
            # print(f"{node_name}:{node_state}")
            final_state = node_state

    graph.get_graph().print_ascii()
    print(final_state)

    end_time = time.time()
    print(f"总耗时:{end_time - start_time}")
