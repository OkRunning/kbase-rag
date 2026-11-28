"""文档导入 LangGraph 工作流定义。"""

# 加载环境变量：从 .env 文件读取配置（如Milvus地址、KG服务地址、BGE模型路径等）
from dotenv import load_dotenv
# 导入LangGraph核心依赖：StateGraph(状态图)、START/END(内置起始/结束节点常量)
from langgraph.graph import StateGraph, END, START

from app.core.logger import logger
# 导入自定义状态类：统一管理工作流全程的所有数据（各节点共享/修改）
from app.import_process.agent.state import ImportGraphState, create_default_state
# 导入所有自定义业务节点：每个节点对应知识库导入的一个具体步骤
from app.import_process.agent.nodes.node_entry import node_entry  # 入口节点：初始化参数、校验输入
from app.import_process.agent.nodes.node_document_version_prepare import node_document_version_prepare  # 版本准备：创建pending版本并判断是否跳过
from app.import_process.agent.nodes.node_pdf_to_md import node_pdf_to_md  # PDF转MD：解析PDF文件为markdown格式
from app.import_process.agent.nodes.node_office_to_md import node_office_to_md  # Office转MD：探针路由 + MarkItDown/LibreOffice解析
from app.import_process.agent.nodes.node_md_img import node_md_img  # MD图片处理：提取/下载markdown中的图片、修复图片路径
from app.import_process.agent.nodes.node_document_split import node_document_split  # 文档分块：将长文档切分为符合模型要求的小片段
from app.import_process.agent.nodes.node_item_name_recognition import \
    node_item_name_recognition  # 项目名识别：从分块中提取核心项目名称（业务定制化）
from app.import_process.agent.nodes.node_chunk_diff import node_chunk_diff  # Chunk级增量对比：识别复用/变更/删除切片
from app.import_process.agent.nodes.node_bge_embedding import node_bge_embedding  # BGE向量化：将文本分块转换为向量表示（适配Milvus向量库）
from app.import_process.agent.nodes.node_import_milvus import node_import_milvus  # 导入Milvus：将向量数据写入Milvus向量数据库
from app.import_process.agent.nodes.node_document_version_activate import node_document_version_activate  # 版本激活：切换active指针
from app.core.observability import compile_graph, observe_node


# 初始化环境变量：必须在配置读取前执行，确保后续节点能获取到环境变量中的配置信息
load_dotenv()


workflow = StateGraph(ImportGraphState)
# 在注册节点时统一包裹 observe_node，保留业务节点纯粹性并集中记录链路/指标。
workflow.add_node("node_entry", observe_node("import", "node_entry", node_entry))
workflow.add_node("node_document_version_prepare", observe_node("import", "node_document_version_prepare", node_document_version_prepare))
workflow.add_node("node_pdf_to_md", observe_node("import", "node_pdf_to_md", node_pdf_to_md))
workflow.add_node("node_office_to_md", observe_node("import", "node_office_to_md", node_office_to_md))
workflow.add_node("node_md_img", observe_node("import", "node_md_img", node_md_img))
workflow.add_node("node_item_name_recognition", observe_node("import", "node_item_name_recognition", node_item_name_recognition))
workflow.add_node("node_document_split", observe_node("import", "node_document_split", node_document_split))
workflow.add_node("node_chunk_diff", observe_node("import", "node_chunk_diff", node_chunk_diff))
workflow.add_node("node_bge_embedding", observe_node("import", "node_bge_embedding", node_bge_embedding))
workflow.add_node("node_import_milvus", observe_node("import", "node_import_milvus", node_import_milvus))
workflow.add_node("node_document_version_activate", observe_node("import", "node_document_version_activate", node_document_version_activate))

workflow.set_entry_point("node_entry")


def route_after_entry(state: ImportGraphState) -> str:
    """根据输入文件类型决定导入工作流分支。

    Args:
        state: 导入 LangGraph State。

    Returns:
        下一个分支名称或 END。
    """
    if state["is_md_read_enabled"] or state["is_pdf_read_enabled"] or state["is_office_read_enabled"]:
        return "version_prepare"
    return END


workflow.add_conditional_edges("node_entry", route_after_entry, {
    "version_prepare": "node_document_version_prepare",
    END: END,
})


def route_after_version_prepare(state: ImportGraphState) -> str:
    """根据版本准备结果决定是否继续导入。

    Args:
        state: 导入 LangGraph State。

    Returns:
        后续节点名称或 END。
    """
    if state.get("import_action") == "noop":
        return END
    if state["is_md_read_enabled"]:
        return "md_deal"
    if state["is_pdf_read_enabled"]:
        return "pdf_deal"
    if state["is_office_read_enabled"]:
        return "office_deal"
    return END


workflow.add_conditional_edges("node_document_version_prepare", route_after_version_prepare, {
    "md_deal": "node_md_img",
    "pdf_deal": "node_pdf_to_md",
    "office_deal": "node_office_to_md",
    END: END,
})


def route_after_office(state: ImportGraphState) -> str:
    """根据 Office 解析结果决定后续链路。

    Args:
        state: 导入 LangGraph State。

    Returns:
        下一个节点名称。
    """
    # 复杂文档经 LibreOffice 转 PDF，复用 MinerU 链路
    if state["is_pdf_read_enabled"] and not state["md_content"]:
        return "pdf_deal"
    # 简单文档已由 MarkItDown 产出 md，直接进入图片处理
    return "md_deal"


workflow.add_conditional_edges("node_office_to_md", route_after_office, {
    "pdf_deal": "node_pdf_to_md",
    "md_deal": "node_md_img",
})

workflow.add_edge("node_pdf_to_md", "node_md_img")
workflow.add_edge("node_md_img", "node_document_split")
workflow.add_edge("node_document_split", "node_item_name_recognition")
workflow.add_edge("node_item_name_recognition", "node_chunk_diff")
workflow.add_edge("node_chunk_diff", "node_bge_embedding")
workflow.add_edge("node_bge_embedding", "node_import_milvus")
workflow.add_edge("node_import_milvus", "node_document_version_activate")
workflow.set_finish_point("node_document_version_activate")

kb_import_app = compile_graph("import", workflow)
