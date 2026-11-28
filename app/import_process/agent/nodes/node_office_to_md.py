import subprocess
import sys
from pathlib import Path

from app.conf.office_parse_config import office_parse_config
from app.core.logger import logger
from app.import_process.agent.state import ImportGraphState
from app.utils.office_probe import NEW_FORMAT_EXTS, probe_office_file
from app.utils.task_utils import add_done_task, add_running_task

"""
node_office_to_md

Office 文档解析节点（docx/pptx/xlsx/doc/ppt/xls）：
    step_1_valid_office_path    路径与类型校验
    step_2_probe_office         复杂度探针，决定解析路由
    step_3_convert_markitdown   简单文档：MarkItDown 直转 Markdown（快路径）
    step_4_convert_libreoffice  复杂/旧格式：LibreOffice 转 PDF，复用 MinerU 重解析链路

路由设计（对应 docs/7_多轮对话上下文管理设计方案.md 同期的解析路由方案）：
    - 简单文档（复杂度分数低于阈值）走 MarkItDown 快路径，毫秒级、零模型；
    - 复杂文档（合并单元格/公式/图表/文本框多）走 LibreOffice 转 PDF -> node_pdf_to_md；
    - 旧格式(.doc/.ppt/.xls) MarkItDown 无法直读，直接走重路径；
    - LibreOffice 不可用时，新格式降级 MarkItDown 直读（保可用性），旧格式直接报错。
"""


def step_1_valid_office_path(state) -> tuple:
    """
    校验 Office 文件路径与类型。
        office_path 失效直接异常处理
        local_dir 没有，给与默认值
    :param state: 导入流程状态
    """
    office_path = state.get("office_path")
    local_dir = state.get("local_dir")

    if not office_path:
        raise ValueError("【step_1_valid_office_path】office_path 为空，无法解析")

    office_path_obj = Path(office_path)
    if not office_path_obj.exists():
        raise FileNotFoundError(f"【step_1_valid_office_path】文件不存在：{office_path}")

    if not local_dir:
        local_dir = "output"

    local_dir_obj = Path(local_dir)
    if not local_dir_obj.exists():
        local_dir_obj.mkdir(parents=True, exist_ok=True)

    return office_path_obj, local_dir_obj


def step_2_probe_office(office_path_obj: Path) -> dict:
    """
    复杂度探针：统计结构信号并给出路由判定。
    :param office_path_obj: Office 文件路径对象
    :return: 探测结果 {ext, signals, score, is_complex, backend_hint}
    """
    probe = probe_office_file(str(office_path_obj), office_parse_config.complexity_threshold)
    logger.info(
        f"【step_2_probe_office】探测完成：ext={probe['ext']}, score={probe['score']}, "
        f"is_complex={probe['is_complex']}, signals={probe['signals']}"
    )
    return probe


def _get_markitdown_client():
    """获取 MarkItDown 客户端单例，避免重复初始化。"""
    global _markitdown_client
    if _markitdown_client is None:
        from markitdown import MarkItDown

        _markitdown_client = MarkItDown()
    return _markitdown_client


_markitdown_client = None


def step_3_convert_markitdown(office_path_obj: Path, local_dir_obj: Path) -> tuple:
    """
    MarkItDown 快路径：直转 Markdown 并落盘。
    :param office_path_obj: Office 文件路径对象
    :param local_dir_obj: 输出目录对象
    :return: (md_path 字符串, md_content 文本)
    """
    result = _get_markitdown_client().convert(str(office_path_obj))
    md_content = result.text_content or ""
    if not md_content.strip():
        raise RuntimeError("【step_3_convert_markitdown】MarkItDown 转换结果为空")

    md_path = local_dir_obj / f"{office_path_obj.stem}.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    logger.info(f"【step_3_convert_markitdown】转换成功，md 路径：{md_path}")
    return str(md_path), md_content


def step_4_convert_libreoffice(office_path_obj: Path, local_dir_obj: Path) -> str:
    """
    重路径：LibreOffice headless 转 PDF，交给 node_pdf_to_md（MinerU）处理。
    :param office_path_obj: Office 文件路径对象
    :param local_dir_obj: 输出目录对象
    :return: 转换后的 PDF 路径字符串
    """
    cmd = [
        office_parse_config.soffice_path,
        "--headless",
        "--convert-to", "pdf",
        "--outdir", str(local_dir_obj),
        str(office_path_obj),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    pdf_path = local_dir_obj / f"{office_path_obj.stem}.pdf"
    if result.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(
            f"【step_4_convert_libreoffice】LibreOffice 转 PDF 失败，"
            f"returncode={result.returncode}, stderr={result.stderr[:500]}"
        )
    logger.info(f"【step_4_convert_libreoffice】转换成功，pdf 路径：{pdf_path}")
    return str(pdf_path)


def node_office_to_md(state: ImportGraphState) -> ImportGraphState:
    """
    节点: Office 转 Markdown (node_office_to_md)
    为什么叫这个名字: 将 Office 文档解析为 Markdown，作为导入链路的统一中间格式。

    1. 进入的日志和任务状态的配置
    2. 参数校验（office_path 存在性、local_dir 默认值）
    3. 复杂度探针，结果写入 state["office_probe"]
    4. 路由：
        简单文档 -> MarkItDown 直转 -> md_path/md_content
        复杂/旧格式 -> LibreOffice 转 PDF -> pdf_path（后续走 node_pdf_to_md）
        重路径失败且配置允许时，新格式降级 MarkItDown
    5. 结束的日志和任务状态的配置
    """

    # 1.节点入口处打印日志以及前端埋点
    func_name = sys._getframe().f_code.co_name
    logger.info(f"【{func_name}】节点开始执行，")
    add_running_task(state["task_id"], func_name)
    try:
        if not office_parse_config.enabled:
            raise RuntimeError("【node_office_to_md】Office 解析路径未启用(OFFICE_PARSE_ENABLED=false)")

        # 2.参数校验
        office_path_obj, local_dir_obj = step_1_valid_office_path(state)

        # 3.复杂度探针
        probe = step_2_probe_office(office_path_obj)
        state["office_probe"] = probe

        # 4.路由与转换
        if not probe["is_complex"]:
            # 快路径
            md_path, md_content = step_3_convert_markitdown(office_path_obj, local_dir_obj)
            state["md_path"] = md_path
            state["md_content"] = md_content
            state["parse_backend"] = "markitdown"
        else:
            # 重路径：转 PDF 后复用 MinerU 链路
            try:
                pdf_path = step_4_convert_libreoffice(office_path_obj, local_dir_obj)
                state["pdf_path"] = pdf_path
                state["is_pdf_read_enabled"] = True
                state["parse_backend"] = "libreoffice+mineru"
            except Exception as convert_error:
                # 旧格式 MarkItDown 无法直读，必须失败；新格式按配置降级
                if office_path_obj.suffix.lower() not in NEW_FORMAT_EXTS or not office_parse_config.fallback_to_markitdown:
                    raise
                logger.warning(
                    f"【{func_name}】LibreOffice 转换失败({convert_error})，新格式降级 MarkItDown 直读"
                )
                md_path, md_content = step_3_convert_markitdown(office_path_obj, local_dir_obj)
                state["md_path"] = md_path
                state["md_content"] = md_content
                state["parse_backend"] = "markitdown_fallback"

        logger.info(f"【{func_name}】解析路由结果：parse_backend={state['parse_backend']}")

    except Exception as e:
        logger.error(f"【{func_name}】节点 Office 解析处理异常，异常信息为:{e}")
        raise
    finally:
        # 5.节点处理完成后，打印日志以及前端埋点
        logger.info(f"【{func_name}】节点执行结束，")
        add_done_task(state["task_id"], func_name)
    return state


if __name__ == "__main__":
    # 单元测试：构造一个简单 docx + 一个复杂 xlsx，验证探针与全流程
    import tempfile

    from app.import_process.agent.state import create_default_state

    logger.info("===== 开始 node_office_to_md 节点单元测试 =====")

    with tempfile.TemporaryDirectory() as tmp_dir:
        # 1.构造简单 docx（只有标题和正文段落 -> 应走 markitdown）
        from docx import Document

        simple_doc = Document()
        simple_doc.add_heading("测试文档标题", level=1)
        simple_doc.add_paragraph("这是一段用于测试的正文内容，包含足够长的文字以通过空内容校验。")
        simple_doc_path = Path(tmp_dir) / "simple_test.docx"
        simple_doc.save(str(simple_doc_path))

        state = create_default_state(
            task_id="test_office_to_md_task_001",
            office_path=str(simple_doc_path),
            local_dir=tmp_dir,
        )
        node_office_to_md(state)
        assert state["parse_backend"] == "markitdown", f"期望 markitdown，实际 {state['parse_backend']}"
        assert "测试文档标题" in state["md_content"], "md_content 应包含文档标题"

        # 2.构造复杂 xlsx（合并单元格 + 公式 -> 应判复杂）
        from openpyxl import Workbook

        wb = Workbook()
        ws = wb.active
        ws.title = "价格表"
        ws["A1"] = "品名"
        ws["B1"] = "价格"
        for row in range(2, 60):
            ws[f"A{row}"] = f"物料{row}"
            ws[f"B{row}"] = f"=A{row}*2"
        ws.merge_cells("C1:D1")
        ws["C1"] = "备注"
        complex_xlsx_path = Path(tmp_dir) / "complex_test.xlsx"
        wb.save(str(complex_xlsx_path))

        state = create_default_state(
            task_id="test_office_to_md_task_002",
            office_path=str(complex_xlsx_path),
            local_dir=tmp_dir,
        )
        node_office_to_md(state)
        assert state["office_probe"]["is_complex"], "含公式与合并单元格的 xlsx 应判复杂"

        # 3.探测结果快照（使用与节点一致的配置阈值）
        from app.conf.office_parse_config import office_parse_config

        print("docx probe:", probe_office_file(str(simple_doc_path), office_parse_config.complexity_threshold))
        print("xlsx probe:", probe_office_file(str(complex_xlsx_path), office_parse_config.complexity_threshold))

    logger.info("===== 结束 node_office_to_md 节点单元测试 =====")
