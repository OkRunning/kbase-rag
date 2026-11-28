"""Office 文档复杂度探测模块。

设计目标：
    在导入管道中，用毫秒级"探针"预扫描 Office 文件的结构特征，
    量化复杂度分数（complexity score），决定解析路由：
        简单文档 -> MarkItDown 快路径（直转 Markdown，零 GPU 零模型）
        复杂/旧格式文档 -> LibreOffice 转 PDF -> 复用 MinerU 重解析链路

判"复杂"的依据是 MarkItDown 已知会丢失的结构特征：
    合并单元格 / 嵌套表格、OMML 公式、图表(SmartArt/chart)、
    文本框悬浮内容、高密度内嵌图片、假标题(加粗正文冒充标题)、超深标题层级。

说明：
    - Excel 的合并单元格、公式列、多 sheet 是重灾区，探测时单独计分；
    - .doc/.ppt/.xls 旧格式 MarkItDown 无法直读，直接判复杂走重路径。
"""

from pathlib import Path

# MarkItDown 可直读的新格式
NEW_FORMAT_EXTS = {".docx", ".pptx", ".xlsx"}
# 需要先经 LibreOffice 转换的旧格式
OLD_FORMAT_EXTS = {".doc", ".ppt", ".xls"}
# 支持路由的 Office 文件类型全集
SUPPORTED_OFFICE_EXTS = NEW_FORMAT_EXTS | OLD_FORMAT_EXTS

# OMML 数学公式的命名空间（Word 公式）
MATH_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
# DrawingML 图表命名空间（Word/PPT 内嵌图表）
CHART_NS = "http://schemas.openxmlformats.org/drawingml/2006/chart"
# Word 文本框内容节点命名空间
WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
# SmartArt 图表数据 URI（作为 graphicData 的 uri 属性值出现，可用字符串匹配）
SMARTART_URI = "http://schemas.openxmlformats.org/drawingml/2006/diagram"

# 信号规格：(常规上限 cap, 超出后的复杂度权重 weight)
# 计分规则：count <= cap 计 0 分；超出部分快速加分（每超出 3 个达到满权重），单个信号封顶 2 倍权重。
_DOCX_SPEC = {
    # 表格：常规文档允许 2 个以内规则表格
    "tables": (2, 1.5),
    # 含合并单元格的表格数：MarkItDown flatten 后行列必然错位，重罚
    "merged_cell_tables": (0, 3.0),
    # OMML 公式：转出乱码或丢失
    "math_omml": (0, 2.0),
    # 内嵌图表
    "charts": (0, 2.0),
    # 文本框悬浮内容：直转常漏掉非正文流内容
    "textboxes": (0, 1.5),
    # 内嵌图片：常规文档 3 张以内
    "inline_images": (3, 1.0),
    # 4 级及更深标题
    "deep_headings": (0, 0.5),
    # 假标题（加粗正文冒充标题）：影响后续按标题切分
    "fake_headings": (10, 0.5),
}

_PPTX_SPEC = {
    "slides": (30, 0.5),
    "tables": (1, 1.5),
    "charts": (0, 2.0),
    "pictures": (10, 0.5),
    "smartart": (0, 2.0),
}

_XLSX_SPEC = {
    "sheets": (3, 0.5),
    # 合并单元格：数据表 flatten 后语义损坏，重罚
    "merged_cells": (0, 2.5),
    # 公式单元格：说明表内有计算逻辑，直转只留"值"丢逻辑
    "formulas": (20, 2.0),
}

# Excel 公式探测的单 sheet 扫描上限，避免大表拖慢探针
_XLSX_SCAN_MAX_ROWS = 500
_XLSX_SCAN_MAX_COLS = 30
_XLSX_SCAN_MAX_SHEETS = 10


def _ramp(count: int, cap: int, weight: float) -> float:
    """按信号计分：超出上限后快速加分，单个信号封顶 2 倍权重。"""
    if count <= cap:
        return 0.0
    return weight * min(2.0, (count - cap) / 3 + 0.5)


def _score(signals: dict, spec: dict, threshold: float) -> dict:
    """按规格对信号集合计分，返回分数与是否复杂。"""
    score = 0.0
    for name, count in signals.items():
        cap, weight = spec.get(name, (0, 0.0))
        score += _ramp(count, cap, weight)
    is_complex = score >= threshold
    return {"score": round(score, 2), "is_complex": is_complex}


def probe_docx(path: Path) -> dict:
    """探测 Word (.docx) 文档的结构复杂度信号。"""
    from docx import Document

    doc = Document(str(path))
    body = doc.element.body

    # 1.统计含合并单元格的表格：合并单元格共享同一个 tc 节点
    merged_cell_tables = 0
    for table in doc.tables:
        has_merge = False
        for row in table.rows:
            tc_ids = {id(cell._tc) for cell in row.cells}
            if len(tc_ids) < len(row.cells):
                has_merge = True
                break
        if has_merge:
            merged_cell_tables += 1

    # 2.统计标题层级与假标题
    deep_headings = 0
    fake_headings = 0
    for paragraph in doc.paragraphs:
        style_name = (paragraph.style.name or "").lower()
        if style_name.startswith("heading"):
            try:
                level = int(style_name.replace("heading", "").strip())
            except ValueError:
                level = 1
            if level >= 4:
                deep_headings += 1
        else:
            # 假标题：加粗且较长但非标题样式的段落
            text = paragraph.text.strip()
            if len(text) >= 2 and paragraph.runs and all(run.bold for run in paragraph.runs):
                fake_headings += 1

    signals = {
        "tables": len(doc.tables),
        "merged_cell_tables": merged_cell_tables,
        # 3.OMML 公式 / 内嵌图表 / 文本框：直接按命名空间查找节点
        "math_omml": len(body.findall(f".//{{{MATH_NS}}}oMath")),
        "charts": len(body.findall(f".//{{{CHART_NS}}}chart")),
        "textboxes": len(body.findall(f".//{{{WORD_NS}}}txbxContent")),
        "inline_images": len(doc.inline_shapes),
        "deep_headings": deep_headings,
        "fake_headings": fake_headings,
    }
    return signals


def probe_pptx(path: Path) -> dict:
    """探测 PPT (.pptx) 文档的结构复杂度信号。"""
    from pptx import Presentation

    prs = Presentation(str(path))
    signals = {"slides": len(prs.slides), "tables": 0, "charts": 0, "pictures": 0, "smartart": 0}
    for slide in prs.slides:
        for shape in slide.shapes:
            if getattr(shape, "has_table", False):
                signals["tables"] += 1
            if getattr(shape, "has_chart", False):
                signals["charts"] += 1
            if shape.shape_type is not None and "PICTURE" in str(shape.shape_type):
                signals["pictures"] += 1
        # SmartArt 的 uri 是属性值而非标签名，直接在 XML 序列化里做字符串匹配，规避前缀问题
        if SMARTART_URI in slide._element.xml:
            signals["smartart"] += 1
    return signals


def probe_xlsx(path: Path) -> dict:
    """探测 Excel (.xlsx) 文档的结构复杂度信号。"""
    from openpyxl import load_workbook

    wb = load_workbook(str(path), data_only=False)
    signals = {
        "sheets": len(wb.sheetnames),
        "merged_cells": 0,
        "formulas": 0,
    }
    for ws in wb.worksheets[:_XLSX_SCAN_MAX_SHEETS]:
        signals["merged_cells"] += len(ws.merged_cells.ranges)
        # 公式扫描限定范围，避免超大表拖慢探针
        for row in ws.iter_rows(
            min_row=1,
            max_row=min(ws.max_row, _XLSX_SCAN_MAX_ROWS),
            max_col=min(ws.max_column, _XLSX_SCAN_MAX_COLS),
        ):
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    signals["formulas"] += 1
    return signals


def probe_office_file(path_str: str, threshold: float) -> dict:
    """探测 Office 文件并给出路由判定。

    Args:
        path_str: Office 文件路径。
        threshold: 复杂度分数阈值，来自 office_parse_config。

    Returns:
        {
            "ext": 后缀,
            "signals": 结构信号,
            "score": 复杂度分数,
            "is_complex": 是否走重路径,
            "backend_hint": 建议后端，markitdown | libreoffice_pdf,
        }
    """
    path = Path(path_str)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_OFFICE_EXTS:
        raise ValueError(f"不支持的 Office 文件类型：{ext}")

    # 旧格式 MarkItDown 无法直读，直接判复杂，无需探测内容
    if ext in OLD_FORMAT_EXTS:
        return {
            "ext": ext,
            "signals": {},
            "score": 999.0,
            "is_complex": True,
            "backend_hint": "libreoffice_pdf",
        }

    dispatch = {".docx": probe_docx, ".pptx": probe_pptx, ".xlsx": probe_xlsx}
    signals = dispatch[ext](path)
    result = _score(signals, _SPEC_BY_EXT[ext], threshold)
    return {
        "ext": ext,
        "signals": signals,
        "score": result["score"],
        "is_complex": result["is_complex"],
        "backend_hint": "libreoffice_pdf" if result["is_complex"] else "markitdown",
    }


_SPEC_BY_EXT = {".docx": _DOCX_SPEC, ".pptx": _PPTX_SPEC, ".xlsx": _XLSX_SPEC}


if __name__ == "__main__":
    # 简单自测：打印当前支持的类型集合
    import sys

    from app.conf.office_parse_config import office_parse_config

    if len(sys.argv) > 1:
        result = probe_office_file(sys.argv[1], office_parse_config.complexity_threshold)
        print(result)
    else:
        print("用法: python -m app.utils.office_probe <office文件路径>")
        print("支持类型:", SUPPORTED_OFFICE_EXTS)
