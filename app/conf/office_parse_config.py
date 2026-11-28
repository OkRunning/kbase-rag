# 导入核心依赖：数据类、环境变量读取
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    """读取布尔型环境变量，解析失败时使用默认值。"""
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "y", "on")


def _env_float(name: str, default: float) -> float:
    """读取浮点型环境变量，解析失败时使用默认值。"""
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


@dataclass
class OfficeParseConfig:
    """Office 文档解析路由配置。

    Attributes:
        enabled: 是否启用 Office 解析路径（docx/pptx/xlsx 等）。
        complexity_threshold: 复杂度分数阈值，超过则路由到重解析路径（LibreOffice 转 PDF -> MinerU）。
        soffice_path: LibreOffice 可执行文件路径（headless 转换用），解析失败时走 markitdown 降级。
        fallback_to_markitdown: 复杂文档 LibreOffice 转换失败时，是否降级用 markitdown 直读（仅新格式）。
    """

    enabled: bool
    complexity_threshold: float
    soffice_path: str
    fallback_to_markitdown: bool


office_parse_config = OfficeParseConfig(
    enabled=_env_bool("OFFICE_PARSE_ENABLED", True),
    complexity_threshold=_env_float("OFFICE_COMPLEXITY_THRESHOLD", 5.0),
    soffice_path=os.getenv("SOFFICE_PATH", "soffice"),
    fallback_to_markitdown=_env_bool("OFFICE_PARSE_FALLBACK_MARKITDOWN", True),
)
