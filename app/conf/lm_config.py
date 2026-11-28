"""LLM 调用配置。"""


# 导入核心依赖：数据类、环境变量读取
from dataclasses import dataclass
import os
from dotenv import load_dotenv

# 提前加载.env配置文件（必须在读取环境变量前执行，确保os.getenv能获取到值）
# 若.env不在项目根目录，可指定路径：load_dotenv(dotenv_path=Path(__file__).parent / ".env")
load_dotenv()


# 定义 LLM 服务配置
@dataclass
class LLMConfig:
    """承载 LLM 客户端的环境配置。

    Attributes:
        base_url: OpenAI 兼容服务地址。
        api_key: OpenAI 兼容服务密钥。
        lv_model: 多模态模型名称。
        llm_model: 默认文本模型名称。
        llm_temperature: 默认生成温度。
        fallback_model: 熔断降级模型名称。
        timeout_seconds: 单次 HTTP 请求超时时间。
        max_retries: OpenAI SDK 内部最大重试次数。
    """

    base_url: str
    api_key: str
    lv_model: str
    llm_model: str
    llm_temperature: float
    fallback_model: str  # 熔断降级时的备用模型（LLM_FALLBACK_MODEL）
    timeout_seconds: float
    max_retries: int

lm_config = LLMConfig(
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
    lv_model=os.getenv("VL_MODEL"),
    llm_model=os.getenv("LLM_DEFAULT_MODEL"),
    llm_temperature=float(os.getenv("LLM_DEFAULT_TEMPERATURE")),
    fallback_model=os.getenv("LLM_FALLBACK_MODEL"),
    timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "60")),
    max_retries=int(os.getenv("LLM_MAX_RETRIES", "1")),
)
