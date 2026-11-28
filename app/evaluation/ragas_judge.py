"""LLM-as-Judge 评测指标(RAGAS 风格移植):忠实度 + 答案相关性。

复用 app/lm/lm_utils.get_llm_client 的 LLM 接入与熔断/缓存能力,
通过 --ragas 开关启用,指标注入 result.metrics 后自动进入汇总报告。

指标定义:
- faithfulness(忠实度):把答案拆解为事实性陈述,逐条对照检索到的上下文,
  判断是否能被上下文支撑;得分 = 被支撑陈述数 / 总陈述数。衡量"答案是否编造"。
- answer_relevancy(答案相关性):结合问题与上下文,按 0-5 分评估答案是否
  切题、完整、可直接使用;得分 = 评分 / 5。衡量"答案是否答到点上"。
"""

from __future__ import annotations

import json
import re
from typing import List

from app.core.logger import logger
from app.lm.lm_utils import get_llm_client

_FAITHFULNESS_PROMPT = """你是严格的 RAG 评测裁判。请把下面【答案】拆解为独立的事实性陈述(claims),并逐条判断该陈述是否能被【上下文】中的内容直接支撑。

【问题】
{question}

【答案】
{answer}

【上下文】
{contexts}

输出 JSON,不要输出其他内容:
{{"claims": [{{"claim": "陈述1", "supported": true}}, {{"claim": "陈述2", "supported": false}}]}}
"""

_RELEVANCY_PROMPT = """你是严格的 RAG 评测裁判。请根据【上下文】评估【答案】对【问题】的回答质量,按 0-5 打分:
5 = 直接回答问题,信息完整,无多余或无关内容;
4 = 正确回答了问题,但遗漏了少量次要信息;
3 = 部分回答了问题,或包含少量无关内容;
2 = 与问题相关但大部分内容答非所问;
1 = 只有零星内容与问题相关;
0 = 完全答非所问或拒答。

【问题】
{question}

【答案】
{answer}

【上下文】
{contexts}

输出 JSON,不要输出其他内容:
{{"score": 4, "reason": "一句话理由"}}
"""


def _format_contexts(contexts: List[str], max_chars: int = 6000) -> str:
    """把上下文列表拼接为提示词文本,超长时截断。

    Args:
        contexts: 检索到的切片文本列表。
        max_chars: 拼接后的最大字符数。

    Returns:
        供提示词使用的上下文文本。
    """
    if not contexts:
        return "(无上下文)"
    parts: List[str] = []
    used = 0
    for index, text in enumerate(contexts, start=1):
        snippet = (text or "").strip()
        if not snippet:
            continue
        chunk = f"[片段{index}] {snippet}"
        if used + len(chunk) > max_chars:
            break
        parts.append(chunk)
        used += len(chunk)
    return "\n\n".join(parts) if parts else "(无上下文)"


def _parse_json_output(text: str) -> dict:
    """从 LLM 输出中鲁棒地解析 JSON 对象。

    Args:
        text: LLM 原始输出,可能包含 Markdown 代码围栏或多余说明。

    Returns:
        解析出的字典;解析失败返回空字典。
    """
    if not text:
        return {}
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
    return {}


def _invoke_json(prompt: str) -> dict:
    """调用 LLM 并解析 JSON 输出。

    Args:
        prompt: 完整提示词。

    Returns:
        解析出的字典;失败返回空字典。
    """
    try:
        client = get_llm_client(json_mode=True)
        response = client.invoke(prompt)
        content = getattr(response, "content", None) or (response if isinstance(response, str) else "")
        if isinstance(content, list):
            content = "".join(str(part) for part in content)
        return _parse_json_output(str(content))
    except Exception as exc:
        logger.warning(f"[ragas_judge] LLM 调用失败,该样本指标记 0:{type(exc).__name__}: {exc}")
        return {}


def judge_faithfulness(question: str, answer: str, contexts: List[str]) -> float:
    """计算忠实度(faithfulness)。

    Args:
        question: 用户问题。
        answer: 模型答案。
        contexts: 检索到的切片文本列表。

    Returns:
        0-1 分数;无答案或判定失败时返回 0.0。
    """
    answer = (answer or "").strip()
    if not answer:
        return 0.0
    prompt = _FAITHFULNESS_PROMPT.format(
        question=question,
        answer=answer,
        contexts=_format_contexts(contexts),
    )
    parsed = _invoke_json(prompt)
    claims = parsed.get("claims") if isinstance(parsed.get("claims"), list) else []
    valid = [
        item for item in claims
        if isinstance(item, dict) and str(item.get("claim") or "").strip()
    ]
    if not valid:
        return 0.0
    supported = sum(1 for item in valid if bool(item.get("supported")))
    return supported / len(valid)


def judge_answer_relevancy(question: str, answer: str, contexts: List[str]) -> float:
    """计算答案相关性(answer relevancy)。

    Args:
        question: 用户问题。
        answer: 模型答案。
        contexts: 检索到的切片文本列表。

    Returns:
        0-1 分数;无答案或判定失败时返回 0.0。
    """
    answer = (answer or "").strip()
    if not answer:
        return 0.0
    prompt = _RELEVANCY_PROMPT.format(
        question=question,
        answer=answer,
        contexts=_format_contexts(contexts),
    )
    parsed = _invoke_json(prompt)
    try:
        score = float(parsed.get("score"))
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(score, 5.0)) / 5.0


def run_ragas_judge(case_id: str, question: str, answer: str, contexts: List[str]) -> dict:
    """对单条样本执行 RAGAS 风格判分。

    Args:
        case_id: 样本 ID,仅用于日志。
        question: 用户问题。
        answer: 模型答案。
        contexts: 检索到的切片文本列表。

    Returns:
        {"faithfulness": float, "answer_relevancy": float};调用失败时对应项为 0.0。
    """
    return {
        "faithfulness": judge_faithfulness(question, answer, contexts),
        "answer_relevancy": judge_answer_relevancy(question, answer, contexts),
    }
