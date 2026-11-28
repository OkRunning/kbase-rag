"""测试 Langfuse trace 属性上下文的异常传播语义。"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.clients.langfuse import propagate_attributes


def _fake_langfuse_module(calls: list[dict[str, object]]):
    """构造记录调用过程的 Langfuse 模块替身。

    Args:
        calls: 用于记录上下文进入和退出事件的列表。

    Returns:
        伪造的 langfuse 模块对象。
    """

    @contextmanager
    def propagate_attributes(**kwargs):
        """记录参数并模拟真实上下文。

        Args:
            **kwargs: trace 属性参数。

        Yields:
            None.
        """
        calls.append({"event": "enter", "kwargs": kwargs})
        try:
            yield None
        finally:
            calls.append({"event": "exit"})

    return SimpleNamespace(propagate_attributes=propagate_attributes)


def test_business_exception_passes_through_attribute_context():
    """业务异常必须穿透 Langfuse 属性上下文，不能被观测层吞掉。"""
    calls: list[dict[str, object]] = []
    module = _fake_langfuse_module(calls)

    with (
        patch("app.clients.langfuse.is_langfuse_configured", return_value=True),
        patch.dict(sys.modules, {"langfuse": module}),
        pytest.raises(ValueError, match="llm exploded"),
        propagate_attributes(session_id="session-1"),
    ):
        raise ValueError("llm exploded")

    assert calls == [
        {"event": "enter", "kwargs": {"session_id": "session-1"}},
        {"event": "exit"},
    ]


def test_attribute_context_creation_failure_degrades_to_noop():
    """创建 Langfuse 属性上下文失败时，业务流程继续执行。"""
    def _raise(*args, **kwargs):
        raise RuntimeError("langfuse unavailable")

    module = SimpleNamespace(propagate_attributes=_raise)

    with (
        patch("app.clients.langfuse.is_langfuse_configured", return_value=True),
        patch.dict(sys.modules, {"langfuse": module}),
        propagate_attributes(session_id="session-1"),
    ):
        executed = True

    assert executed is True
