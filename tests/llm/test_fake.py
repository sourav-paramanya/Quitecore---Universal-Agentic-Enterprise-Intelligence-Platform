import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from app.llm.fake import ScriptedChatModel


@tool
def ping(x: int) -> int:
    """Return x."""
    return x


def test_scripted_model_returns_tool_calls_in_order():
    m = ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "ping", "args": {"x": 1}, "id": "c1"}]),
        AIMessage(content="done"),
    ])
    bound = m.bind_tools([ping])
    assert m.bound_tools == ["ping"]
    first = bound.invoke([HumanMessage(content="hi")])
    assert first.tool_calls[0]["name"] == "ping"
    assert bound.invoke([HumanMessage(content="again")]).content == "done"
    assert len(m.calls) == 2 and m.calls[0][0].content == "hi"


def test_scripted_model_raises_when_exhausted():
    m = ScriptedChatModel(responses=[])
    with pytest.raises(AssertionError, match="script exhausted"):
        m.invoke([HumanMessage(content="x")])
