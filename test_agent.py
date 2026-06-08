import pytest
from langchain_core.messages import HumanMessage  
from agent import app, add, divide, get_weather

# ==================== 工具函数单元测试 ====================

def test_add():
    # add 是工具对象，通过 .func 调用原始函数
    assert add.func(3, 5) == 8

def test_add_negative():
    assert add.func(-1, 5) == 4

def test_divide_normal():
    result = divide.func(10, 2)
    assert "5.0" in result

def test_divide_by_zero():
    result = divide.func(10, 0)
    assert "错误" in result

def test_get_weather_known():
    result = get_weather.func("北京")
    assert "25°C" in result

def test_get_weather_unknown():
    result = get_weather.func("火星")
    assert "抱歉" in result


# ==================== Agent 集成测试 ====================

def test_agent_add_tool_usage():
    config = {"configurable": {"thread_id": "pytest-add"}}
    result = app.invoke(
        {"messages": [HumanMessage(content="3加5等于多少？")]},
        config=config
    )
    last_msg = result["messages"][-1].content
    assert "8" in last_msg

def test_agent_divide_by_zero_retry():
    config = {"configurable": {"thread_id": "pytest-div"}}
    result = app.invoke(
        {"messages": [HumanMessage(content="10除以0等于多少？如果出错请提醒我")]},
        config=config
    )
    last_msg = result["messages"][-1].content
    # 应该包含错误提示或正确的数学说明
    assert any(word in last_msg for word in ["不能", "错误", "未定义", "无穷", "0"])