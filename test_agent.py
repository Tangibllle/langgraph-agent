import pytest
from langchain_core.messages import HumanMessage  
from agent import app, add, divide, get_weather
from unittest.mock import patch, MagicMock
import agent  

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

@patch("agent.requests.get")  
def test_get_weather_real(mock_get):
    
    mock_geo_response = MagicMock()
    mock_geo_response.json.return_value = [{"lat": 39.9, "lon": 116.4, "local_names": {"zh": "北京"}}]
    mock_geo_response.raise_for_status = MagicMock()
    
    mock_weather_response = MagicMock()
    mock_weather_response.json.return_value = {
        "weather": [{"description": "晴"}],
        "main": {"temp": 25.0, "feels_like": 26.0, "humidity": 40}
    }
    mock_weather_response.raise_for_status = MagicMock()
    
    mock_get.side_effect = [mock_geo_response, mock_weather_response]
    
    with patch.dict("os.environ", {"OPENWEATHER_API_KEY": "test_key"}):
        result = agent.get_weather.func("北京")
    
    assert "晴" in result
    assert "25.0°C" in result
    assert "北京" in result

@patch("agent.requests.get")
def test_get_weather_city_not_found(mock_get):
    mock_geo_response = MagicMock()
    mock_geo_response.json.return_value = []   
    mock_geo_response.raise_for_status = MagicMock()
    mock_get.return_value = mock_geo_response
    
    with patch.dict("os.environ", {"OPENWEATHER_API_KEY": "test_key"}):
        result = agent.get_weather.func("不存在的城市")
    
    assert "没有找到" in result or "抱歉" in result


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