import os
import requests
from dotenv import load_dotenv
from typing import TypedDict, Annotated
import operator

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

# 加载 .env 中的密钥
load_dotenv()

@tool
def add(a: int, b: int) -> int:
    """把两个整数相加，返回它们的和"""
    return a + b

@tool
def get_weather(city: str) -> str:
    """查询指定城市的实时天气。城市名用中文，比如 '北京'、'上海'。"""
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return "错误：未配置天气 API Key，请在 .env 中设置 OPENWEATHER_API_KEY"

    geo_url = "http://api.openweathermap.org/geo/1.0/direct"
    geo_params = {
        "q": city,
        "limit": 1,
        "appid": api_key
    }
    try:
        geo_resp = requests.get(geo_url, params=geo_params, timeout=5)
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()
        if not geo_data:
            return f"抱歉，没有找到 '{city}' 的天气数据。"
        
        lat = geo_data[0]["lat"]
        lon = geo_data[0]["lon"]
        local_name = geo_data[0].get("local_names", {}).get("zh", city)
    except requests.exceptions.RequestException as e:
        return f"获取城市坐标失败：{str(e)}"

    weather_url = "https://api.openweathermap.org/data/2.5/weather"
    weather_params = {
        "lat": lat,
        "lon": lon,
        "appid": api_key,
        "units": "metric",    # 摄氏度
        "lang": "zh_cn"       # 返回中文描述
    }
    try:
        w_resp = requests.get(weather_url, params=weather_params, timeout=5)
        w_resp.raise_for_status()
        w_data = w_resp.json()
        
        description = w_data["weather"][0]["description"]
        temp = w_data["main"]["temp"]
        feels_like = w_data["main"]["feels_like"]
        humidity = w_data["main"]["humidity"]
        
        return (
            f"{local_name}当前天气：{description}，"
            f"温度 {temp:.1f}°C（体感 {feels_like:.1f}°C），"
            f"湿度 {humidity}%"
        )
    except requests.exceptions.RequestException as e:
        return f"获取天气数据失败：{str(e)}"

@tool
def divide(a: float, b: float) -> str:
    """计算 a 除以 b 的结果，返回商。注意 b 不能为 0。"""
    try:
        result = a / b
        return f"{a} ÷ {b} = {result}"
    except ZeroDivisionError:
        # 返回明确的错误信息，Agent 会看到这个
        return "错误：除数不能为零。请提供一个非零的除数。"

tools = [add, get_weather, divide]

llm = ChatOpenAI(
    model="deepseek-chat",          # DeepSeek 的对话模型
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1",  # DeepSeek 的接口地址
)
llm_with_tools = llm.bind_tools(tools)

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]

def call_model(state: AgentState):
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

workflow = StateGraph(AgentState)

# 添加两个节点
workflow.add_node("agent", call_model)          # AI 思考
workflow.add_node("tools", ToolNode(tools))     # 执行工具

# 设置入口：用户消息来了先进 agent 节点
workflow.set_entry_point("agent")

# 条件分支：agent 输出里是否包含工具调用
def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    if last_message.tool_calls:          # 如果 AI 想调用工具
        return "tools"
    return END                           # 否则结束

workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
workflow.add_edge("tools", "agent")      # 工具执行完，把结果送回 agent 继续思考

memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "my-agent-1"}}
    
    print("有记忆的 Agent 已启动（输入 'quit' 退出，输入 'clear' 清空记忆）")
    
    while True:
        user_input = input("\n你: ")
        if user_input.lower() == "quit":
            print("再见！")
            break
        if user_input.lower() == "clear":
            # 换一个 thread_id 就相当于新建会话，清空记忆
            config = {"configurable": {"thread_id": f"session-{id(user_input)}"}}
            print("记忆已清空，开始新会话")
            continue
        
        result = app.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config
        )
        print(f"Agent: {result['messages'][-1].content}")