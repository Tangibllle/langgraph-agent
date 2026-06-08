import os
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
    """查询指定城市的实时天气。城市名要用中文，比如 '北京'、'上海'。"""
    # 模拟天气数据（实际开发中这里会调 API）
    weather_db = {
        "北京": "晴天，25°C",
        "上海": "多云，28°C",
        "广州": "雷阵雨，30°C",
    }
    return weather_db.get(city, f"抱歉，暂时没有 {city} 的天气数据。")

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