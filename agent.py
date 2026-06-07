import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated
import operator

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

# 加载 .env 中的密钥
load_dotenv()

@tool
def add(a: int, b: int) -> int:
    """把两个整数相加，返回它们的和"""
    return a + b

tools = [add]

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

app = workflow.compile()

if __name__ == "__main__":
    user_input = "帮我算一下，3456 加 7890 等于多少？"
    print(f"用户: {user_input}")
    result = app.invoke({"messages": [HumanMessage(content=user_input)]})
    # 打印最后一条消息（AI 的最终回答）
    final = result["messages"][-1]
    print(f"Agent: {final.content}")