# LangGraph多工具智能Agent

基于 LangGraph 的智能 Agent 系统，支持多工具动态调度、对话记忆、错误重试与 Docker 沙箱部署。  
已接入 **DeepSeek 大模型** 与 **OpenWeatherMap 实时天气 API**，实现从自然语言指令到真实工具调用的完整链路。

## 功能亮点

-  **多轮对话记忆**：基于 LangGraph MemorySaver + thread_id 实现会话上下文保持
-  **动态工具路由**：LLM 根据用户意图自动选择加法、除法以及实时天气查询
-  **异常处理与重试**：工具内部 try-except，失败时返回错误信息供 Agent 重新决策
-  **真实天气查询**：对接 OpenWeatherMap 地理编码 + 当前天气接口，返回温度、体感温度、湿度及中文描述
-  **Docker 沙箱**：容器化部署，配置内存/CPU 限制、只读文件系统，体现受限执行环境
-  **单元测试与Mock**：使用 pytest + unittest.mock 覆盖工具逻辑与 Agent 集成测试

## 技术栈

`LangGraph` · `LangChain` · `DeepSeek` · `OpenWeatherMap` · `Docker` · `pytest`

## 快速开始
1. 克隆项目
2. 创建 `.env`，填入 DeepSeek&OPENWEATHER API Key
3. 安装依赖：`pip install -r requirements.txt`
4. 运行：`python agent.py`

## Docker 运行
```bash
docker build -t my-agent:latest .
docker run --rm --memory="256m" --cpus="0.5" --read-only --tmpfs /tmp my-agent:latest

## 测试运行
pytest test_agent.py -v