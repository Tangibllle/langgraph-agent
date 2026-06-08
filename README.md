# LangGraph Multi-Tool Agent

基于 LangGraph 的多工具智能 Agent，支持对话记忆、动态工具路由与错误重试。

## 功能
- 自然语言指令 → 工具选择与执行
- 3 个工具：加法计算、天气查询、除法（含除零异常处理）
- 多轮对话记忆（MemorySaver + thread_id）
- Docker 沙箱部署
- pytest 单元测试

## 快速开始
1. 克隆项目
2. 复制 `.env.example` 为 `.env`，填入 DeepSeek API Key
3. 安装依赖：`pip install -r requirements.txt`
4. 运行：`python agent.py`

## Docker 运行
```bash
docker build -t my-agent:latest .
docker run --rm --memory="256m" --cpus="0.5" --read-only my-agent:latest
