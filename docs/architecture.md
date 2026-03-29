# 架构说明

## LangGraph 流程图

```mermaid
flowchart LR
  START([START]) --> AGENT[agent]

  AGENT -->|last message has tool_calls| TOOLS[tools]
  AGENT -->|no tool_calls| END([END])

  TOOLS --> AGENT
```

## 组件职责

- Graph 组装与运行入口：[graph.py](file:///d:/code/harness-mvp/graph.py)
- 模型调用与消息转换（Gemini 官方 GenAI SDK）：[agent_node.py](file:///d:/code/harness-mvp/agent_node.py)
- 工具执行节点（LangGraph 预置 ToolNode）：[tool_node.py](file:///d:/code/harness-mvp/tool_node.py)
- 工具与数据模型定义（Profile / Tools）：[tools.py](file:///d:/code/harness-mvp/tools.py)

## 数据流概览

1. 用户输入由 `graph.py` 送入 `agent` 节点。
2. `agent_node.py` 将历史消息转换成 Gemini `contents`，调用 `client.models.generate_content` 获取模型输出。
3. 若模型返回 `function_call`，则由 `tools` 节点执行对应工具，并把结果回填到消息流，再回到 `agent` 节点继续推理。
4. 若没有工具调用，则 `agent` 节点通过 `interrupt` 把最终文本（以及可能的 cards）返回给命令行交互循环。

## 配置

- Gemini API Key 通过本地环境变量加载：`.env` 中的 `GOOGLE_API_KEY`（该文件已加入忽略规则，不应提交到仓库）。

