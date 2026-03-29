import os
import json
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from dotenv import load_dotenv
from agent_node import agent_node, AgentState
from tool_node import tool_node
from logger_config import get_logger

logger = get_logger(__name__)

load_dotenv()  # 加载 .env 文件的环境变量

# ==================== Graph 构建 ====================
graph_builder = StateGraph(AgentState)

graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", tool_node)

graph_builder.add_edge(START, "agent")

# 路由：有 tool call → tools，否则中断后回到 agent 或结束
def route_after_agent(state: AgentState):
    last_msg = state["messages"][-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "tools"
    return END

graph_builder.add_conditional_edges(
    "agent",
    route_after_agent,
    {"tools": "tools", END: END}
)

graph_builder.add_edge("tools", "agent")

# 编译（使用 MemorySaver 做本地 checkpoint）
checkpointer = MemorySaver()
graph = graph_builder.compile(
    checkpointer=checkpointer,
    # interrupt 已在 agent_node 内部处理，无需 interrupt_after
)

# ==================== 本地测试入口 ====================
if __name__ == "__main__":
    thread_id = "test_session_001"
    config = {"configurable": {"thread_id": thread_id}}

    logger.info("🤖 Agent 已启动（多轮对话模式）")
    logger.info("输入 'exit' 退出，输入任何内容继续对话\n")

    # 初始 system prompt（核心规则写在这里）
    system_prompt = """
    你是一个招聘画像构建专家，目标是输出一份高质量的岗位画像 profile。
    """

    state = {
        "messages": [HumanMessage(content=system_prompt)],
        "user_profile": {"job_familiarity": "unfamiliar"},
    }

    while True:
        # 运行直到 interrupt
        for event in graph.stream(state, config, stream_mode="updates"):
            # 在 updates 模式下，event 是 {node_name: {state_update}}
            if "agent" in event:
                updates = event["agent"]
                # 如果 agent node 返回了消息（且不是在 resume 之后）
                if "messages" in updates:
                    last_msg = updates["messages"][-1]
                    # 只有当模型产生文本且没有工具调用时，我们才在这里打印
                    # 因为如果有工具调用，agent_node 内部已经打印了中间文本
                    if isinstance(last_msg, AIMessage) and last_msg.content and not last_msg.tool_calls:
                        # 注意：如果触发了 interrupt，下面会处理打印，这里可以跳过或做区分
                        logger.debug("\n[agent update]: %s", (last_msg.content[:200] + "…") if len(last_msg.content) > 200 else last_msg.content)

            if "__interrupt__" in event:
                interrupt_obj = event["__interrupt__"][0]
                payload = interrupt_obj.value if hasattr(interrupt_obj, 'value') else interrupt_obj
                
                logger.info("\n🤖 Agent: %s", payload["text_response"])
                if payload.get("cards"):
                    logger.info("📇 Cards: %s", json.dumps(payload["cards"], indent=2, ensure_ascii=False))
                break

        user_input = input("\n👤 用户: ").strip()
        if user_input.lower() in ["exit", "quit"]:
            break

        if user_input.lower() in ["/familiar", "/unfamiliar"]:
            state["user_profile"]["job_familiarity"] = "familiar" if user_input.lower() == "/familiar" else "unfamiliar"
        else:
            if "不熟悉" in user_input:
                state["user_profile"]["job_familiarity"] = "unfamiliar"
            elif "熟悉" in user_input:
                state["user_profile"]["job_familiarity"] = "familiar"

        # resume 中断
        state = graph.invoke(Command(resume=user_input), config)
