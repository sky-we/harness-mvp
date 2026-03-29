import os
import json
from typing import TypedDict, Annotated

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

# ==================== 谷歌最新 GenAI SDK 配置 ====================
# if "GOOGLE_API_KEY" not in os.environ:
#     print("🔑 检测到未设置 GOOGLE_API_KEY")
#     os.environ["GOOGLE_API_KEY"] = input("请输入你的 Gemini API Key: ").strip()

from google import genai
from google.genai import types

from tools import all_tools   # 你的所有工具（LangChain @tool）

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    pending_cards: list[dict] | None


# ==================== LangChain → Gemini Contents 转换器 ====================
def _convert_to_gemini_contents(messages):
    contents = []
    for m in messages:
        if isinstance(m, HumanMessage):
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=m.content)]
                )
            )
        elif isinstance(m, AIMessage):
            if m.tool_calls:  # 上一次是 tool call
                for tc in m.tool_calls:
                    fc_part = types.Part.from_function_call(
                        name=tc["name"],
                        args=tc.get("args", {})
                    )
                    contents.append(
                        types.Content(role="model", parts=[fc_part])
                    )
            else:  # 普通文本回复
                contents.append(
                    types.Content(
                        role="model",
                        parts=[types.Part.from_text(text=m.content or "")]
                    )
                )
        elif isinstance(m, ToolMessage):  # Tool 执行结果回填
            response = {"result": m.content} if isinstance(m.content, str) else m.content
            fr_part = types.Part.from_function_response(
                name=m.name or "unknown_tool",
                response=response
            )
            contents.append(
                types.Content(role="user", parts=[fr_part])
            )
    return contents


def agent_node(state: AgentState):
    # ==================== 模型初始化（谷歌最新 SDK）===================
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

    # 把 LangChain Tool 转换为 Gemini 可直接使用的原生函数
    gemini_tools = []
    for t in all_tools:
        if hasattr(t, "func"):          # LangChain @tool 包装后的对象
            gemini_tools.append(t.func)
        else:
            gemini_tools.append(t)

    # 转换历史消息为 Gemini 格式
    contents = _convert_to_gemini_contents(state["messages"])

    # 调用最新 Gemini 模型（2026 年推荐）
    print(f"\n--- [Model Call] model='gemini-3-flash-preview' ---")
    response = client.models.generate_content(
        model="gemini-3-flash-preview",                    # 最新支持思考功能的模型
        contents=contents,
        config=types.GenerateContentConfig(
            tools=gemini_tools,                      # 直接传入 Python 函数即可
            temperature=0.7,
            max_output_tokens=8192,
            thinking_config=types.ThinkingConfig(
                include_thoughts=True,                # 启用思考过程输出
            ),
        )
    )

    # ==================== 解析 Gemini 返回（处理多部分：文本 + 工具调用）====================
    candidate = response.candidates[0]
    
    # 1. 打印思考日志 (Gemini Thinking)
    if hasattr(candidate, 'thoughts') and candidate.thoughts:
        print("\n--- [Model Thought] ---")
        for thought in candidate.thoughts:
            print(thought.text)
        print("--- [End Thought] ---\n")

    # 2. 提取文本和工具调用
    combined_text = ""
    tool_calls = []
    
    for part in candidate.content.parts:
        if hasattr(part, "text") and part.text:
            combined_text += part.text
        elif hasattr(part, "function_call") and part.function_call:
            fc = part.function_call
            # 生成一个唯一的 tool_call_id
            tc_id = f"gemini_{fc.name}_{os.urandom(4).hex()}"
            tool_calls.append({
                "name": fc.name,
                "args": dict(fc.args) if hasattr(fc.args, "items") else fc.args,
                "id": tc_id
            })

    # 打印日志
    if combined_text:
        print(f"--- [Model Output] Text: {combined_text[:200]}... ---")
    if tool_calls:
        for tc in tool_calls:
            print(f"--- [Model Output] Tool Call: {tc['name']} with {tc['args']} ---")

    # 构造 AIMessage
    ai_message = AIMessage(content=combined_text, tool_calls=tool_calls)

    # ==================== LangGraph 路由逻辑 ===================
    # 如果有 tool_calls，我们需要先执行工具，不能在这里 interrupt
    if ai_message.tool_calls:
        # 如果既有文字又有工具调用，且模型正在对话（非纯工具链），我们可能想让用户看到文字
        # 在控制台模式下，我们已经通过 print 输出了，所以直接返回让工具链继续
        return {"messages": [ai_message]}

    # 没有 tool call → 准备回复 + cards 并中断
    # 从最近的 ToolMessage 中提取 cards (如果工具返回了列表且包含 type)
    current_cards = []
    for m in reversed(state["messages"]):
        if isinstance(m, ToolMessage):
            try:
                # 处理内容，工具返回可能是 JSON 字符串或直接是列表/字典
                content = m.content
                if isinstance(content, str):
                    try:
                        content = json.loads(content)
                    except:
                        pass
                
                if isinstance(content, list):
                    # 如果是卡片列表 (带有 type 字段)
                    if len(content) > 0 and isinstance(content[0], dict) and "type" in content[0]:
                        current_cards.extend(content)
            except Exception:
                pass
        elif isinstance(m, AIMessage) and not m.tool_calls:
            # 遇到上一个纯文本回复，停止搜索
            break

    if current_cards:
        print(f"--- [Model Output] Cards: {json.dumps(current_cards, indent=2, ensure_ascii=False)} ---")

    interrupt_payload = {
        "text_response": ai_message.content,
        "cards": current_cards
    }

    user_input = interrupt(interrupt_payload)

    # resume 后继续
    return {
        "messages": [ai_message, HumanMessage(content=user_input)],
        "pending_cards": None
    }