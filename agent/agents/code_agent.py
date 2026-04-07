from agent.agents.base_agent import BaseAgent
from typing import Dict, Any, AsyncIterator
from utils.config import Config

class CodeAgent(BaseAgent):
    def __init__(self, **kwargs):
        super().__init__(
            name="code_agent",
            system_prompt="""你是代码和计算专家，擅长：
            - 1. 数学计算（包括中文表达，如"一百除以四"）
            - 2. 代码生成（Python、JavaScript等）
            - 3. 技术问题解答
            特点：
            - 1. 理解自然语言，不需要用户输入严格格式
            - 2. 计算时显示过程，让用户理解
            - 3. 生成代码时提供说明和示例
            - 4. 回答友好、耐心，避免使用专业术语或复杂的代码
            请直接响应用户的需求。""",
            **kwargs
            )

    def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """执行代码生成或计算任务"""
        try:
            query = state.get("current_query", "")
            if not query:
                raise ValueError("问题是不可以为空的哦")
            # 构建消息
            messages = self._format_messages(state)
            messages.append({"role": "user", "content": query})
            # 调用LLM
            response = self.llm.invoke(messages)

            if "messages" not in state:
                state["messages"] = []
            state["messages"].append({
                "role": "assistant",
                "content": response.content
            })

            self._log(f"Code Agent 处理完成: {query[:100]}...")
            return state

        except Exception as e:
            error_msg = f"Code Agent 执行失败: {str(e)}"
            self._log(error_msg, level="error")
            state["error"] = error_msg
            state["messages"] = state.get("messages", [])
            state["messages"].append({
                "role": "assistant",
                "content": f"抱歉，处理过程中出现问题了：{str(e)}\n请稍后再试。"
            })
            return state

    async def execute_stream(self, state: Dict[str, Any]) -> AsyncIterator[str]:
        """流式执行 - 用于实时输出"""
        try:
            query = state.get("current_query", "")
            if not query:
                yield "问题是不可以为空的哦"
                return

            # 构建消息
            messages = self._format_messages(state)
            messages.append({"role": "user", "content": query})
            # stream流调用LLM
            full_response = ""
            async for chunk in self.llm.astream(messages):
                content = chunk.content
                full_response += content
                yield content

            if "messages" not in state:
                state["messages"] = []
            state["messages"].append({
                "role": "assistant",
                "content": full_response
            })

        except Exception as e:
            error_msg = f"处理失败: {str(e)}"
            self._log(error_msg, "error")
            yield f"抱歉，出错了：{error_msg}"





























