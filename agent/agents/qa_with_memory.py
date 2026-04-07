from agent.agents.base_agent import BaseAgent
from typing import Dict, Any, Optional, Callable, AsyncIterator
from memory import LongTermMemory
from utils.config import Config


class QAAgent(BaseAgent):
    """常识问答Agent - 支持长期记忆和流式输出"""
    def __init__(self, **kwargs):
        super().__init__(
            name="qa_agent",
            system_prompt=Config.SYSTEM_PROMPTS["qa_agent"],
            **kwargs
        )
        self.memory = LongTermMemory()

    def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """执行Agent任务 - 同步版本"""
        try:
            query = state.get("current_query", "")
            session_id = state.get("session_id", "default")
            user_id = state.get("user_id", "default")
            if not query:
                raise ValueError("询问不可以是空的哦>w<")
            # 回忆相关记忆
            relevant_memories = self.memory.recall_relevant(
                query,
                session_id=session_id,
                user_id=user_id,
                k=3
            )
            # 构建消息（带记忆）
            memory_context = self.memory.format_memories_for_context(relevant_memories)

            # 构建带记忆的查询
            enhanced_query = query
            if memory_context:
                enhanced_query = f"{memory_context}\n\n用户问题：{query}"
                self._log(f"检索到 {len(relevant_memories)} 条相关记忆")

            # 构建消息
            messages = self._format_messages(state)
            messages.append({"role": "user", "content": enhanced_query})

            # 调用LLM
            response = self.llm.invoke(messages)

            # 保存对话到记忆
            self.memory.remember_conversation(query, response.content, session_id, user_id)

            # 更新状态
            if "messages" not in state:
                state["messages"] = []
            state["messages"].append({
                "role": "assistant",
                "content": response.content
            })

            # 保存记忆上下文到状态
            if "memory_context" not in state or not state["memory_context"]:
                from agent.state import MemoryContext
                state["memory_context"] = MemoryContext(session_id=session_id, user_id=user_id)

            state["memory_context"].relevant_memories = relevant_memories

            return state

        except Exception as e:
            error_msg = f"QA Agent 执行失败: {str(e)}"
            self._log(error_msg, "error")
            state["error"] = error_msg
            state["messages"] = state.get("messages", [])
            state["messages"].append({
                "role": "assistant",
                "content": f"抱歉，我暂时无法回答这个问题。\n错误：{str(e)}"
            })
            return state



    async def execute_stream(self, state: Dict[str, Any]) -> AsyncIterator[str]:
        """流式执行 - 用于实时输出"""
        try:
            query = state.get("current_query", "")
            if not query:
                yield "询问不可以是空的哦>w<"
                return

            # 构建消息（带记忆）
            messages = self._build_messages_with_memory(state, query)

            # 流式调用LLM
            full_response = ""
            async for chunk in self.llm.astream(messages):
                content = chunk.content
                full_response += content
                yield content  # 实时输出每个chunk

            # 保存完整响应到状态
            if "messages" not in state:
                state["messages"] = []
            state["messages"].append({
                "role": "assistant",
                "content": full_response
            })

            self._log(f"流式回答了问题: {query[:100]}...")

        except Exception as e:
            error_msg = f"QA Agent 执行失败: {str(e)}"
            self._log(error_msg, "error")
            yield "对不起TvT，现在好像回答不上这个问题。但是没关系，请等一下，我更新一下知识库，一下就好哦。"

    def _build_messages_with_memory(self, state: Dict[str, Any], query: str) -> list:
        """构建消息，集成长期记忆"""
        # 获取历史对话
        messages = self._format_messages(state)

        # 集成长期记忆
        memory_context = state.get("memory_context")
        enhanced_query = query

        if memory_context:
            # 获取相关记忆
            relevant_memories = memory_context.get("relevant_memories", [])
            if relevant_memories:
                memory_text = "\n\n相关历史记忆:\n"
                for mem in relevant_memories[:3]:
                    content = mem.get('content', '') if isinstance(mem, dict) else str(mem)
                    memory_text += f"- {content[:100]}\n"
                enhanced_query = memory_text + f"\n 用户问题：{query}"
                self._log(f"集成了 {len(relevant_memories)} 条相关记忆")

        messages.append({"role": "user", "content": enhanced_query})
        return messages