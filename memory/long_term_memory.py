from memory.vector_store import VectorMemory
from typing import List, Dict, Any, Optional
import datetime

class LongTermMemory:
    """长期记忆管理器"""

    def __init__(self):
        self.vector_memory = VectorMemory()

    def remember_conversation(self, user_input: str, assistant_response: str, session_id: str,
                              user_id: str = "default"):
        """记住对话"""
        user_memory = f"用户说：{user_input}"
        user_metadata = {
            "type": "user_message",
            "session_id": session_id,
            "user_id": user_id,
            "timestamp": datetime.datetime.now().isoformat()
        }
        self.vector_memory.add_memory(user_memory, user_metadata)

        assistant_memory = f"助手回答：{assistant_response}"
        assistant_metadata = {
            "type": "assistant_message",
            "session_id": session_id,
            "user_id": user_id,
            "timestamp": datetime.datetime.now().isoformat()
        }
        self.vector_memory.add_memory(assistant_memory, assistant_metadata)

    def recall_relevant(self, query: str, session_id: str = None, user_id: str = None, k: int = 5) -> List[Dict]:
        """回忆相关信息"""
        filter_dict = {}
        if session_id:
            filter_dict["session_id"] = session_id
        # 不使用 user_id 避免多字段过滤问题

        return self.vector_memory.search_memories(query, k, filter_dict if filter_dict else None)

    def format_memories_for_context(self, memories: List[Dict], max_memories: int = 3) -> str:
        """格式化记忆为上下文提示"""
        if not memories:
            return ""

        # 按相似度排序
        sorted_memories = sorted(memories, key=lambda x: x.get("similarity", 0), reverse=True)
        relevant = sorted_memories[:max_memories]

        context = "\n\n**相关历史记忆**：\n"
        for i, mem in enumerate(relevant, 1):
            content = mem.get("content", "")
            context += f"{i}. {content}\n"

        return context

    def get_recent_conversations(self, session_id: str, limit: int = 10) -> List[Dict]:
        """获取最近的对话"""
        return self.vector_memory.search_memories("", k=limit, filter={"session_id": session_id})

    def clear_session(self, session_id: str):
        """清除会话的所有记忆"""
        self.vector_memory.delete_session_memories(session_id)