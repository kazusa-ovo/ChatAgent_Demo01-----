from typing import List,Dict,Any,Optional,Annotated,TypedDict,Literal
from langgraph.graph.message import add_messages
from dataclasses import dataclass
from typing import TypedDict
import json
from datetime import datetime
from copy import deepcopy

@dataclass
class MemoryContext:
    """记忆上下文"""
    relevant_memories: List[Dict[str, Any]] = None
    user_preferences: Dict[str, Any] = None
    past_interactions: List[str] = None
    session_id: Optional[str] = "default"
    user_id: Optional[str] = "default"
    last_updated: Optional[str] = None

    def __post_init__(self):
        """初始化后设置默认值"""
        if self.relevant_memories is None:
            self.relevant_memories = []
        if self.user_preferences is None:
            self.user_preferences = {}
        if self.past_interactions is None:
            self.past_interactions = []
        if self.last_updated is None:
            self.last_updated = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "relevant_memories": self.relevant_memories,
            "user_preferences": self.user_preferences,
            "past_interactions": self.past_interactions,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "last_updated": self.last_updated
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MemoryContext":
        return cls(
            relevant_memories=data.get("relevant_memories", []),
            user_preferences=data.get("user_preferences", {}),
            past_interactions=data.get("past_interactions", []),
            session_id=data.get("session_id"),
            user_id=data.get("user_id"),
            last_updated=data.get("last_updated")
        )


class AgentStep(TypedDict):
    agent: Literal["qa", "search", "planning", "code"]
    reason: str
    timestamp: int

class AgentState(TypedDict, total=False):
    """增强版Agent状态 - total=False 表示所有字段可选"""
    # 消息历史
    messages : Annotated[List[Dict[str,Any]],add_messages]
    # 当前任务
    current_query : str
    task_type : Literal["qa","search","planning","code",""]
    # Agent协作
    current_agent : str
    agent_history : List[AgentStep]
    sub_tasks : List[Dict[str,Any]]
    # 记忆
    memory_context : Optional[MemoryContext]
    long_term_memory_ids : List[str]
    # 会话ID
    session_id: str
    user_id: str
    # 上下文
    context : Dict[str,Any]
    search_results: Optional[List[Dict[str,Any]]]
    # 控制流
    next_action : Literal["continue","end","error"]
    iteration : int
    error : Optional[str]


def validate_state(state: AgentState) -> bool:
    """验证状态完整性"""
    required_fields = ["messages", "current_query"]
    for field in required_fields:
        if field not in state:
            raise ValueError(f"缺少必要字段: {field}")

    if state.get("iteration", 0) > 100:
        raise ValueError("迭代次数超过限制")

    return True

def copy_state(state: AgentState) -> AgentState:
    """深拷贝状态，避免引用问题"""
    return deepcopy(state)

def create_initial_state(query: str, session_id: str = "default", user_id: str = "default") -> AgentState:
    """创建初始状态（带记忆支持）"""
    return {
        "messages": [{"role": "user", "content": query}],
        "current_query": query,
        "task_type": "",
        "current_agent": "",
        "agent_history": [],
        "sub_tasks": [],
        "memory_context": MemoryContext(session_id=session_id, user_id=user_id),
        "long_term_memory_ids": [],
        "session_id": session_id,
        "user_id": user_id,
        "context": {},
        "search_results": None,
        "next_action": "",
        "iteration": 0,
        "error": None
    }




