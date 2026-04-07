from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from typing import Dict, Any
from agent.state import AgentState, create_initial_state
from agent.agents.qa_with_memory import QAAgent
from agent.agents.code_agent import CodeAgent
from agent.agents.search_agent import SearchAgent
from agent.agents.planning_agent import PlanningAgent
from agent.agents.rag_agent import RAGAgent  # 添加 RAG Agent
from memory.long_term_memory import LongTermMemory
from utils.config import Config


class SupervisorWithMemory:
    """带长期记忆的监督者Agent"""

    def __init__(self, verbose: bool = None, session_id: str = None, user_id: str = None):
        self.verbose = verbose if verbose is not None else Config.AGENT_CONFIG["verbose"]
        self.session_id = session_id or Config.SESSION_CONFIG["default_session_id"]
        self.user_id = user_id or Config.SESSION_CONFIG["default_user_id"]
        self.llm = ChatOpenAI(**Config.LLM_CONFIG)
        self.memory = LongTermMemory()

        # 初始化Agent
        self.agents = {
            "qa": QAAgent(verbose=self.verbose),
            "code": CodeAgent(verbose=self.verbose),
            "search": SearchAgent(verbose=self.verbose),
            "planning": PlanningAgent(verbose=self.verbose),
            "rag": RAGAgent(verbose=self.verbose)
        }

        self.graph = self._build_graph()

        if self.verbose:
            print(f"Supervisor 初始化完成")
            print(f"Session ID: {self.session_id}")
            print(f"User ID: {self.user_id}")

    def _build_graph(self):
        """构建工作流"""
        workflow = StateGraph(AgentState)

        workflow.add_node("supervisor", self._supervisor_node)
        workflow.add_node("qa_agent", self._qa_node)
        workflow.add_node("code_agent", self._code_node)
        workflow.add_node("search_agent", self._search_node)
        workflow.add_node("planning_agent", self._planning_node)
        workflow.add_node("rag_agent", self._rag_node)

        workflow.set_entry_point("supervisor")

        workflow.add_conditional_edges(
            "supervisor",
            self._route_to_agent,
            {
                "qa": "qa_agent",
                "code": "code_agent",
                "search": "search_agent",
                "planning": "planning_agent",
                "rag": "rag_agent",
                "end": END
            }
        )

        for agent in ["qa_agent", "code_agent", "search_agent", "planning_agent", "rag_agent"]:
            workflow.add_edge(agent, "supervisor")

        return workflow.compile()

    def _supervisor_node(self, state: AgentState) -> AgentState:
        """监督者决策节点"""
        messages = state.get("messages", [])
        last_message = messages[-1] if messages else None

        if last_message:
            if hasattr(last_message, 'content'):
                last_message_content = last_message.content
            else:
                last_message_content = last_message.get("content", "")
        else:
            last_message_content = ""

        iteration = state.get("iteration", 0)

        # 检查是否应该结束
        if self._should_end(state):
            state["next_action"] = "end"
            return state

        # 决策 prompt
        prompt = f"""根据用户需求选择最合适的Agent。
        用户消息：{last_message_content}
        当前迭代：{iteration}

        可选Agent及职责：
        - qa: 常识问答、一般知识问题
        - code: 数学计算、代码生成、编程问题
        - search: 需要联网搜索实时信息
        - planning: 复杂任务规划、学习计划
        - rag: 基于文档的知识问答（需要查询特定文档内容）

        请只返回Agent名称（qa/code/search/planning/rag）：
        """

        response = self.llm.invoke(prompt)
        selected_agent = response.content.strip().lower()

        # 验证返回的agent名称
        if selected_agent not in ["qa", "code", "search", "planning", "rag"]:
            selected_agent = "qa"

        state["current_agent"] = selected_agent
        state["iteration"] = iteration + 1
        state["next_action"] = selected_agent

        if self.verbose:
            print(f"Supervisor 选择: {selected_agent}")

        return state

    def _should_end(self, state: AgentState) -> bool:
        """判断是否应该结束"""
        messages = state.get("messages", [])
        iteration = state.get("iteration", 0)

        if iteration >= Config.AGENT_CONFIG["max_iterations"]:
            return True

        if messages:
            last_msg = messages[-1]
            is_assistant = False
            if hasattr(last_msg, 'content'):
                from langchain_core.messages import AIMessage
                is_assistant = isinstance(last_msg, AIMessage)
            else:
                is_assistant = last_msg.get("role") == "assistant"

            if is_assistant and iteration > 0:
                return True

        return False

    def _route_to_agent(self, state: AgentState) -> str:
        next_agent = state.get("next_action", "end")
        if state.get("iteration", 0) >= Config.AGENT_CONFIG["max_iterations"]:
            return "end"
        return next_agent if next_agent != "end" else "end"

    def _qa_node(self, state: AgentState) -> AgentState:
        if self.verbose:
            print("调用 QA Agent...")
        return self.agents["qa"].execute(state)

    def _code_node(self, state: AgentState) -> AgentState:
        if self.verbose:
            print("调用 Code Agent...")
        return self.agents["code"].execute(state)

    def _search_node(self, state: AgentState) -> AgentState:
        if self.verbose:
            print("调用 Search Agent...")
        return self.agents["search"].execute(state)

    def _planning_node(self, state: AgentState) -> AgentState:
        if self.verbose:
            print("调用 Planning Agent...")
        return self.agents["planning"].execute(state)

    def _rag_node(self, state: AgentState) -> AgentState:
        """RAG Agent 执行节点"""
        if self.verbose:
            print("调用 RAG Agent...")
        return self.agents["rag"].execute(state)

    def invoke(self, user_input: str) -> Dict[str, Any]:
        """执行对话（使用固定的 session_id）"""
        initial_state = create_initial_state(
            user_input,
            session_id=self.session_id,
            user_id=self.user_id
        )

        result = self.graph.invoke(initial_state)

        # 保存最终对话到记忆
        messages = result.get("messages", [])
        if len(messages) >= 2:
            last_response = messages[-1]
            response_content = last_response.content if hasattr(last_response, 'content') else last_response.get(
                "content", "")
            self.memory.remember_conversation(user_input, response_content, self.session_id, self.user_id)

        return result