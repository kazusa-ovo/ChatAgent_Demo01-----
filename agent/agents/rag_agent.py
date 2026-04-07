from agent.agents.base_agent import BaseAgent
from typing import Dict, Any, AsyncIterator, List
from rag.rag_chain import RAGChain
from utils.config import Config

class RAGAgent(BaseAgent):
    """RAG Agent - 基于文档的知识问答"""

    def __init__(self, **kwargs):
        super().__init__(
            name="rag_agent",
            system_prompt="""你是文档知识专家，基于提供的文档回答用户问题。
            你的特点：
            1. 只基于文档内容回答问题
            2. 如果文档中没有相关信息，诚实告知用户
            3. 可以引用文档中的原文
            4. 回答要准确、有条理
            请专业、友好地回答用户。""",
            **kwargs
        )
        try:
            self.rag_chain = RAGChain()
            self._log("RAG Agent 初始化成功")
        except Exception as e:
            self._log(f"RAG Agent 初始化失败: {e}", "error")
            self.rag_chain = None


    def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """执行RAG Agent"""
        try:
            query = state.get("current_query", "")
            if not query:
                raise ValueError("查询不能为空不能为空")

            # 检索相关文档
            context = self.rag_chain.retrieve(query)

            # 构建增强提示
            enhanced_prompt = self._build_rag_prompt(query, context)
            # 调用LLM
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": enhanced_prompt}
            ]
            response = self.llm.invoke(messages)

            # 更新状态
            if "messages" not in state:
                state["messages"] = []
            state["messages"].append({"role": "user", "content": response.content})
            state["context"]["rag_results"] = context
            return state

        except Exception as e:
            error_msg = f"RAG Agent 执行失败: {str(e)}"
            self._log(error_msg, level="error")
            state["messages"] = state.get("messages", [])
            state["messages"].append({
                "role": "assistant",
                "content": f"知识库问答出现问题：{str(e)}"
            })
            return state

    def _build_rag_prompt(self, query: str, context: str) -> str:
        """构建RAG提示"""
        return f"""
        请基于以下文档内容回答用户问题。
        【文档内容】
        {context}
        【用户问题】
        {query}
        【回答要求】
        1. 只基于上述文档内容回答
        2. 如果文档中没有相关信息，请说"根据现有文档，无法找到相关信息"
        3. 可以引用文档原文
        4. 回答要简洁准确
        请回答：
        """

    def load_documents(self, file_paths: List[str]):
        """加载文档"""
        return self.rag_chain.load_documents(file_paths)










































