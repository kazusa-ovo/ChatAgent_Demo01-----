from agent.tools import SearchTools
from agent.agents.base_agent import BaseAgent
from typing import Dict, Any, AsyncIterator
from utils.config import Config

class SearchAgent(BaseAgent):
    """联网搜索Agent - 支持实时信息查询"""
    def __init__(self,**kwargs):
        super().__init__(
            name="search_agent",
            system_prompt="""
            你是搜索专家，负责查找最新的网络信息。
            你的能力：
            1. 理解用户的搜索需求
            2. 使用搜索工具查找相关信息
            3. 整理和总结搜索结果
            4. 提供准确、有用的信息
            注意：
            - 搜索结果可能不完整，要如实告知用户
            - 优先使用官方或权威来源
            - 如果搜索不到，建议用户换个关键词
            - 可以询问用户是否需要更详细的信息

            请友好、尽可能专业地回答用户。
            """,
            **kwargs
        )
        self.search_tools = SearchTools()

    def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        # """执行搜索任务"""
        try:
            query = state.get("current_query", "")
            if not query:
                raise ValueError("搜索的内容不可以是空的哦")

            # 提取搜索关键词
            search_keywords = self._extract_search_query(query)
            # 调用搜索工具
            search_results = self.search_tools.web_search(search_keywords)
            # 让 LLM 总结搜索结果
            final_response = self._summarize_results(query, search_results)
            # 更新状态
            if "messages" not in state:
                state["messages"] = []
            state["messages"].append(
                {
                    "role": "assistant",
                    "content": final_response
                }
            )
            state["search_results"] = search_results

            self._log(f"搜索完成: {search_keywords[:100]}...")
            return state

        except Exception as e:
            error_msg = f"Search Agent 执行失败: {str(e)}"
            self._log(error_msg, "error")
            state["error"] = error_msg
            state["messages"] = state.get("messages", [])
            state["messages"].append({
                "role": "assistant",
                "content": f"搜索时出现问题：{str(e)}\n要不再试或换个关键词呢。"
            })
            return state

    def _extract_search_query(self, user_query: str) -> str:
        """从用户问题中提取搜索关键词"""
        # 让 LLM 提取关键词
        prompt = f"""
        从以下用户问题中提取搜索关键词，只返回关键词，不要其他内容：
        
        用户问题：{user_query}
        
        搜索关键词：
        """
        response = self.llm.invoke(prompt)
        keywords = response.content.strip()
        # 如果提取失败，使用原查询
        if not keywords or len(keywords) < 2:
            keywords = user_query

        return keywords


    def _summarize_results(self, original_query: str, search_results: str) -> str:
        """让 LLM 总结搜索结果"""
        prompt = f"""
                用户问题：{original_query}

                搜索结果：
                {search_results}

                请根据搜索结果回答用户的问题。要求：
                1. 用简洁、清晰的语言总结
                2. 如果信息充分，直接回答
                3. 如果信息不足，诚实告知并给出建议
                4. 可以补充一些相关背景信息
                5. 用友好的语气

                你的回答：
                """

        response = self.llm.invoke(prompt)
        return response.content

    async def execute_stream(self, state: Dict[str, Any]) -> AsyncIterator[str]:
        """流式执行搜索"""
        try:
            query = state.get("current_query", "")
            if not query:
                yield "都说了搜索内容不能为空的啊喂"      #实时反馈：yield进度提示（搜索中→完成）
                return

            # 提取搜索关键词
            search_keywords = self._extract_search_query(query)
            yield f"正在搜索：{search_keywords}...\n\n"
            # 搜索
            search_results = self.search_tools.web_search(search_keywords)
            yield "搜索完成，整理结果中，等一下下哦>w<...\n\n"
            # 流式生成总结
            prompt = f"""
                    用户问题：{query}

                    搜索结果：
                    {search_results}

                    请根据搜索结果回答用户的问题，要求简洁清晰：
                    """
            messages = [
                {"role": "system", "content": self.system_prompt},  # ✅ system 在前
                {"role": "user", "content": prompt},
            ]

            full_response = ""
            async for chunk in self.llm.astream(messages):
                full_response += chunk.content
                yield chunk.content

            if "messages" not in state:
                state["messages"] = []
            state["messages"].append(
                {
                    "role": "assistant",
                    "content": full_response
                }
            )
            state["search_results"] = search_results


        except Exception as e:
            error_msg = f"搜索过程中出错：{str(e)}"
            self._log(error_msg, level="error")
            yield f"{error_msg}"









































































