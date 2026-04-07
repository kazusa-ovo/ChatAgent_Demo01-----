from agent.agents.base_agent import BaseAgent
from typing import Dict, Any, AsyncIterator, List
from utils.config import Config
import json

class PlanningAgent(BaseAgent):
    """规划Agent - 负责复杂任务的分解和规划"""
    def __init__(self,**kwargs):
        super().__init__(
            name="PlanningAgent",
            system_prompt="""
            你是规划专家，擅长将复杂任务分解为可执行的步骤。
            你的能力：
            1. 理解用户的长期目标或复杂任务
            2. 将任务分解为合理的步骤
            3. 为每个步骤提供时间预估
            4. 给出具体的执行建议
            5. 识别任务之间的依赖关系

            输出格式建议：
            - 使用清晰的标题和编号
            - 为每个步骤添加时间预估
            - 提供可操作的具体建议
            - 最后给出总结或鼓励

            请友好、专业地回答用户。""",
            **kwargs
        )

    def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """执行规划任务"""
        try:
            query = state.get("current_query")
            if not query:
                raise ValueError("任务描述不可以是空的TvT")

            plan = self._generate_plan(query)

            if "messages" not in state:
                state["messages"] = []
            state["messages"].append(
                {"role": "assistant",
                 "content": plan}
            )
            state["context"]["plan"] = plan
            self._log(f"规划完成: {query[:100]}...")
            return state

        except Exception as e:
            error_msg = f"Planning Agent 执行失败: {str(e)}"
            self._log(error_msg, "error")
            state["error"] = error_msg
            state["messages"] = state.get("messages", [])
            state["messages"].append({
                "role": "assistant",
                "content": f"规划时出现问题：{str(e)}\n 可以的话，请提供更清晰一点的任务描述。"
            })
            return state


    def _generate_plan(self, task: str) -> str:
        """生成任务规划"""
        prompt = f"""
        请为以下任务制定详细的执行计划:
        任务：{task}
        请按以下格式输出:
        ## 任务分析
        [简要分析任务的核心目标和难点]
        ## 执行计划
        | 步骤 | 行动 | 预估时间 | 备注 |
        |------|------|----------|------|
        | 1 | [具体行动] | [时间] | [注意事项] |
        | 2 | [具体行动] | [时间] | [注意事项] |
        | ... | ... | ... | ... |
        ## 建议与提示                      
        - [重要建议1]
        - [重要建议2]
        ## 预期成果
        [完成后的预期效果]
        请生成计划:
        """
        response = self.llm.invoke(prompt)
        return response.content


    async def execute_stream(self, state: Dict[str, Any]) -> AsyncIterator[str]:
        """流式生成规划"""
        try:
            query = state.get("current_query","")
            if not query:
                yield "任务描述不能为空TvT"
                return
            yield "规划任务中>w<..."

            prompt = f"""
            请为以下任务制定详细的执行计划：
            
            任务：{query}
            
            请用清晰的结构输出计划（使用标题、列表等格式）：
            1. 任务分析
            2. 分步骤计划
            3. 时间预估
            4. 建议提示
            """
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ]
            full_response = ""
            async for chunk in self.llm.astream(messages):
                full_response += chunk.content
                yield chunk.content

            if "messages" not in state:
                state["messages"] = []
            state["messages"].append({
                "role": "assistant",
                "content": full_response
            })

        except Exception as e:
            error_msg = f"规划失败: {str(e)}"
            self._log(error_msg, "error")
            yield f"{error_msg}"







