from agent.agents.base_agent import BaseAgent
from typing import Dict, Any
import re
import ast
import subprocess
import sys
from utils.config import Config

class CodeAgent(BaseAgent):
    """代码/计算Agent - 支持数学计算和代码生成"""

    def __init__(self, **kwargs):
        super().__init__(
            name="code_agent",
            system_prompt=Config.SYSTEM_PROMPTS["code_agent"],
            **kwargs
        )

    def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """执行Agent任务"""
        try:
            query = state.get("current_query", "")
            if not query:
                raise ValueError("问题是不可以为空的哦")

            # 处理代码生成、计算和数据分析逻辑
            if self._is_calculation(query):
                result = self._calculate(query)
            else:
                result = self._generate_code(query)

            # 更新状态
            if "messages" not in state:
                state["messages"] = []
            state["messages"].append({
                "role": "assistant",
                "content": result
            })

            self._log(f"Code Agent 处理完成: {query[:100]}...")
            return state

        except Exception as e:
            error_msg = f"Code Agent 执行失败: {str(e)}"
            self._log(error_msg, "error")
            state["error"] = error_msg
            state["messages"] = state.get("messages", [])
            state["messages"].append({
                "role": "assistant",
                "content": f"代码执行出现问题:{str(e)}\n请检查输入是否正确。"
            })
            return state

    def _is_calculation(self, query: str) -> bool:
        """判断是否为计算请求"""
        calculation_keywords = ["计算", "等于", "多少", "+", "-", "*", "/", "×", "÷", "平方", "开方"]
        # 检查是否包含数学表达式
        has_math = re.search(r'[\d\s\+\-\*\/\(\)]+', query)
        return any(kw in query for kw in calculation_keywords) or (has_math and len(has_math.group()) > 3)

    def _calculate(self, query: str) -> str:
        """执行计算 - 安全版本"""
        try:
            # 提取数学表达式
            # 匹配数字、运算符、括号、小数点
            expression_pattern = r'[\d\s\+\-\*\/\(\)\.]+'
            matches = re.findall(expression_pattern, query)

            if not matches:
                return "好像没有运算符或者是表达式呢，如果想要让我帮忙计算的话，还请包含 +、-、*、/ 等运算符哦"

            # 获取最长的匹配作为表达式
            expression = max(matches, key=len).strip()

            # 安全检查：只允许数学运算，不允许函数调用
            allowed_chars = set('0123456789+-*/(). ')
            if not all(c in allowed_chars for c in expression):
                return "抱歉哦，表达式现在还只能包含数字和 +、-、*、/、() 等运算符 (计算函数什么的太费token了所以だめ"

            safe_dict = {"__builtins__": {}}
            result = eval(expression, safe_dict, {})

            # 格式化结果
            if isinstance(result, float):
                # 保留合适的小数位数
                result = round(result, 10)
                if result.is_integer():
                    result = int(result)

            return f"计算结果：\n`{expression} = {result}`"

        except ZeroDivisionError:
            return "除数不能为零啊喂"
        except SyntaxError:
            return "表达式语法好像不太对呢，看看括号什么的是否匹配呢"
        except Exception as e:
            return f"对不起咱是bake,计算失败了：{str(e)}"

    def _generate_code(self, query: str) -> str:
        """使用LLM生成代码"""
        code_prompt = f"""
        你是一个专业的代码专家，负责根据用户需求生成对应的代码。
        请根据以下需求生成Python代码：
        {query}

        要求:
        1. 返回代码，给出简洁的解释
        2. 代码应该可以直接运行
        3. 添加必要的注释
        4. 包含错误处理

        请生成代码:
        """

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": code_prompt}
        ]

        response = self.llm.invoke(messages)

        # 提取代码块
        code = response.content
        # 如果返回了markdown代码块，提取出来
        code_block_match = re.search(r'```python\n(.*?)\n```', code, re.DOTALL)
        if code_block_match:
            code = code_block_match.group(1)

        # 添加执行按钮的提示（用于Streamlit）
        result = f"""**生成代码:**
        {code}
        """
