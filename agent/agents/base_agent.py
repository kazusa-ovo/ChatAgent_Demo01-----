from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Callable

from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
import sys
from pathlib import Path

# 确保项目根目录在路径中
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from utils.config import Config
import logging
import time


class BaseAgent(ABC):
    """Agent基类 - 所有专业Agent的抽象基类"""
    def __init__(
            self,
            name: str,
            system_prompt: str,
            verbose: Optional[bool] = None,
            callback: Optional[Callable] = None
    ):
        self.name = name
        self.system_prompt = system_prompt
        self.verbose = verbose if verbose is not None else Config.AGENT_CONFIG["verbose"]
        self.callback = callback

        # 初始化LLM
        self.llm = ChatOpenAI(**Config.LLM_CONFIG)

        # 设置日志
        self.logger = logging.getLogger(f"agent.{name}")
        if not self.logger.handlers and self.verbose:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
            self.logger.addHandler(handler)

    @abstractmethod
    def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """执行Agent任务 - 子类必须实现"""
        pass

    def _format_messages(self, state: Dict[str, Any]) -> List[Dict[str, str]]:
        """格式化消息（带错误处理）"""
        try:
            messages = [{"role": "system", "content": self.system_prompt}]

            # 安全获取消息
            state_messages = state.get("messages", [])
            if isinstance(state_messages, list):
                messages.extend(state_messages)

            return messages
        except Exception as e:
            if self.verbose:
                self.logger.error(f"消息格式化错误: {e}")
            return [{"role": "system", "content": self.system_prompt}]

    def _log(self, message: str, level: str = "info"):
        """记录日志"""
        if self.verbose:
            getattr(self.logger, level)(message)

    def _notify(self, message: str):
        """通知回调"""
        if self.callback:
            self.callback(message)

    def _extract_message_content(self, messages: List) -> List[Dict[str, str]]:
        """将 Message 对象转换为字典格式"""
        formatted = []
        for msg in messages:
            if hasattr(msg, 'content'):
                # Message 对象
                role = "user" if isinstance(msg, HumanMessage) else "assistant" if isinstance(msg,AIMessage) else "system"
                formatted.append({"role": role, "content": msg.content})
            elif isinstance(msg, dict):
                # 已经是字典
                formatted.append(msg)
        return formatted