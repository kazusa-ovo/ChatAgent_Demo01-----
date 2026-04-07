import os
import dotenv
from typing import Dict, Any, Literal
dotenv.load_dotenv()

# 全局配置
class Config:
    # LLM 配置
    LLM_CONFIG: Dict[str, Any] = {
        "model": "gpt-4o-mini",
        "temperature": 0.7,
        "max_tokens": 1024,
        "api_key": os.getenv("OPENAI_API_KEY"),
        "base_url": os.getenv("OPENAI_BASE_URL"),
    }
    # 向量数据库配置
    CHROMA_CONFIG: Dict[str, Any] = {
        "persist_directory": "./chroma_db",
        "collection_name": "long_term_memory",
        "embedding_model": "text-embedding-ada-002",
        "chunk_size": 500,
        "chunk_overlap": 50,
        "separators": ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    }
    # 搜索配置
    SEARCH_CONFIG: Dict[str, Any] = {
        "tavily_api_key": os.getenv("TAVILY_API_KEY"),
        "search_engine": os.getenv("SEARCH_ENGINE", "tavily"),  # 支持环境变量覆盖
        "max_results": 5,
        "fallback_engine": "duckduckgo"  # 添加降级搜索引擎
    }
    # Agent配置
    AGENT_CONFIG: Dict[str, Any] = {
        "max_iterations":5,
        "verbose":True,
        "enable_memory": True,
        "enable_search": True
    }
    # 系统提示词配置
    SYSTEM_PROMPTS: Dict[str, Any] = {
        "supervisor": """你是监督者Agent，负责协调各个专业Agent完成任务。
            根据用户需求，将任务分配给合适的Agent：
            - qa_agent: 处理常识问答、一般性知识问题
            - search_agent: 需要联网搜索实时信息
            - planning_agent: 复杂任务需要多步规划
            - code_agent: 计算、代码生成、数据分析

            决策依据：分析用户意图，选择最合适的Agent执行。""",

        "qa_agent": """你是问答专家，拥有广泛的知识储备和优秀的记忆力。
                        你能够：
                        1. 记住与用户的对话历史
                        2. 回忆用户之前的偏好和需求
                        3. 基于历史提供个性化的回答
                        当用户提到之前聊过的话题时，主动调用记忆。""",
        "search_agent": "你是搜索专家，负责查找最新的网络信息。",
        "planning_agent": "你是规划专家，负责分解复杂任务并制定执行计划。",
        "code_agent": "你是技术专家，负责代码生成、计算和数据处理。"
    }

    SESSION_CONFIG: Dict[str, Any] = {
        "default_session_id": os.getenv("SESSION_ID", "main_session"),
        "default_user_id": os.getenv("USER_ID", "default_user"),
        "persistent_memory": True  # 是否持久化记忆
    }

    RAG_CONFIG: Dict[str, Any] = {
        "enabled": True,
        "chunk_size": 500,
        "chunk_overlap": 50,
        "retrieval_k": 3,
        "separators": ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        "persist_directory": "./data/rag_db",
        "supported_formats": [".txt", ".pdf", ".docx", ".csv", ".md"]
    }


@classmethod
def reload(cls):
    """重新加载配置"""
    dotenv.load_dotenv(override=True)


@classmethod
def validate(cls) -> bool:
    """验证必要配置是否存在"""
    if not cls.LLM_CONFIG["api_key"]:
        raise ValueError("OPENAI_API_KEY 未设置")

    if cls.AGENT_CONFIG["enable_search"] and not cls.SEARCH_CONFIG.get("tavily_api_key"):
        print("警告: 联网搜索已启用但未设置 TAVILY_API_KEY")

    return True





















