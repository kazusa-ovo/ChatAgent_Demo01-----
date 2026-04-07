# memory/vector_store.py - 使用 OpenAI Embeddings

import chromadb
from chromadb.config import Settings
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from typing import List, Dict, Any, Optional
from utils.config import Config
import uuid
import datetime
import os


class VectorMemory:
    """基于Chroma的向量记忆系统 - 使用 OpenAI Embeddings"""

    def __init__(self, persist_directory: str = None):
        self.persist_directory = persist_directory or Config.CHROMA_CONFIG["persist_directory"]
        self.collection_name = Config.CHROMA_CONFIG["collection_name"]

        # ✅ 使用 OpenAI Embeddings（不需要额外安装 torch/transformers）
        self.embeddings = OpenAIEmbeddings(
            model=Config.CHROMA_CONFIG["embedding_model"],
            openai_api_key=Config.LLM_CONFIG["api_key"],
            base_url=Config.LLM_CONFIG.get("base_url")
        )

        # 确保目录存在
        os.makedirs(self.persist_directory, exist_ok=True)

        # 初始化 Chroma 客户端
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )

        # 创建或获取向量存储
        self.vectorstore = Chroma(
            client=self.client,
            collection_name=self.collection_name,
            embedding_function=self.embeddings
        )

        print(f"✅ 向量记忆系统初始化成功，存储路径: {self.persist_directory}")

    def add_memory(self, text: str, metadata: Dict[str, Any]) -> str:
        """添加记忆到向量数据库"""
        memory_id = str(uuid.uuid4())

        # 添加时间戳
        metadata.update({
            "id": memory_id,
            "timestamp": metadata.get("timestamp", datetime.datetime.now().isoformat()),
            "type": metadata.get("type", "conversation")
        })

        # 添加到向量存储
        self.vectorstore.add_texts(
            texts=[text],
            metadatas=[metadata],
            ids=[memory_id]
        )

        print(f"💾 记忆已保存: {text[:50]}... (ID: {memory_id[:8]})")
        return memory_id

    def search_memories(self, query: str, k: int = 5, filter: Dict = None) -> List[Dict]:
        """搜索相关记忆"""
        try:
            # 使用 OpenAI embeddings 进行搜索
            results = self.vectorstore.similarity_search_with_score(
                query,
                k=k,
                filter=filter
            )

            memories = []
            for doc, score in results:
                memories.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "relevance_score": float(score),
                    "similarity": 1 / (1 + score) if score > 0 else 1.0
                })

            return memories
        except Exception as e:
            print(f"⚠️ 记忆搜索失败: {e}")
            return []

    def delete_memory(self, memory_id: str):
        """删除指定记忆"""
        try:
            self.vectorstore.delete(ids=[memory_id])
            print(f"🗑️ 记忆已删除: {memory_id}")
        except Exception as e:
            print(f"⚠️ 删除失败: {e}")

    def delete_session_memories(self, session_id: str):
        """删除会话的所有记忆"""
        try:
            results = self.vectorstore.get(where={"session_id": session_id})
            if results["ids"]:
                self.vectorstore.delete(ids=results["ids"])
                print(f"🗑️ 已删除会话 {session_id} 的 {len(results['ids'])} 条记忆")
        except Exception as e:
            print(f"⚠️ 删除会话记忆失败: {e}")

    def get_memory_count(self, session_id: str = None) -> int:
        """获取记忆数量"""
        try:
            if session_id:
                results = self.vectorstore.get(where={"session_id": session_id})
            else:
                results = self.vectorstore.get()
            return len(results.get("ids", []))
        except:
            return 0

    def clear_all(self):
        """清空所有记忆（慎用）"""
        try:
            # 获取所有 ID 并删除
            results = self.vectorstore.get()
            if results["ids"]:
                # 分批删除
                batch_size = 100
                for i in range(0, len(results["ids"]), batch_size):
                    batch = results["ids"][i:i + batch_size]
                    self.vectorstore.delete(ids=batch)
                print(f"⚠️ 已清空 {len(results['ids'])} 条记忆")
        except Exception as e:
            print(f"⚠️ 清空失败: {e}")