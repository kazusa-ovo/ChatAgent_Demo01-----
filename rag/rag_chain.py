from typing import List, Dict, Any
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.document_loader import DocumentLoader
from utils.config import Config
import os

class RAGChain:
    """RAG链 - 整合文档加载、分割、存储和检索"""
    def __init__(self):
        self.persist_directory = "./data/rag_db"
        
        self.embeddings = OpenAIEmbeddings(
            model=Config.CHROMA_CONFIG["embedding_model"],
            openai_api_key=Config.LLM_CONFIG["api_key"],
            base_url=Config.LLM_CONFIG.get("base_url")
        )
        self.vectorstore = None
        self._init_vectorstore()

    def _init_vectorstore(self):
        """初始化向量存储"""
        if os.path.exists(self.persist_directory):
            try:
                self.vectorstore = Chroma(
                    persist_directory=self.persist_directory,
                    embedding_function=self.embeddings
                )
                print(f"加载已有RAG数据库: {self.persist_directory}")

            except Exception as e:
                self.vectorstore = None
                print(e)

    def load_documents(self, file_paths: List[str]) -> Dict[str, Any]:
        """加载文档到向量存储"""
        results = {"success": [], "failed": [], "chunk_count": 0}

        loader = DocumentLoader()
        all_documents = []

        for path in file_paths:
            try:
                documents = loader.load(path)
                all_documents.extend(documents)
                results["success"].append(path)
            except Exception as e:
                results["failed"].append({"path": path, "error": str(e)})

        if not all_documents:
            return results

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.RAG_CONFIG.get("chunk_size", 500),
            chunk_overlap=Config.RAG_CONFIG.get("chunk_overlap", 50),
            separators=Config.RAG_CONFIG.get("separators", ["\n\n", "\n", "。", "！", "？"])
        )
        chunks = splitter.split_documents(all_documents)

        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )

        results["chunk_count"] = len(chunks)
        print(f"成功加载 {len(chunks)} 个文档块")
        return results
    
    def retrieve(self, query: str, k: int = 3) -> str:
        """检索相关文档"""
        if not self.vectorstore:
            return "暂无文档知识库，请先上传文档"
        try:
            results = self.vectorstore.similarity_search(query, k=k)
            if not results:
                return "未找到相关文档。"
            
            context = "\n\n---\n\n".join([doc.page_content for doc in results])
            return context

        except Exception as e:
            print(f"检索失败: {e}")
            return f"检索出错: {str(e)}"

    def get_document_count(self) -> int:
        """获取文档数量"""
        if not self.vectorstore:
            return 0

        try:
            return self.vectorstore._collection.count()

        except Exception as e:
            print(f"获取文档数量失败: {e}")
            return 0

    def clear(self):
        """清空知识库"""
        if self.vectorstore:
            try:
                self.vectorstore.delete_collection()
                print("知识库已清空")

            except Exception as e:
                print(f"清空知识库失败: {e}")


        self.vectorstore = None
            
                
        
            

























