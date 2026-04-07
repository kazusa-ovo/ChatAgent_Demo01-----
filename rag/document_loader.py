# rag/document_loader.py - 干净的 Windows 兼容版本

from typing import List
from langchain.schema import Document
import os


class DocumentLoader:
    """支持多种格式的文档加载器 - 完全不依赖 langchain_community"""

    def load(self, file_path: str) -> List[Document]:
        """根据文件类型加载文档"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()

        if ext == '.txt':
            return self._load_text(file_path)
        elif ext == '.md':
            return self._load_markdown(file_path)
        elif ext == '.pdf':
            return self._load_pdf(file_path)
        else:
            raise ValueError(f"不支持的文件类型: {ext}，当前支持 .txt, .md, .pdf")

    def _load_text(self, file_path: str) -> List[Document]:
        """加载文本文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return [Document(page_content=content, metadata={"source": file_path, "type": "text"})]

    def _load_markdown(self, file_path: str) -> List[Document]:
        """加载 Markdown 文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return [Document(page_content=content, metadata={"source": file_path, "type": "markdown"})]

    def _load_pdf(self, file_path: str) -> List[Document]:
        """加载 PDF 文件"""
        try:
            from pypdf import PdfReader
            reader = PdfReader(file_path)
            content = ""
            for page in reader.pages:
                content += page.extract_text()
            return [Document(page_content=content, metadata={"source": file_path, "type": "pdf"})]
        except ImportError:
            raise ImportError("请安装 pypdf: pip install pypdf")

    def load_directory(self, directory_path: str) -> List[Document]:
        """加载目录下的所有文档"""
        all_documents = []
        supported_exts = ['.txt', '.md', '.pdf']

        for filename in os.listdir(directory_path):
            ext = os.path.splitext(filename)[1].lower()
            if ext in supported_exts:
                file_path = os.path.join(directory_path, filename)
                try:
                    docs = self.load(file_path)
                    all_documents.extend(docs)
                    print(f"✅ 加载: {filename}")
                except Exception as e:
                    print(f"⚠️ 加载失败 {filename}: {e}")

        return all_documents