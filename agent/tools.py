from langchain.tools import tool
from typing import Dict,List,Any
from utils.config import Config

try:
    from duckduckgo_search import DDGS
    DDGS_AVAILABLE = True
except ImportError:
    DDGS_AVAILABLE = False
    print("duckduckgo-search 未安装，搜索功能将受限")

try:
    from tavily import TavilyClient
    TAVILY_AVAILABLE = True
except ImportError:
    TAVILY_AVAILABLE = False
    print("tavily-python 未安装，搜索功能将受限")



class SearchTools:
    """联网搜索工具集"""

    def __init__(self):
        self.search_engine = Config.SEARCH_CONFIG.get("search_engine", "duckduckgo")
        self.max_results = Config.SEARCH_CONFIG.get("max_results", 5)

    def web_search(self, query: str) -> str:
        """联网搜索实时信息
                Args:
                    query: 搜索关键词
                Returns:
                    格式化的搜索结果
        """
        try:
            print(f"使用搜索引擎: {self.search_engine}")

            if self.search_engine == "duckduckgo":
                results = self._duckduckgo_search(query)
            elif self.search_engine == "tavily":
                results = self._tavily_search(query)
            else:
                results = self._mock_search(query)

            return self._format_results(results)

        except Exception as e:
            print(f"搜索失败: {e}")
            return f"搜索暂时不可用: {str(e)}"

    def _tavily_search(self, query: str) -> List[Dict]:
        """Tavily搜索"""
        if not TAVILY_AVAILABLE:
            return [{"title": "Tavily未安装", "content": "请安装 tavily-python", "url": ""}]

        try:
            client = TavilyClient(api_key=Config.SEARCH_CONFIG["tavily_api_key"])
            response = client.search(
                query=query,
                search_depth="basic",
                max_results=self.max_results
            )
            return response.get("results", [])

        except Exception as e:
            return [{"title": "搜索错误", "content": str(e), "url": ""}]

    def _duckduckgo_search(self, query: str) -> List[Dict]:
        """DuckDuckGo搜索"""
        if not DDGS_AVAILABLE:
            return [{"title": "duckduckgo-search未安装", "content": "请安装 duckduckgo-search", "url": ""}]
        try:
            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=self.max_results):
                    results.append({
                        "title": r.get("title", ""),
                        "content": r.get("body", ""),
                        "url": r.get("href", "")
                    })
            return results

        except Exception as e:
            return [{"title": "搜索错误", "content": str(e), "url": ""}]

    def _format_results(self, results: List[Dict]) -> str:
        """格式化搜索结果"""
        if not results:
            return "好像找不到什么有用的结果呢。"

        # 检查是否是错误结果
        if len(results) == 1 and results[0].get("title") in ["Tavily未安装", "duckduckgo-search未安装", "搜索错误"]:
            return f"{results[0]['content']}"

        formatted = f"搜索结果（共 {len(results)} 条）：\n\n"

        for i, result in enumerate(results, 1):
            title = result.get('title', '无标题')
            content = result.get('content', '无内容')[:200]
            url = result.get('url', '')

            formatted += f"{i}. **{title}**\n"
            formatted += f"   {content}...\n"
            if url:
                formatted += f"{url}\n"
            formatted += "\n"

        return formatted

    def _mock_search(self, query: str) -> List[Dict]:
        """模拟搜索（开发测试用）"""
        return [{
            "title": f"关于 '{query}' 的搜索结果（模拟）",
            "content": f"这是模拟的搜索结果。实际使用时请配置搜索引擎。\n关键词：{query}",
            "url": "https://example.com"
        }]





