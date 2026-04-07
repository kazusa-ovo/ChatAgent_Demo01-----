ChatAgent_Demo01总结文档：

1.简述:

基于langgraph和streamlit的多agent协助系统，支持长期记忆，联网搜索，RAG知识库问答，代码生成和任务规划等功能。

2.核心特性：

多agent协作：5个专业Agent协同工作，智能路由分发任务

长期记忆：基于chroma向量数据库，支持跨会话记忆

联网搜索：集成Tavily/DuckDuckGo，实时获取最新信息

RAG知识库：支持TXT/MD/PDF文档，智能检索增强生成

代码生成：数学计算、代码生成、技术问题解答

任务规划：复杂任务分解、学习计划制定

多轮对话：上下文理解，连贯对话体验

Web界面：Streamlit构建，美观易用

```
ChatAgent_Demo01/
├── app.py # Streamlit Web界面
├── .env # 环境变量配置
├── requirements.txt # 依赖列表
│
├── agent/ # Agent核心模块
│ ├── init.py
│ ├── state.py # 状态定义
│ ├── supervisor.py # 监督者Agent
│ ├── tools.py # 搜索工具集
│ │
│ └── agents/ # 专业Agent
│ ├── base_agent.py # Agent基类
│ ├── qa_with_memory.py # 问答Agent（带记忆）
│ ├── code_agent.py # 代码/计算Agent
│ ├── search_agent.py # 搜索Agent
│ ├── planning_agent.py # 规划Agent
│ └── rag_agent.py # RAG知识库Agent
│
├── memory/ # 记忆系统
│ ├── vector_store.py # Chroma向量存储
│ └── long_term_memory.py # 长期记忆管理
│
├── rag/ # RAG系统
│ ├── document_loader.py # 文档加载器
│ ├── rag_chain.py # RAG链
│ └── retriever.py # 检索器
│
├── utils/ # 工具模块
│ ├── config.py # 配置管理
│ └── logger.py # 日志系统
│
├── chroma_db/ # 长期记忆向量库
├── data/ # 数据目录
│ ├── documents/ # 上传文档
│ └── rag_db/ # RAG向量库
│
└── testOfAll.py # 完整测试脚本
```

3.组件详解：

3.1. Supervisor Agent (监督者)：

功能：作为系统大脑，负责识别意图和任务路由

实现原理：

- 使用langgraph构建状态图工作流
- 分析用户输入，选择合适的专业agent
- 管理多轮对话流程，防止无限循环
- 集成长期记忆，保持对话连续性

核心代码：

```python
# 初始化
def __init__(self, verbose: bool = None, session_id: str = None, user_id: str = None):
    self.verbose = verbose if verbose is not None else Config.AGENT_CONFIG["verbose"]
    self.session_id = session_id or Config.SESSION_CONFIG["default_session_id"]
    self.user_id = user_id or Config.SESSION_CONFIG["default_user_id"]
    self.memory = LongTermMemory()
    
    self.agents = {
        "qa": QAAgent(verbose=self.verbose),
        "code": CodeAgent(verbose=self.verbose),
        "search": SearchAgent(verbose=self.verbose),
        "planning": PlanningAgent(verbose=self.verbose),
        "rag": RAGAgent(verbose=self.verbose)
    }
    
    self.graph = self._build_graph()
```

```py
# 构建工作流
def _build_graph(self):
    workflow = StateGraph(AgentState)
    
    # 添加节点
    workflow.add_node("supervisor", self._supervisor_node)
    for agent in ["qa_agent", "code_agent", "search_agent", "planning_agent", "rag_agent"]:
        workflow.add_node(agent, getattr(self, f"_{agent.split('_')[0]}_node"))
    
    # 条件路由
    workflow.add_conditional_edges("supervisor", self._route_to_agent, {...})
    
    # Agent返回监督者
    for agent in ["qa_agent", "code_agent", "search_agent", "planning_agent", "rag_agent"]:
        workflow.add_edge(agent, "supervisor")
    
    return workflow.compile()
```

```py
# 决策核心
def _supervisor_node(self, state: AgentState) -> AgentState:
    prompt = f"""根据用户需求选择最合适的Agent。
    用户消息：{last_message_content}
    可选Agent：qa/code/search/planning/rag"""
    
    response = self.llm.invoke(prompt)
    selected_agent = response.content.strip().lower()
    
    state["current_agent"] = selected_agent
    state["iteration"] += 1
    return state
```

```py
# 执行入口
def invoke(self, user_input: str) -> Dict[str, Any]:
    initial_state = create_initial_state(user_input, self.session_id, self.user_id)
    result = self.graph.invoke(initial_state)
    
    # 保存到长期记忆
    self.memory.remember_conversation(user_input, response_content, self.session_id, self.user_id)
    
    return result
```

3.2.Code Agent代码专家：

功能：数学计算，代码生成，技术问题解答

实现原理：

- 直接调用LLM处理计算和代码
- 支持流式输出

核心代码：

```python
# 初始化
def __init__(self, **kwargs):
    super().__init__(
        name="code_agent",
        system_prompt="""你是代码和计算专家...""",
        **kwargs
    )
```

```py
#同步执行
def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
    query = state.get("current_query", "")
    messages = self._format_messages(state)
    messages.append({"role": "user", "content": query})
    
    response = self.llm.invoke(messages)
    
    state["messages"].append({
        "role": "assistant",
        "content": response.content
    })
    return state
```

```py
# 流式执行
async def execute_stream(self, state: Dict[str, Any]) -> AsyncIterator[str]:
    messages = self._format_messages(state)
    messages.append({"role": "user", "content": query})
    
    async for chunk in self.llm.astream(messages):
        content = chunk.content
        yield content
```

```py
# 错误处理except Exception as e:
    self._log(error_msg, level="error")
    state["error"] = error_msg
    state["messages"].append({
        "role": "assistant",
        "content": f"抱歉，处理过程中出现问题了：{str(e)}"
    })
    return state
```

3.3.QA Agent 问答专家

功能：回答常识性问题，提供知识问答服务。

实现原理：

- 调用 OpenAI GPT 模型
- 集成长期记忆，回忆用户偏好
- 支持多轮对话上下文

核心代码：

```python
# 初始化
def __init__(self, **kwargs):
    super().__init__(name="qa_agent", system_prompt=Config.SYSTEM_PROMPTS["qa_agent"], **kwargs)
    self.memory = LongTermMemory()
```

```python
# 同步执行
def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
    query = state.get("current_query", "")
    session_id = state.get("session_id", "default")
    user_id = state.get("user_id", "default")
    
    # 召回相关记忆
    relevant_memories = self.memory.recall_relevant(query, session_id=session_id, user_id=user_id, k=3)
    
    # 构建带记忆的查询
    memory_context = self.memory.format_memories_for_context(relevant_memories)
    enhanced_query = f"{memory_context}\n\n用户问题：{query}" if memory_context else query
    
    # 调用LLM
    messages = self._format_messages(state)
    messages.append({"role": "user", "content": enhanced_query})
    response = self.llm.invoke(messages)
    
    # 保存对话到记忆
    self.memory.remember_conversation(query, response.content, session_id, user_id)
    
    # 更新状态
    state["messages"].append({"role": "assistant", "content": response.content})
    state["memory_context"].relevant_memories = relevant_memories
    
    return state
```

```python
# 流式执行
async def execute_stream(self, state: Dict[str, Any]) -> AsyncIterator[str]:
    query = state.get("current_query", "")
    messages = self._build_messages_with_memory(state, query)
    
    full_response = ""
    async for chunk in self.llm.astream(messages):
        content = chunk.content
        full_response += content
        yield content
    
    state["messages"].append({"role": "assistant", "content": full_response})
```

```python
# 构建带记忆的消息
def _build_messages_with_memory(self, state: Dict[str, Any], query: str) -> list:
    messages = self._format_messages(state)
    
    memory_context = state.get("memory_context")
    if memory_context and memory_context.get("relevant_memories"):
        memory_text = "\n\n相关历史记忆:\n"
        for mem in memory_context["relevant_memories"][:3]:
            memory_text += f"- {mem.get('content', '')[:100]}\n"
        enhanced_query = memory_text + f"\n用户问题：{query}"
    else:
        enhanced_query = query
    
    messages.append({"role": "user", "content": enhanced_query})
    return messages
```

```python
# 错误处理
except Exception as e:
    self._log(error_msg, "error")
    state["error"] = error_msg
    state["messages"].append({"role": "assistant", "content": f"抱歉，我暂时无法回答这个问题。\n错误：{str(e)}"})
    return state
```

3.4.Search  Agent搜索专家

**功能**：联网搜索实时信息，获取最新资讯。

**实现原理**：

- 集成 Tavily API（专业AI搜索）
- 支持 DuckDuckGo 作为备用
- LLM 总结搜索结果

核心代码：

```python
# 初始化
def __init__(self, **kwargs):
    super().__init__(name="search_agent", system_prompt="...", **kwargs)
    self.search_tools = SearchTools()
```

```python
# 同步执行
def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
    query = state.get("current_query", "")
    
    # 提取关键词
    search_keywords = self._extract_search_query(query)
    
    # 执行搜索
    search_results = self.search_tools.web_search(search_keywords)
    
    # LLM总结结果
    final_response = self._summarize_results(query, search_results)
    
    # 更新状态
    state["messages"].append({"role": "assistant", "content": final_response})
    state["search_results"] = search_results
    
    return state
```

```python
# 提取搜索关键词
def _extract_search_query(self, user_query: str) -> str:
    prompt = f"从以下问题中提取搜索关键词：{user_query}"
    response = self.llm.invoke(prompt)
    keywords = response.content.strip()
    return keywords if keywords and len(keywords) >= 2 else user_query
```

```python
# 总结搜索结果
def _summarize_results(self, original_query: str, search_results: str) -> str:
    prompt = f"用户问题：{original_query}\n搜索结果：{search_results}\n请总结回答"
    response = self.llm.invoke(prompt)
    return response.content
```

```python
# 流式执行
async def execute_stream(self, state: Dict[str, Any]) -> AsyncIterator[str]:
    query = state.get("current_query", "")
    
    # 进度提示
    yield f"正在搜索：{search_keywords}...\n\n"
    
    # 执行搜索
    search_results = self.search_tools.web_search(search_keywords)
    yield "搜索完成，整理结果中...\n\n"
    
    # 流式生成总结
    async for chunk in self.llm.astream(messages):
        yield chunk.content
    
    # 更新状态
    state["messages"].append({"role": "assistant", "content": full_response})
    state["search_results"] = search_results
```

3.5.Planning Agent规划专家

**功能**：复杂任务分解、学习计划制定。

**实现原理**：

- LLM 分析任务目标
- 生成结构化计划（表格形式）
- 提供时间预估和建议

核心代码：

```python
# 初始化
def __init__(self, **kwargs):
    super().__init__(
        name="PlanningAgent",
        system_prompt="你是规划专家，擅长将复杂任务分解为可执行的步骤...",
        **kwargs
    )
```

```python
# 异步执行
def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
    query = state.get("current_query")
    plan = self._generate_plan(query)
    
    state["messages"].append({"role": "assistant", "content": plan})
    state["context"]["plan"] = plan  # 存入上下文供其他Agent使用
    
    return state
```

```python
# 生成规划
def _generate_plan(self, task: str) -> str:
    prompt = f"""
    请为以下任务制定详细的执行计划:
    任务：{task}
    
    输出格式：
    ## 任务分析
    ## 执行计划（表格形式）
    ## 建议与提示
    ## 预期成果
    """
    response = self.llm.invoke(prompt)
    return response.content
```

```python
# 流式执行
async def execute_stream(self, state: Dict[str, Any]) -> AsyncIterator[str]:
    query = state.get("current_query", "")
    yield "规划任务中>w<..."
    
    async for chunk in self.llm.astream(messages):
        yield chunk.content
    
    state["messages"].append({"role": "assistant", "content": full_response})
```

```py
# 错误处理
except Exception as e:
    self._log(error_msg, "error")
    state["error"] = error_msg
    state["messages"].append({
        "role": "assistant",
        "content": f"规划时出现问题：{str(e)}\n请提供更清晰的任务描述。"
    })
    return state
```

3.6.RAG Agent知识库专家

**功能**：基于文档的知识问答，支持多格式文档。

**实现原理**：

- 文档加载器支持 TXT/MD/PDF
- 文本分割器将文档分块
- Chroma 向量存储 + 语义检索
- LLM 基于检索结果生成回答

核心代码：

```python
# 初始化
def __init__(self, **kwargs):
    super().__init__(name="rag_agent", system_prompt="...", **kwargs)
    self.rag_chain = RAGChain()  # 初始化RAG链
```

```py
# 同步执行
def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
    query = state.get("current_query", "")
    
    # 检索相关文档
    context = self.rag_chain.retrieve(query)
    
    # 构建增强提示
    enhanced_prompt = self._build_rag_prompt(query, context)
    
    # 调用LLM
    response = self.llm.invoke([
        {"role": "system", "content": self.system_prompt},
        {"role": "user", "content": enhanced_prompt}
    ])
    
    # 更新状态
    state["messages"].append({"role": "user", "content": response.content})
    state["context"]["rag_results"] = context
    
    return state
```

```py
# 构建RAG提示
def _build_rag_prompt(self, query: str, context: str) -> str:
    return f"""
    请基于以下文档内容回答用户问题。
    【文档内容】{context}
    【用户问题】{query}
    【要求】只基于文档回答，没有相关信息则告知
    """
```

```py
# 加载文档
def load_documents(self, file_paths: List[str]):
    return self.rag_chain.load_documents(file_paths)
```

```py
# 错误处理
except Exception as e:
    self._log(error_msg, level="error")
    state["messages"].append({
        "role": "assistant",
        "content": f"知识库问答出现问题：{str(e)}"
    })
    return state
```

3.7.长期记忆系统

功能：跨会话存储用户对话和偏好

实现原理：

- Chroma 向量数据库持久化存储
- OpenAI Embeddings 语义编码
- 相似度检索相关记忆
- 自动注入到对话上下文

核心代码：

```python
# 存储记忆
def remember_conversation(self, user_input: str, assistant_response: str, session_id: str, user_id: str = "default"):
        # 存用户消息
        self.vector_memory.add_memory(
            f"用户说：{user_input}",
            {"type": "user_message", "session_id": session_id, "user_id": user_id, "timestamp": ...}
        )
        # 存助手回复
        self.vector_memory.add_memory(
            f"助手回答：{assistant_response}",
            {"type": "assistant_message", "session_id": session_id, "user_id": user_id, "timestamp": ...}
        )
```

```python
 # 核心2：检索记忆
    def recall_relevant(self, query: str, session_id: str = None, k: int = 5):
        filter_dict = {"session_id": session_id} if session_id else {}
        return self.vector_memory.search_memories(query, k, filter_dict or None)

```

```python
# 核心3：格式化记忆为上下文
    def format_memories_for_context(self, memories: List[Dict], max_memories: int = 3) -> str:
        if not memories:
            return ""
        # 按相似度排序取前N条
        sorted_memories = sorted(memories, key=lambda x: x.get("similarity", 0), reverse=True)
        relevant = sorted_memories[:max_memories]
        
        context = "\n\n**相关历史记忆**：\n"
        for i, mem in enumerate(relevant, 1):
            context += f"{i}. {mem.get('content', '')}\n"
        return context
```

3.8.web界面

功能：提供聊天界面和系统管理。

实现原理：

- Streamlit 快速构建
- 会话状态管理
- 实时聊天体验
- 侧边栏系统配置

```python
# app.py 核心代码
st.title("🤖 多Agent智能助手")
if prompt := st.chat_input("输入您的问题..."):
    result = st.session_state.supervisor.invoke(prompt)
    st.chat_message("assistant").write(result['messages'][-1].content)
```

