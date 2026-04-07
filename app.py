import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from agent.supervisor import SupervisorWithMemory
from utils.config import Config
import asyncio
import uuid  # 移到顶部

# 页面配置
st.set_page_config(
    page_title="多Agent智能助手",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS
st.markdown("""
<style>
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
    }
    .assistant-message {
        background-color: #f5f5f5;
    }
    .agent-badge {
        display: inline-block;
        padding: 0.2rem 0.5rem;
        border-radius: 0.3rem;
        font-size: 0.7rem;
        font-weight: bold;
        margin-left: 0.5rem;
    }
    .qa-badge { background-color: #4CAF50; color: white; }
    .code-badge { background-color: #9C27B0; color: white; }
    .search-badge { background-color: #2196F3; color: white; }
    .planning-badge { background-color: #FF9800; color: white; }
</style>
""", unsafe_allow_html=True)

def init_session():
    """初始化Session状态"""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "supervisor" not in st.session_state:
        st.session_state.supervisor = SupervisorWithMemory(verbose=False)

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8]

init_session()

def get_agent_badge(agent_name: str) -> str:
    """获取Agent标签"""
    badges = {
        "qa": '<span class="agent-badge qa-badge">📚 QA</span>',
        "code": '<span class="agent-badge code-badge">💻 Code</span>',
        "search": '<span class="agent-badge search-badge">🔍 Search</span>',
        "planning": '<span class="agent-badge planning-badge">📋 Planning</span>'
    }
    return badges.get(agent_name, "")

def get_message_content(msg):
    """安全获取消息内容"""
    if hasattr(msg, 'content'):
        return msg.content
    elif isinstance(msg, dict):
        return msg.get("content", "")
    return str(msg)

# 侧边栏
with st.sidebar:
    st.title("⚙️ 控制面板")

    st.markdown("### 系统状态")
    st.success(f"会话ID: 'shinji'")
    st.info("多Agent系统运行中")

    st.markdown("### 🧠 可用Agent")
    st.markdown("""
    - 📚 **QA Agent** - 常识问答
    - 💻 **Code Agent** - 计算/代码
    - 🔍 **Search Agent** - 联网搜索
    - 📋 **Planning Agent** - 任务规划
    """)

    st.markdown("### 💡 示例问题")
    example_questions = [
        "中国的首都是哪里？",
        "计算 123 * 456",
        "帮我制定一个学习Python的计划",
        "今天有什么科技新闻？",
        "写一个判断素数的函数"
    ]
    for q in example_questions:
        if st.button(q, key=q):
            st.session_state.messages.append({"role": "user", "content": q})
            st.rerun()

    st.markdown("---")
    if st.button("🗑️ 清空对话"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("### 📖 关于")
    st.markdown("基于 LangGraph + Streamlit 构建的多Agent智能助手")

    st.markdown("### 📚 知识库管理")

    uploaded_files = st.file_uploader(
        "上传文档",
        type=["txt", "pdf", "md", "docx"],
        accept_multiple_files=True
    )

    if uploaded_files:
        for file in uploaded_files:
            # 保存上传的文件
            file_path = f"./data/documents/{file.name}"
            with open(file_path, "wb") as f:
                f.write(file.getbuffer())

        if st.button("加载到知识库"):
            with st.spinner("正在加载文档..."):
                rag_agent = st.session_state.supervisor.agents["rag"]
                result = rag_agent.load_documents([f"./data/documents/{f.name}" for f in uploaded_files])
                st.success(f"✅ 已加载 {len(result.get('success', []))} 个文档")

    # 显示知识库状态
    doc_count = st.session_state.supervisor.agents["rag"].rag_chain.get_document_count()
    st.info(f"📊 知识库文档块数: {doc_count}")

# 主界面
st.title("多Agent智能助手")
st.caption("由多个专业Agent协作，智能处理各类问题")

# 显示欢迎消息
if not st.session_state.messages:
    welcome_msg = """你好！我是多Agent智能助手，我有多个专业Agent协作：

- 📚 **问答专家** - 回答常识问题
- 💻 **代码专家** - 数学计算、代码生成
- 🔍 **搜索专家** - 联网搜索实时信息
- 📋 **规划专家** - 制定学习计划和任务规划

试试问我：计算、写代码、查新闻、制定计划... 我都能帮你！"""
    st.session_state.messages.append({"role": "assistant", "content": welcome_msg})

# 显示历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 输入处理
if prompt := st.chat_input("输入您的问题..."):
    # 显示用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 获取Agent响应
    with st.chat_message("assistant"):
        with st.spinner("思考中..."):
            try:
                # 调用Supervisor
                result = st.session_state.supervisor.invoke(prompt)

                # 获取最终回复
                messages = result.get("messages", [])
                if messages:
                    final_response = get_message_content(messages[-1])
                else:
                    final_response = "抱歉，我无法回答这个问题。"

                # 显示回复
                st.markdown(final_response)

                # 显示使用的Agent
                current_agent = result.get("current_agent", "unknown")
                agent_badge = get_agent_badge(current_agent)
                st.caption(f"由 {agent_badge} 处理", unsafe_allow_html=True)

                # 保存消息
                st.session_state.messages.append({"role": "assistant", "content": final_response})

            except Exception as e:
                error_msg = f"处理出错: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

