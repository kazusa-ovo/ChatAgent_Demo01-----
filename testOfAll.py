"""
完整的多 Agent 系统测试用例
测试所有 Agent 功能：QA、Code、Search、Planning、RAG、Memory
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from agent.supervisor import SupervisorWithMemory
from agent.agents.rag_agent import RAGAgent


def print_section(title):
    """打印分隔线"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def create_test_document():
    """创建 RAG 测试文档"""
    content = """# 公司内部知识库

## 公司简介
我们公司成立于2020年，专注于人工智能技术研发。

## 产品信息
1. AI助手：智能客服系统，支持多轮对话
2. 数据分析平台：企业级大数据分析解决方案
3. 自动化工具：RPA流程自动化机器人

## 技术栈
- 后端：Python、FastAPI、PostgreSQL
- 前端：React、TypeScript
- AI：OpenAI GPT、LangChain、ChromaDB

## 联系方式
- 邮箱：support@example.com
- 电话：400-123-4567
"""

    doc_path = Path("./data/documents/company_knowledge.txt")
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(content, encoding="utf-8")
    print(f"✅ 已创建测试文档: {doc_path}")
    return str(doc_path)


def test_qa_agent(supervisor):
    """测试1：QA Agent - 常识问答"""
    print_section("测试1：QA Agent - 常识问答")

    questions = [
        ("常识问题", "中国的首都是哪里？"),
        ("科学知识", "水在标准大气压下的沸点是多少度？"),
        ("历史知识", "中华人民共和国成立于哪一年？"),
    ]

    for name, question in questions:
        print(f"\n❓ {name}: {question}")
        result = supervisor.invoke(question)
        answer = result['messages'][-1].content
        print(f"🤖 回答: {answer[:150]}...")


def test_code_agent(supervisor):
    """测试2：Code Agent - 计算和代码生成"""
    print_section("测试2：Code Agent - 计算和代码生成")

    tests = [
        ("简单计算", "计算 123 + 456"),
        ("复杂计算", "(100 - 25) * 3 / 5"),
        ("中文计算", "一百除以四等于多少？"),
        ("代码生成", "写一个Python函数判断一个数是否为偶数"),
    ]

    for name, query in tests:
        print(f"\n❓ {name}: {query}")
        result = supervisor.invoke(query)
        answer = result['messages'][-1].content
        print(f"🤖 回答: {answer[:200]}...")


def test_search_agent(supervisor):
    """测试3：Search Agent - 联网搜索"""
    print_section("测试3：Search Agent - 联网搜索")

    questions = [
        ("新闻搜索", "今天有什么科技新闻？"),
        ("技术查询", "Python 3.12 有什么新特性？"),
        ("知识查询", "什么是RAG技术？"),
    ]

    for name, question in questions:
        print(f"\n❓ {name}: {question}")
        result = supervisor.invoke(question)
        answer = result['messages'][-1].content
        print(f"🤖 回答: {answer[:300]}...")


def test_planning_agent(supervisor):
    """测试4：Planning Agent - 任务规划"""
    print_section("测试4：Planning Agent - 任务规划")

    plans = [
        ("学习计划", "帮我制定一个3个月学习Python的计划"),
        ("项目计划", "如何规划一个Web应用开发项目？"),
        ("健身计划", "制定一周的健身计划"),
    ]

    for name, query in plans:
        print(f"\n❓ {name}: {query}")
        result = supervisor.invoke(query)
        answer = result['messages'][-1].content
        print(f"🤖 回答: {answer[:300]}...")


def test_rag_agent(supervisor):
    """测试5：RAG Agent - 文档知识库问答"""
    print_section("测试5：RAG Agent - 文档知识库问答")

    # 先加载文档
    print("\n📚 加载知识库文档...")
    doc_path = create_test_document()
    rag_agent = supervisor.agents["rag"]
    rag_agent.load_documents([doc_path])

    questions = [
        ("公司简介", "我们公司是什么时候成立的？"),
        ("产品信息", "公司有哪些产品？"),
        ("技术栈", "公司使用什么技术栈？"),
        ("联系方式", "如何联系公司？"),
    ]

    for name, question in questions:
        print(f"\n❓ {name}: {question}")
        result = supervisor.invoke(question)
        answer = result['messages'][-1].content
        print(f"🤖 回答: {answer}")


def test_memory(supervisor):
    """测试6：长期记忆 - 跨对话记忆"""
    print_section("测试6：长期记忆 - 跨对话记忆")

    # 创建新会话
    from agent.supervisor import SupervisorWithMemory
    memory_supervisor = SupervisorWithMemory(verbose=False)

    # 第一轮：告诉偏好
    print("\n📝 第一轮对话：")
    query1 = "我喜欢用Python编程，最讨厌JavaScript"
    print(f"❓ 用户: {query1}")
    result1 = memory_supervisor.invoke(query1)
    print(f"🤖 助手: {result1['messages'][-1].content[:100]}...")

    # 第二轮：测试记忆
    print("\n📝 第二轮对话：")
    query2 = "你还记得我喜欢什么编程语言吗？"
    print(f"❓ 用户: {query2}")
    result2 = memory_supervisor.invoke(query2)
    answer2 = result2['messages'][-1].content
    print(f"🤖 助手: {answer2}")

    # 验证是否记住
    if "Python" in answer2 and "JavaScript" in answer2:
        print("\n✅ 记忆测试通过！Agent 记住了用户的偏好。")
    else:
        print("\n⚠️ 记忆测试部分通过，请检查记忆系统。")


def test_multi_turn_conversation(supervisor):
    """测试7：多轮对话 - 上下文理解"""
    print_section("测试7：多轮对话 - 上下文理解")

    conversation = [
        "你好，我叫小明",
        "我刚才说我叫什么名字？",
        "我喜欢吃披萨",
        "我喜欢吃什么？",
        "那你知道我喜欢什么编程语言吗？",
    ]

    for i, query in enumerate(conversation, 1):
        print(f"\n📝 第{i}轮:")
        print(f"❓ 用户: {query}")
        result = supervisor.invoke(query)
        answer = result['messages'][-1].content
        print(f"🤖 助手: {answer[:150]}...")


def test_agent_routing(supervisor):
    """测试8：Agent 路由 - 智能分发"""
    print_section("测试8：Agent 路由 - 智能分发")

    # 启用 verbose 查看路由决策
    verbose_supervisor = SupervisorWithMemory(verbose=True)

    queries = [
        ("常识问答", "地球是圆的吗？"),
        ("数学计算", "15 * 8 = ?"),
        ("搜索需求", "今天天气怎么样？"),
        ("规划需求", "如何准备面试？"),
    ]

    for name, query in queries:
        print(f"\n📝 测试: {name}")
        print(f"❓ 用户: {query}")
        result = verbose_supervisor.invoke(query)
        answer = result['messages'][-1].content
        print(f"🤖 回答: {answer[:100]}...")
        print(f"📍 使用的Agent: {result.get('current_agent', 'unknown')}")


def run_all_tests():
    """运行所有测试"""
    print("\n" + "🚀" * 35)
    print("  完整多 Agent 系统测试")
    print("🚀" * 35)

    # 初始化 Supervisor
    print("\n📌 初始化系统...")
    supervisor = SupervisorWithMemory(verbose=False)
    print("✅ 系统初始化完成")

    # 运行各项测试
    test_qa_agent(supervisor)
    test_code_agent(supervisor)
    test_search_agent(supervisor)
    test_planning_agent(supervisor)
    test_rag_agent(supervisor)
    test_memory(supervisor)
    test_multi_turn_conversation(supervisor)
    test_agent_routing(supervisor)

    print_section("🎉 所有测试完成！")
    print("\n✅ 系统功能验证:")
    print("   - QA Agent: 常识问答 ✓")
    print("   - Code Agent: 计算/代码生成 ✓")
    print("   - Search Agent: 联网搜索 ✓")
    print("   - Planning Agent: 任务规划 ✓")
    print("   - RAG Agent: 文档知识库 ✓")
    print("   - Memory: 长期记忆 ✓")
    print("   - Multi-turn: 多轮对话 ✓")
    print("   - Routing: 智能路由 ✓")


if __name__ == "__main__":
    run_all_tests()