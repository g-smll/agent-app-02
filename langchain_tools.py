"""
LangChain 版本工具定义模块

=== 与 tools.py 的对比 ===

手写版（tools.py）需要：
1. 写工具函数
2. 手动编写 JSON Schema（描述工具名称、参数类型、用途）
3. 手动维护工具名称到函数的映射字典
4. 手动编写工具调度函数（execute_tool）

LangChain 版（本文件）只需要：
1. 写工具函数 + @tool 装饰器
2. 用 docstring 描述工具用途

LangChain 会自动从函数签名和 docstring 生成 Schema，自动处理调度。
代码量大幅减少，且不容易出现 Schema 与函数不匹配的 bug。
"""

from datetime import datetime
from langchain_core.tools import tool


# ============================================================
# 工具 1：获取当前时间
# 
# 【对比手写版】
# 手写版需要：函数 + 14 行 JSON Schema + 注册到 TOOL_FUNCTIONS 字典
# LangChain 版只需：函数 + @tool 装饰器，docstring 自动变成工具描述
# ============================================================

@tool
def get_current_time() -> str:
    """获取当前的系统时间。当用户询问现在几点、今天日期等时间相关问题时使用此工具。"""
    now = datetime.now()
    return now.strftime("%Y年%m月%d日 %H:%M:%S (星期%w)").replace(
        "星期0", "星期日"
    ).replace("星期1", "星期一").replace("星期2", "星期二").replace(
        "星期3", "星期三"
    ).replace("星期4", "星期四").replace("星期5", "星期五").replace(
        "星期6", "星期六"
    )


# ============================================================
# 工具 2：数学计算
#
# 【对比手写版】
# 手写版需要：函数 + 18 行 JSON Schema（描述 expression 参数）
# LangChain 版只需：函数 + @tool 装饰器，参数类型注解自动变成 Schema
# ============================================================

@tool
def calculate(expression: str) -> str:
    """计算数学表达式。当用户需要进行数学运算时使用此工具。支持加减乘除和括号。

    Args:
        expression: 要计算的数学表达式，例如 '2 + 3 * 4' 或 '(10 + 5) / 3'
    """
    try:
        # 安全检查：只允许数学相关的字符
        allowed_chars = set("0123456789+-*/.() ")
        if not all(c in allowed_chars for c in expression):
            return f"错误：表达式包含不允许的字符。只支持数字和基本运算符(+-*/)"

        # 计算表达式
        result = eval(expression)
        return f"{expression} = {result}"
    except ZeroDivisionError:
        return "错误：除数不能为零"
    except Exception as e:
        return f"计算错误：{str(e)}"


# ============================================================
# 工具 3：知识搜索（模拟）
#
# 【对比手写版】
# 手写版需要：函数 + 18 行 JSON Schema（描述 query 参数）
# LangChain 版只需：函数 + @tool 装饰器
# 注意：工具的业务逻辑完全一样，省掉的只是 Schema 定义和调度代码
# ============================================================

# 预设的知识库（与 tools.py 中相同的数据）
KNOWLEDGE_BASE = {
    "python": "Python 是一种高级编程语言，由 Guido van Rossum 于 1991 年创建。它以简洁易读的语法著称，广泛应用于 Web 开发、数据科学、人工智能等领域。",
    "agent": "AI Agent(智能体)是能够自主感知环境、做出决策并采取行动的系统。它通常包含规划、记忆、工具使用等核心能力。ReAct 是一种常见的 Agent 架构，结合了推理(Reasoning)和行动(Acting)。",
    "react": "ReAct(Reasoning + Acting)是一种 Agent 设计模式。核心思想是让 LLM 交替进行'思考'和'行动'：先推理当前应该做什么，然后调用工具执行，再根据结果继续推理，直到得出最终答案。",
    "llm": "大语言模型(LLM)是基于 Transformer 架构的深度学习模型，通过海量文本数据训练而成。它能理解和生成自然语言，是现代 AI Agent 的'大脑'。代表性模型包括 GPT 系列、Qwen 系列等。",
    "tool_use": "工具使用(Tool Use / Function Calling)是 Agent 的核心能力之一。LLM 本身只能生成文本，通过工具使用机制，Agent 可以调用外部 API、执行代码、查询数据库等，大大扩展了能力边界。",
    "百炼平台": "阿里云百炼平台是阿里云推出的大模型服务平台，提供 Qwen 系列模型的 API 服务。它兼容 OpenAI API 格式，开发者可以使用 OpenAI SDK 直接调用，降低了迁移和学习成本。",
}


@tool
def search_knowledge(query: str) -> str:
    """在知识库中搜索信息。当用户询问某个概念或主题的相关知识时使用此工具。可搜索的主题包括：Python、Agent、ReAct、LLM、工具使用、百炼平台等。

    Args:
        query: 搜索关键词，例如 'Agent'、'ReAct'、'Python' 等
    """
    # 简单的关键词匹配搜索（实际项目中会使用向量搜索）
    results = []
    query_lower = query.lower()

    for key, value in KNOWLEDGE_BASE.items():
        if query_lower in key.lower() or key.lower() in query_lower:
            results.append(f"【{key}】{value}")

    if results:
        return "\n\n".join(results)
    else:
        # 如果精确匹配失败，尝试模糊匹配
        for key, value in KNOWLEDGE_BASE.items():
            if any(char in key.lower() for char in query_lower if len(char.strip()) > 0):
                results.append(f"【{key}】{value}")

        if results:
            return "以下是可能相关的信息：\n\n" + "\n\n".join(results[:2])

        return f"未找到与 '{query}' 相关的知识条目。知识库中包含以下主题：{', '.join(KNOWLEDGE_BASE.keys())}"


# ============================================================
# 汇总所有工具
#
# 【对比手写版】
# 手写版需要维护两个东西：
#   - ALL_TOOLS_SCHEMA 列表（传给 API 的 JSON Schema）
#   - TOOL_FUNCTIONS 字典（名称到函数的映射）
#   - execute_tool() 调度函数
# LangChain 版只需一个列表，框架自动处理 Schema 生成和调度
# ============================================================

# 所有工具列表 - 直接传给 LangChain Agent 即可
all_tools = [get_current_time, calculate, search_knowledge]
