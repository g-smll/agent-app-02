"""
工具定义模块

本模块定义了 Agent 可以使用的工具。每个工具包含：
1. 函数实现 - 工具的实际执行逻辑
2. Schema 定义 - OpenAI function calling 格式的描述，让 LLM 知道工具的用途和参数

这是 Agent 的"手和脚"——Agent 通过调用这些工具来与外部世界交互。
"""

import json
from datetime import datetime


# ============================================================
# 工具 1：获取当前时间
# 用途：展示 Agent 能够获取实时信息（LLM 本身不知道当前时间）
# ============================================================

def get_current_time() -> str:
    """获取当前系统时间，返回格式化的时间字符串"""
    now = datetime.now()
    return now.strftime("%Y年%m月%d日 %H:%M:%S (星期%w)").replace(
        "星期0", "星期日"
    ).replace("星期1", "星期一").replace("星期2", "星期二").replace(
        "星期3", "星期三"
    ).replace("星期4", "星期四").replace("星期5", "星期五").replace(
        "星期6", "星期六"
    )


# 工具 1 的 Schema 定义（OpenAI function calling 格式）
GET_CURRENT_TIME_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_current_time",
        "description": "获取当前的系统时间。当用户询问现在几点、今天日期等时间相关问题时使用此工具。",
        "parameters": {
            "type": "object",
            "properties": {},  # 此工具不需要参数
            "required": []
        }
    }
}


# ============================================================
# 工具 2：数学计算
# 用途：展示 Agent 能够执行精确计算（LLM 直接计算可能出错）
# ============================================================

def calculate(expression: str) -> str:
    """
    计算数学表达式并返回结果
    
    参数：
        expression: 数学表达式字符串，如 "2 + 3 * 4"
    
    返回：
        计算结果的字符串表示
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


# 工具 2 的 Schema 定义
CALCULATE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "计算数学表达式。当用户需要进行数学运算时使用此工具。支持加减乘除和括号。",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "要计算的数学表达式，例如 '2 + 3 * 4' 或 '(10 + 5) / 3'"
                }
            },
            "required": ["expression"]
        }
    }
}


# ============================================================
# 工具 3：知识搜索（模拟）
# 用途：展示 Agent 能够检索外部信息（模拟 RAG 的基本概念）
# ============================================================

# 预设的知识库（模拟真实场景中的向量数据库或搜索引擎）
KNOWLEDGE_BASE = {
    "python": "Python 是一种高级编程语言，由 Guido van Rossum 于 1991 年创建。它以简洁易读的语法著称，广泛应用于 Web 开发、数据科学、人工智能等领域。",
    "agent": "AI Agent（智能体）是能够自主感知环境、做出决策并采取行动的系统。它通常包含规划、记忆、工具使用等核心能力。ReAct 是一种常见的 Agent 架构，结合了推理（Reasoning）和行动（Acting）。",
    "react": "ReAct（Reasoning + Acting）是一种 Agent 设计模式。核心思想是让 LLM 交替进行'思考'和'行动'：先推理当前应该做什么，然后调用工具执行，再根据结果继续推理，直到得出最终答案。",
    "llm": "大语言模型（LLM）是基于 Transformer 架构的深度学习模型，通过海量文本数据训练而成。它能理解和生成自然语言，是现代 AI Agent 的'大脑'。代表性模型包括 GPT 系列、Qwen 系列等。",
    "tool_use": "工具使用（Tool Use / Function Calling）是 Agent 的核心能力之一。LLM 本身只能生成文本，通过工具使用机制，Agent 可以调用外部 API、执行代码、查询数据库等，大大扩展了能力边界。",
    "百炼平台": "阿里云百炼平台是阿里云推出的大模型服务平台，提供 Qwen 系列模型的 API 服务。它兼容 OpenAI API 格式，开发者可以使用 OpenAI SDK 直接调用，降低了迁移和学习成本。",
}


def search_knowledge(query: str) -> str:
    """
    在知识库中搜索相关信息（模拟实现）
    
    参数：
        query: 搜索关键词
    
    返回：
        匹配到的知识内容，或未找到的提示
    """
    # 简单的关键词匹配搜索（实际项目中会使用向量搜索）
    results = []
    query_lower = query.lower()
    
    for key, value in KNOWLEDGE_BASE.items():
        # 如果查询词包含在知识条目的关键词或内容中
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


# 工具 3 的 Schema 定义
SEARCH_KNOWLEDGE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_knowledge",
        "description": "在知识库中搜索信息。当用户询问某个概念或主题的相关知识时使用此工具。可搜索的主题包括：Python、Agent、ReAct、LLM、工具使用、百炼平台等。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "搜索关键词，例如 'Agent'、'ReAct'、'Python' 等"
                }
            },
            "required": ["query"]
        }
    }
}


# ============================================================
# 汇总所有工具
# ============================================================

# 所有工具的 Schema 列表（传给 OpenAI API 的 tools 参数）
ALL_TOOLS_SCHEMA = [
    GET_CURRENT_TIME_SCHEMA,
    CALCULATE_SCHEMA,
    SEARCH_KNOWLEDGE_SCHEMA,
]

# 工具名称到函数的映射（用于根据 LLM 返回的工具名找到对应函数）
TOOL_FUNCTIONS = {
    "get_current_time": get_current_time,
    "calculate": calculate,
    "search_knowledge": search_knowledge,
}


def execute_tool(tool_name: str, arguments: dict) -> str:
    """
    执行指定的工具
    
    这是工具调度的核心函数：根据工具名称找到对应的函数并执行。
    
    参数：
        tool_name: 工具名称（与 Schema 中的 name 对应）
        arguments: 工具参数（字典格式）
    
    返回：
        工具执行结果的字符串
    """
    if tool_name not in TOOL_FUNCTIONS:
        return f"错误：未知工具 '{tool_name}'"
    
    func = TOOL_FUNCTIONS[tool_name]
    
    try:
        # 调用工具函数，传入参数
        if arguments:
            result = func(**arguments)
        else:
            result = func()
        return result
    except Exception as e:
        return f"工具执行出错：{str(e)}"
