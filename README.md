# Simple ReAct Agent 示例项目

## 项目简介

这是一个**最简单的 AI Agent 实现**，专门用于学习 Agent 的基本工作原理。

### 为什么做这个项目？

市面上的 Agent 框架（LangChain、CrewAI 等）封装了大量细节，初学者难以理解 Agent 到底是如何工作的。这个项目**不使用任何框架**，仅用 OpenAI SDK + 百炼平台 API，用最少的代码展示 Agent 的核心机制。

### 核心理念

> Agent = LLM + 工具 + 循环

一个最基本的 Agent 就是：让大语言模型在循环中决定是否调用工具，直到得出最终答案。

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

编辑 `config.json`，填入你的百炼平台 API Key：

```json
{
  "api_key": "sk-xxxxxxxxxxxxxxxx",
  "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
  "model": "qwen-plus"
}
```

> 获取 API Key：登录 [阿里云百炼平台](https://dashscope.console.aliyun.com/)，在 API Key 管理页面创建。

### 3. 运行

```bash
python simple_agent.py
```

---

## Agent 工作原理

### ReAct 循环图解

```
用户输入问题
     │
     ▼
┌─────────────────────────────────────────┐
│           Agent 主循环（ReAct）            │
│                                          │
│  ┌─────────────┐                         │
│  │  调用 LLM   │◄──────────────┐         │
│  │  （思考）    │               │         │
│  └──────┬──────┘               │         │
│         │                      │         │
│         ▼                      │         │
│  ┌─────────────┐        ┌─────┴─────┐   │
│  │ 有工具调用？ │──是──▶ │ 执行工具   │   │
│  └──────┬──────┘        │ 返回结果   │   │
│         │               └───────────┘   │
│        否                                │
│         │                                │
│         ▼                                │
│  ┌─────────────┐                         │
│  │  输出答案   │                         │
│  └─────────────┘                         │
└─────────────────────────────────────────┘
```

### 关键概念

| 概念 | 解释 |
|------|------|
| **ReAct** | Reasoning + Acting，推理与行动交替进行 |
| **Tool Calling** | LLM 决定调用哪个工具、传什么参数 |
| **消息历史** | Agent 的"短期记忆"，包含所有对话和工具结果 |
| **系统提示词** | 定义 Agent 的角色和行为规则 |
| **主循环** | 反复让 LLM 思考，直到不再需要工具 |

---

## 代码结构说明

```
agent-app-02/
├── config.json          # 配置文件（API Key、模型名、端点地址）
├── simple_agent.py      # 主程序 - Agent 核心逻辑
│   ├── load_config()    # 读取配置
│   ├── SYSTEM_PROMPT    # 系统提示词
│   ├── run_agent()      # ⭐ Agent 主循环（核心！）
│   └── main()           # 交互式界面
├── tools.py             # 工具定义
│   ├── get_current_time # 工具1：获取当前时间
│   ├── calculate        # 工具2：数学计算
│   ├── search_knowledge # 工具3：知识搜索
│   └── execute_tool()   # 工具调度函数
├── requirements.txt     # Python 依赖
└── README.md            # 本文档
```

### 核心代码在哪？

**`simple_agent.py` 中的 `run_agent()` 函数**是整个项目的核心，大约 50 行代码就实现了一个完整的 ReAct Agent。建议重点阅读这个函数。

---

## 扩展建议

### 如何添加新工具？

1. 在 `tools.py` 中编写工具函数：

```python
def my_new_tool(param1: str) -> str:
    """你的新工具"""
    # 实现逻辑
    return "结果"
```

2. 定义对应的 Schema：

```python
MY_NEW_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "my_new_tool",
        "description": "工具的描述，告诉 LLM 什么时候使用",
        "parameters": {
            "type": "object",
            "properties": {
                "param1": {
                    "type": "string",
                    "description": "参数说明"
                }
            },
            "required": ["param1"]
        }
    }
}
```

3. 注册到工具列表：

```python
ALL_TOOLS_SCHEMA = [..., MY_NEW_TOOL_SCHEMA]
TOOL_FUNCTIONS = {..., "my_new_tool": my_new_tool}
```

### 更多改进方向

| 方向 | 说明 |
|------|------|
| 添加记忆 | 保存历史对话，实现多轮上下文 |
| 流式输出 | 使用 stream=True 实现打字机效果 |
| 错误重试 | 工具执行失败时自动重试 |
| 并行工具 | 同时执行多个工具调用 |
| 真实工具 | 接入天气 API、搜索引擎等真实服务 |
| 多 Agent | 让多个 Agent 协作完成复杂任务 |

---

## 常见问题

**Q: 为什么不用 LangChain？**

A: 本项目的目标是学习原理。框架封装了太多细节，用原生代码能更清楚地看到 Agent 每一步在做什么。理解原理后再用框架会事半功倍。

**Q: 支持哪些模型？**

A: 任何支持 OpenAI function calling 格式的模型都可以。在百炼平台上推荐使用 `qwen-plus` 或 `qwen-max`。

**Q: API 调用报错怎么办？**

A: 检查以下几点：
1. `config.json` 中的 API Key 是否正确
2. 网络是否能访问 `dashscope.aliyuncs.com`
3. 账户是否有余额

---

## LangChain 版本

### 简介

本项目新增了 LangChain 框架实现的 Agent 版本，与手写版功能完全相同，用于对比学习。通过两种实现方式的对比，你可以清楚看到 Agent 框架到底帮你做了什么。

### 运行方式

```bash
# 1. 安装新增依赖
pip install -r requirements.txt

# 2. 运行 LangChain 版本（配置文件与手写版共用同一个 config.json）
python langchain_agent.py
```

### 新增文件说明

| 文件 | 说明 |
|------|------|
| `langchain_tools.py` | LangChain 版工具定义（使用 @tool 装饰器） |
| `langchain_agent.py` | LangChain 版主程序（使用 AgentExecutor） |

### 手写版 vs LangChain 版核心区别

| 对比维度 | 手写版（simple_agent.py） | LangChain 版（langchain_agent.py） |
|----------|--------------------------|------------------------------------|
| 工具定义 | 函数 + JSON Schema + 映射字典 | 函数 + @tool 装饰器 |
| ReAct 循环 | 手动 while 循环 + 条件判断 | AgentExecutor 自动处理 |
| 工具调度 | 手动解析 tool_calls + 手动执行 | 框架自动解析和执行 |
| 消息管理 | 手动维护 messages 列表 | 框架通过 agent_scratchpad 自动管理 |
| 错误处理 | 自己写 try-except | handle_parsing_errors=True |
| 调试观察 | 自己 print 每一步 | verbose=True 自动打印 |
| 代码量 | 约 250 行（agent + tools） | 约 180 行（agent + tools） |
| 学习价值 | 理解底层原理 | 理解框架用法 |

### 新增依赖

```
langchain>=0.3.0
langchain-openai>=0.2.0
langchain-core>=0.3.0
```

安装命令：

```bash
pip install langchain langchain-openai langchain-core
```

### 学习建议

1. **先看手写版**：理解 Agent 的底层原理（ReAct 循环、Tool Calling 机制）
2. **再看 LangChain 版**：理解框架如何封装这些原理
3. **对比两者**：关注代码注释中的【对比手写版】标记
4. **运行观察**：LangChain 版开启了 verbose 模式，可以看到框架内部的推理过程
