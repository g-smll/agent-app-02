"""
LangChain 版本 ReAct Agent - 使用框架实现的 Agent

=== 这是什么？ ===
这是与 simple_agent.py 功能完全相同的 Agent，但使用 LangChain 框架实现。
两者对比学习，能帮助你理解框架到底帮你做了什么。

=== 与 simple_agent.py 的对比 ===

手写版（simple_agent.py）你需要自己做：
1. 手动构建 messages 列表（管理对话历史）
2. 手动编写 while 循环（ReAct 循环）
3. 手动解析 LLM 返回的 tool_calls
4. 手动调用工具函数并把结果放回 messages
5. 手动判断何时结束循环（没有 tool_calls 时）

LangChain 版（本文件）框架帮你做了：
1. create_agent 自动管理 ReAct 循环（思考→行动→观察）
2. 自动解析工具调用、执行工具、将结果反馈给 LLM
3. 自动处理异常情况（工具报错、超时等）
4. 通过 debug=True 自动打印内部推理过程
5. system_prompt 参数直接传入，更简洁

你只需要：定义工具 + 一行代码创建 Agent

=== 核心依赖 ===
- langchain: Agent 框架核心（1.2.x 版本使用 create_agent API）
- langchain-openai: OpenAI 兼容的 LLM 客户端
- langchain-core: 基础组件（工具装饰器等）

=== 版本说明 ===
langchain 1.x 版本中，旧的 create_tool_calling_agent + AgentExecutor 已被
新的 create_agent API 取代。create_agent 底层基于 langgraph 实现，
返回一个 CompiledStateGraph，可直接 invoke 或 stream。
"""

import json
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_tools import all_tools


# ============================================================
# 第一步：读取配置（与 simple_agent.py 完全相同）
# ============================================================

def load_config(config_path: str = "config.json") -> dict:
    """从配置文件读取 API 密钥和模型设置"""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        required_keys = ["api_key", "base_url", "model"]
        for key in required_keys:
            if key not in config:
                raise ValueError(f"配置文件缺少必要字段：{key}")

        return config
    except FileNotFoundError:
        print(f"错误：找不到配置文件 {config_path}")
        print("请复制 config.json 并填入你的 API Key")
        exit(1)
    except json.JSONDecodeError:
        print(f"错误：配置文件 {config_path} 格式不正确")
        exit(1)


# ============================================================
# 第二步：定义系统提示词
#
# 【对比手写版】
# 手写版：把 system prompt 作为字符串，手动拼进 messages 列表
# LangChain 1.x 版：直接作为 system_prompt 参数传给 create_agent
#   - 不再需要 ChatPromptTemplate
#   - 不再需要 MessagesPlaceholder
#   - 框架自动管理对话历史和 Agent 思考过程
# ============================================================

# 系统提示词（与 simple_agent.py 内容相同）
SYSTEM_PROMPT = """你是一个有用的 AI 助手。你可以使用以下工具来帮助回答用户的问题：

1. get_current_time - 获取当前时间
2. calculate - 计算数学表达式
3. search_knowledge - 搜索知识库

使用工具的原则：
- 当用户问到时间相关问题时，使用 get_current_time 工具
- 当需要数学计算时，使用 calculate 工具（不要自己心算）
- 当用户问到概念性知识时，先尝试使用 search_knowledge 搜索

请始终用中文回答用户。回答要简洁明了，并说明你是如何得到答案的。"""


# ============================================================
# 第三步：创建 Agent
#
# 【对比手写版】
# 手写版：你需要写约 50 行代码实现 run_agent() 函数
#   - while 循环
#   - 调用 API
#   - 解析 tool_calls
#   - 执行工具
#   - 构建 tool message
#   - 判断是否结束
#
# LangChain 1.x 版：一行 create_agent() 搞定！
#   - 传入 model、tools、system_prompt
#   - 返回一个 CompiledStateGraph（langgraph 图）
#   - 内部自动跑 ReAct 循环：调用 LLM → 有 tool_calls 则执行 → 再调用 LLM → 直到无 tool_calls
# ============================================================

def setup_agent(config: dict):
    """
    创建 LangChain Agent

    这个函数对应 simple_agent.py 中的：
    - OpenAI 客户端初始化
    - run_agent() 函数中的整个 ReAct 循环逻辑

    LangChain 把这些都封装了，你只需要组装组件即可。

    返回：CompiledStateGraph 对象，可直接 invoke 或 stream
    """

    # 创建 LLM 客户端
    # 【对比手写版】手写版用 OpenAI(api_key=..., base_url=...)
    # LangChain 版用 ChatOpenAI，参数类似但集成度更高
    llm = ChatOpenAI(
        api_key=config["api_key"],
        base_url=config["base_url"],
        model=config["model"],
        timeout=120,      # 超时时间 120 秒（deepseek 推理模型较慢）
        max_retries=1,    # 失败重试 1 次
    )

    # 创建 Agent（一行代码替代整个 run_agent 函数！）
    # 【对比手写版】
    # - model: 对应手写版的 client + model 参数
    # - tools: 对应手写版的 ALL_TOOLS_SCHEMA + TOOL_FUNCTIONS + execute_tool
    # - system_prompt: 对应手写版 messages 中的 system 消息
    # - debug=True: 打印内部推理过程（对应手写版的各种 print 语句）
    agent_graph = create_agent(
        model=llm,
        tools=all_tools,
        system_prompt=SYSTEM_PROMPT,
        debug=False,  # 设为 True 可查看详细的 langgraph 状态转换日志
    )

    return agent_graph


# ============================================================
# 第四步：交互式命令行界面（与 simple_agent.py 结构相同）
# ============================================================

def main():
    """程序入口：提供交互式命令行界面"""

    # 加载配置文件
    print("正在启动 LangChain Agent...")
    config = load_config()

    # 检查 API Key 是否已配置
    if config["api_key"] == "你的百炼平台API Key":
        print("\n请先在 config.json 中填入你的百炼平台 API Key！")
        print("   获取方式：登录 https://dashscope.console.aliyun.com/ 获取 API Key")
        exit(1)

    # 创建 Agent
    # 【对比手写版】手写版需要分别创建 client 和调用 run_agent
    # LangChain 版创建一个 agent_graph，后续直接 invoke 即可
    agent_graph = setup_agent(config)

    print(f"配置加载成功！使用模型：{config['model']}")
    print(f"   API 端点：{config['base_url']}")

    # 打印使用说明
    print("\n" + "=" * 50)
    print("LangChain ReAct Agent - 交互模式")
    print("=" * 50)
    print("输入你的问题，Agent 会思考并回答。")
    print("（debug 模式已开启，你可以看到 LangChain 的内部推理过程）")
    print("\n可以尝试的问题：")
    print("  - 现在几点了？")
    print("  - 计算 (23 + 17) * 5 / 4")
    print("  - 什么是 ReAct Agent？")
    print("  - 帮我算一下 123 * 456，然后告诉我现在几点")
    print("\n输入 'quit' 或 'exit' 退出程序")
    print("=" * 50)

    # 交互式循环
    while True:
        try:
            user_input = input("\n你：").strip()

            # 退出命令
            if user_input.lower() in ["quit", "exit", "q", "退出"]:
                print("\n再见！")
                break

            # 空输入跳过
            if not user_input:
                print("请输入你的问题。")
                continue

            # 调用 Agent
            # 【对比手写版】
            # 手写版：answer = run_agent(user_input, client, model)
            #   内部需要手动管理 messages、循环、工具调用
            # LangChain 版：一行 invoke 搞定，框架自动处理所有细节
            #
            # 输入格式：{"messages": [{"role": "user", "content": "..."}]}
            # 这与手写版的 messages 列表类似，但框架自动管理后续的追加
            print(f"\n{'='*50}")
            print(f"用户问题：{user_input}")
            print(f"{'='*50}")

            result = agent_graph.invoke(
                {"messages": [{"role": "user", "content": user_input}]}
            )

            # 显示最终回答
            # 【对比手写版】
            # 手写版返回的是字符串（final_answer）
            # LangChain 1.x 返回的是包含 messages 列表的字典
            # 最后一条 message 的 content 就是最终答案
            final_message = result["messages"][-1]
            print(f"\nAgent：{final_message.content}")

        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n发生错误：{str(e)}")
            print("请检查网络连接和 API Key 是否正确。")


# 程序入口
if __name__ == "__main__":
    main()
