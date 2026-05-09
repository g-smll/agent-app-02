"""
Simple ReAct Agent - 最简单的 Agent 实现

这是一个用于学习 Agent 基本原理的示例程序。
它实现了 ReAct（Reasoning + Acting）模式的核心循环：

    用户输入 → LLM 思考 → 调用工具 → 获取结果 → LLM 再次思考 → ... → 最终回答

核心依赖：
- OpenAI SDK（用于调用兼容 OpenAI 格式的 API）
- 阿里云百炼平台（提供 Qwen 模型服务）

不依赖任何 Agent 框架，让你清楚看到 Agent 的每一步是如何工作的。
"""

import json
from openai import OpenAI
from tools import ALL_TOOLS_SCHEMA, execute_tool


# ============================================================
# 第一步：读取配置
# ============================================================

def load_config(config_path: str = "config.json") -> dict:
    """
    从配置文件读取 API 密钥和模型设置
    
    配置文件包含：
    - api_key: 百炼平台的 API Key
    - base_url: API 端点地址
    - model: 使用的模型名称
    """
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        
        # 验证必要的配置项
        required_keys = ["api_key", "base_url", "model"]
        for key in required_keys:
            if key not in config:
                raise ValueError(f"配置文件缺少必要字段：{key}")
        
        return config
    except FileNotFoundError:
        print(f"❌ 错误：找不到配置文件 {config_path}")
        print("请复制 config.json 并填入你的 API Key")
        exit(1)
    except json.JSONDecodeError:
        print(f"❌ 错误：配置文件 {config_path} 格式不正确")
        exit(1)


# ============================================================
# 第二步：定义系统提示词
# ============================================================

# 系统提示词告诉 LLM 它的角色和行为方式
# 这是 Agent 设计中非常关键的部分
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
# 第三步：实现 Agent 主循环
# ============================================================

def run_agent(user_input: str, client: OpenAI, model: str, max_iterations: int = 10) -> str:
    """
    Agent 主循环 - ReAct 模式的核心实现
    
    这个函数实现了 Agent 的完整工作流程：
    1. 将用户输入发送给 LLM
    2. LLM 决定是否需要调用工具
    3. 如果需要调用工具 → 执行工具 → 把结果返回给 LLM → 回到步骤 2
    4. 如果不需要工具 → 返回最终答案
    
    参数：
        user_input: 用户的输入文本
        client: OpenAI 客户端实例
        model: 模型名称
        max_iterations: 最大循环次数（防止无限循环）
    
    返回：
        Agent 的最终回答
    """
    
    # 初始化消息列表（这就是 Agent 的"短期记忆"）
    # 包含系统提示词和用户输入
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input}
    ]
    
    print(f"\n{'='*50}")
    print(f"🤔 用户问题：{user_input}")
    print(f"{'='*50}")
    
    # === Agent 主循环开始 ===
    # 这是 ReAct 模式的核心：循环执行"思考→行动→观察"
    for iteration in range(1, max_iterations + 1):
        print(f"\n--- 第 {iteration} 轮推理 ---")
        
        # --------------------------------------------------
        # 步骤 A：调用 LLM（让大模型"思考"）
        # --------------------------------------------------
        print("📡 正在调用大模型...")
        
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=ALL_TOOLS_SCHEMA,  # 告诉 LLM 有哪些工具可用
        )
        
        # 获取 LLM 的回复
        assistant_message = response.choices[0].message
        
        # --------------------------------------------------
        # 步骤 B：检查 LLM 是否决定调用工具
        # --------------------------------------------------
        
        # 情况 1：LLM 决定调用工具（还需要更多信息）
        if assistant_message.tool_calls:
            print(f"🔧 模型决定调用 {len(assistant_message.tool_calls)} 个工具")
            
            # 把 LLM 的决策（包含工具调用信息）加入消息历史
            messages.append(assistant_message)
            
            # 逐个执行 LLM 请求的工具
            for tool_call in assistant_message.tool_calls:
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments)
                
                print(f"   ⚡ 执行工具：{tool_name}")
                print(f"   📥 参数：{tool_args}")
                
                # 执行工具并获取结果
                result = execute_tool(tool_name, tool_args)
                
                print(f"   📤 结果：{result}")
                
                # 把工具的执行结果加入消息历史
                # 注意：role 必须是 "tool"，并且要带上 tool_call_id
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result)
                })
            
            # 工具执行完毕，继续下一轮循环（让 LLM 根据工具结果继续思考）
            continue
        
        # 情况 2：LLM 没有调用工具（已经得出最终答案）
        else:
            final_answer = assistant_message.content
            print(f"\n✅ Agent 得出最终答案（经过 {iteration} 轮推理）")
            return final_answer
    
    # === Agent 主循环结束 ===
    # 如果达到最大轮次仍未得出答案，返回提示
    return "⚠️ 抱歉，我经过多轮思考仍无法得出明确答案，请尝试换一种方式提问。"


# ============================================================
# 第四步：交互式命令行界面
# ============================================================

def main():
    """
    程序入口：提供交互式命令行界面
    
    工作流程：
    1. 加载配置
    2. 初始化 OpenAI 客户端
    3. 进入交互循环，等待用户输入
    """
    
    # 加载配置文件
    print("🚀 正在启动 Simple Agent...")
    config = load_config()
    
    # 检查 API Key 是否已配置
    if config["api_key"] == "你的百炼平台API Key":
        print("\n❌ 请先在 config.json 中填入你的百炼平台 API Key！")
        print("   获取方式：登录 https://dashscope.console.aliyun.com/ 获取 API Key")
        exit(1)
    
    # 初始化 OpenAI 客户端（指向百炼平台的兼容端点）
    client = OpenAI(
        api_key=config["api_key"],
        base_url=config["base_url"]
    )
    
    model = config["model"]
    print(f"✅ 配置加载成功！使用模型：{model}")
    print(f"   API 端点：{config['base_url']}")
    
    # 打印使用说明
    print("\n" + "=" * 50)
    print("📋 Simple ReAct Agent - 交互模式")
    print("=" * 50)
    print("输入你的问题，Agent 会思考并回答。")
    print("可以尝试的问题：")
    print("  • 现在几点了？")
    print("  • 计算 (23 + 17) * 5 / 4")
    print("  • 什么是 ReAct Agent？")
    print("  • 帮我算一下 123 * 456，然后告诉我现在几点")
    print("\n输入 'quit' 或 'exit' 退出程序")
    print("=" * 50)
    
    # 交互式循环
    while True:
        try:
            # 获取用户输入
            user_input = input("\n🙋 你：").strip()
            
            # 退出命令
            if user_input.lower() in ["quit", "exit", "q", "退出"]:
                print("\n👋 再见！")
                break
            
            # 空输入跳过
            if not user_input:
                print("请输入你的问题。")
                continue
            
            # 调用 Agent 处理用户输入
            answer = run_agent(user_input, client, model)
            
            # 显示最终回答
            print(f"\n🤖 Agent：{answer}")
            
        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            break
        except Exception as e:
            print(f"\n❌ 发生错误：{str(e)}")
            print("请检查网络连接和 API Key 是否正确。")


# 程序入口
if __name__ == "__main__":
    main()
