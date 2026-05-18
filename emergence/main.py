"""
Emergence System - Main Entry Point

主程序：運行Emergence系統
"""

import argparse
import os
from .llm_interface import create_llm_interface
from .community import Community
from .agent import Agent


def run_quick_demo():
    """快速演示（使用Mock LLM）"""
    print("\n" + "="*60)
    print("Emergence System - 快速演示")
    print("="*60 + "\n")

    print("使用Mock LLM接口（不需要API密鑰）")
    print("這只是演示系統邏輯，不是真實的AI對話\n")

    llm = create_llm_interface("mock")

    print("創建Community，包含3個Agents...")
    community = Community(size=3, llm_interface=llm)

    print(community.get_community_status())

    print("\n運行10輪互動...")
    input("按Enter繼續...")

    community.run_simulation(rounds=10, verbose=True)

    print("\n\n查看個別Agent的成長...")
    for agent in community.agents[:2]:  # 只顯示前2個
        print(f"\n{agent.get_status()}")

        if agent.stage.can_do("反思"):
            print(f"\n{agent.reflect()}")

    # 保存
    save_path = "community_demo.json"
    community.save(save_path)
    print(f"\n✓ Community已保存到 {save_path}")


def run_with_real_llm(
    llm_type: str,
    api_key: str,
    model: str = None,
    community_size: int = 3,
    rounds: int = 20
):
    """使用真實LLM運行"""
    print("\n" + "="*60)
    print("Emergence System - 真實LLM模式")
    print("="*60 + "\n")

    print(f"LLM類型: {llm_type}")
    if model:
        print(f"模型: {model}")

    # 創建LLM接口
    kwargs = {"api_key": api_key}
    if model:
        kwargs["model"] = model

    if llm_type == "local":
        kwargs = {"model": model or "llama2"}

    print("\n初始化LLM接口...")
    llm = create_llm_interface(llm_type, **kwargs)

    print(f"\n創建Community，包含{community_size}個Agents...")
    community = Community(size=community_size, llm_interface=llm)

    print(community.get_community_status())

    print(f"\n運行{rounds}輪互動...")
    input("按Enter開始...")

    community.run_simulation(rounds=rounds, verbose=True)

    print("\n\n最終狀態:")
    for agent in community.agents:
        print(f"\n{agent.get_status()}")

        if agent.stage.can_do("反思"):
            print(f"\n{agent.reflect()}")

    # 保存
    save_path = f"community_{llm_type}.json"
    community.save(save_path)
    print(f"\n✓ Community已保存到 {save_path}")


def interactive_mode(llm_interface=None):
    """交互模式：與單個Agent對話"""
    print("\n" + "="*60)
    print("Emergence System - 交互模式")
    print("="*60 + "\n")

    if llm_interface is None:
        print("使用Mock LLM（簡單模擬回應）")
        llm_interface = create_llm_interface("mock")

    print("創建Agent...")
    agent = Agent(llm_interface=llm_interface)

    print(f"\n{agent.personality.describe()}")
    print(f"\n你正在與 {agent.name} 對話")
    print("輸入 'status' 查看狀態")
    print("輸入 'reflect' 進行反思（需要達到抽象階段）")
    print("輸入 'quit' 退出\n")

    while True:
        user_input = input("你: ").strip()

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print(f"\n再見！{agent.name}經歷了{agent.total_interactions}次互動。")
            break

        if user_input.lower() == "status":
            print(agent.get_status())
            continue

        if user_input.lower() == "reflect":
            print(agent.reflect())
            continue

        # Agent回應
        response = agent.respond(user_input)
        print(f"\n{agent.name}: {response}\n")

        # Agent感知這次互動
        agent.perceive({
            "type": "成功連結",
            "content": f"與人類對話: {user_input}",
            "tags": ["對話", "人類"]
        })


def continue_from_save(filepath: str):
    """從保存的文件繼續"""
    print(f"\n從 {filepath} 加載Community...")

    # 需要重新創建LLM接口
    print("請選擇LLM類型:")
    print("1. Mock (測試)")
    print("2. OpenAI")
    print("3. Anthropic")
    print("4. Gemini")
    print("5. Local (Ollama)")

    choice = input("選擇 (1-5): ").strip()

    if choice == "1":
        llm = create_llm_interface("mock")
    elif choice == "2":
        api_key = input("OpenAI API Key: ").strip()
        model = input("模型 (默認gpt-4): ").strip() or "gpt-4"
        llm = create_llm_interface("openai", api_key=api_key, model=model)
    elif choice == "3":
        api_key = input("Anthropic API Key: ").strip()
        model = input("模型 (默認claude-3-sonnet): ").strip() or "claude-3-sonnet-20240229"
        llm = create_llm_interface("anthropic", api_key=api_key, model=model)
    elif choice == "4":
        api_key = input("Gemini API Key: ").strip()
        model = input("模型 (默認gemini-2.5-pro): ").strip() or "gemini-2.5-pro"
        llm = create_llm_interface("gemini", api_key=api_key, model=model)
    elif choice == "5":
        model = input("模型 (默認llama2): ").strip() or "llama2"
        llm = create_llm_interface("local", model=model)
    else:
        print("無效選擇")
        return

    community = Community.load(filepath, llm_interface=llm)

    print(f"\n✓ 已加載，當前round: {community.round_count}")
    print(community.get_community_status())

    rounds = int(input("\n繼續運行多少輪？ "))
    community.run_simulation(rounds=rounds, verbose=True)

    # 保存
    community.save(filepath)
    print(f"\n✓ 已保存到 {filepath}")


def main():
    parser = argparse.ArgumentParser(description="Emergence - 具有人格與成長能力的AI系統")

    parser.add_argument(
        "mode",
        choices=["demo", "run", "interactive", "continue"],
        help="運行模式"
    )

    parser.add_argument(
        "--llm",
        choices=["mock", "openai", "anthropic", "gemini", "local"],
        default="mock",
        help="LLM類型"
    )

    parser.add_argument(
        "--api-key",
        help="API密鑰（OpenAI、Anthropic或Gemini）"
    )

    parser.add_argument(
        "--model",
        help="模型名稱"
    )

    parser.add_argument(
        "--size",
        type=int,
        default=3,
        help="Community中Agent的數量"
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=20,
        help="運行輪數"
    )

    parser.add_argument(
        "--load",
        help="加載保存的Community文件"
    )

    args = parser.parse_args()

    if args.mode == "demo":
        run_quick_demo()

    elif args.mode == "run":
        if args.llm in ["openai", "anthropic", "gemini"] and not args.api_key:
            print("錯誤：使用OpenAI、Anthropic或Gemini需要提供--api-key")
            return

        run_with_real_llm(
            llm_type=args.llm,
            api_key=args.api_key,
            model=args.model,
            community_size=args.size,
            rounds=args.rounds
        )

    elif args.mode == "interactive":
        if args.llm == "mock":
            llm = create_llm_interface("mock")
        elif args.llm == "openai":
            if not args.api_key:
                print("錯誤：需要--api-key")
                return
            llm = create_llm_interface("openai", api_key=args.api_key, model=args.model or "gpt-4")
        elif args.llm == "anthropic":
            if not args.api_key:
                print("錯誤：需要--api-key")
                return
            llm = create_llm_interface("anthropic", api_key=args.api_key, model=args.model or "claude-3-sonnet-20240229")
        elif args.llm == "gemini":
            if not args.api_key:
                print("錯誤：需要--api-key")
                return
            llm = create_llm_interface("gemini", api_key=args.api_key, model=args.model or "gemini-2.5-pro")
        elif args.llm == "local":
            llm = create_llm_interface("local", model=args.model or "llama2")

        interactive_mode(llm_interface=llm)

    elif args.mode == "continue":
        if not args.load:
            print("錯誤：需要--load指定要加載的文件")
            return

        if not os.path.exists(args.load):
            print(f"錯誤：文件不存在: {args.load}")
            return

        continue_from_save(args.load)


if __name__ == "__main__":
    print("\n錯誤：請使用 'python -m emergence' 來執行此程式")
    print("\n快速開始：")
    print("  cd /home/ubuntu/Projects/Garys_side_project/CLM/CLM")
    print("  python -m emergence demo                    # 快速演示（Mock LLM）")
    print("  python -m emergence interactive              # 與單個Agent對話（Mock）")
    print("\n使用真實LLM：")
    print("  python -m emergence run --llm openai --api-key YOUR_KEY")
    print("  python -m emergence run --llm anthropic --api-key YOUR_KEY")
    print("  python -m emergence run --llm gemini --api-key YOUR_KEY")
    print("  python -m emergence run --llm local --model llama2")
    print("\n更多選項：")
    print("  python -m emergence run --help")
    print()
