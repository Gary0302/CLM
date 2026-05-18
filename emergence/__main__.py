"""
允許使用 python -m emergence 執行
"""
from .main import main, run_quick_demo
import sys

if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("\n" + "="*60)
        print("Emergence System")
        print("具有人格與成長能力的AI系統")
        print("="*60 + "\n")

        print("快速開始：")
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

        response = input("按Enter運行演示，或輸入'q'退出: ")
        if response.lower() != 'q':
            run_quick_demo()
    else:
        main()
