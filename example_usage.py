"""
Emergence System - 使用示例

這個文件展示如何使用Emergence系統的各個組件
"""

def example_1_create_agent():
    """示例1：創建並與單個Agent互動"""
    print("\n" + "="*60)
    print("示例1：創建並與Agent互動")
    print("="*60 + "\n")

    from emergence import Agent, create_llm_interface

    # 創建Mock LLM接口（不需要API密鑰）
    llm = create_llm_interface("mock")

    # 創建Agent
    agent = Agent(name="Echo", llm_interface=llm)

    # 查看初始狀態
    print("初始狀態:")
    print(agent.personality.describe())

    # 與Agent對話
    print("\n開始對話...")
    response = agent.respond("你覺得錯誤是什麼？")
    print(f"{agent.name}: {response}")

    # 給予經歷
    print("\n給予經歷：被糾正")
    agent.perceive({
        "type": "被糾正",
        "content": "你對錯誤的理解可能過於簡單",
        "tags": ["學習", "反思"]
    })

    # 再次對話，觀察變化
    response = agent.respond("那現在你覺得錯誤是什麼？")
    print(f"{agent.name}: {response}")

    # 查看情感狀態
    print(f"\n當前情感: {agent.emotion.current_state.describe()}")

    print("\n✓ 示例1完成")


def example_2_create_community():
    """示例2：創建Community並觀察互動"""
    print("\n" + "="*60)
    print("示例2：創建Community")
    print("="*60 + "\n")

    from emergence import Community, create_llm_interface

    llm = create_llm_interface("mock")

    # 創建3個Agent的Community
    community = Community(size=3, llm_interface=llm)

    print("初始狀態:")
    print(community.get_community_status())

    # 運行5輪互動
    print("\n運行5輪互動...")
    for i in range(5):
        print(f"\n--- Round {i+1} ---")
        record = community.interaction_round()

        if "error" not in record:
            print(f"類型: {record['type']}")
            print(f"參與者: {', '.join(record['participants'])}")

            if record['type'] == "debate":
                print(f"主題: {record.get('topic', 'unknown')}")
                print(f"結果: {record.get('resolution', 'unknown')}")

    # 最終狀態
    print("\n最終狀態:")
    print(community.get_community_status())

    print("\n✓ 示例2完成")


def example_3_personality_evolution():
    """示例3：觀察人格演化"""
    print("\n" + "="*60)
    print("示例3：人格演化")
    print("="*60 + "\n")

    from emergence import Agent, create_llm_interface

    llm = create_llm_interface("mock")
    agent = Agent(name="Nova", llm_interface=llm)

    print(f"初始謹慎度: {agent.personality.values['caution']:.2f}")
    print(f"初始好奇心: {agent.personality.values['curiosity']:.2f}")

    # 給予多次「被糾正」經歷
    print("\n經歷多次被糾正...")
    for i in range(5):
        agent.perceive({
            "type": "被糾正",
            "content": f"第{i+1}次被糾正",
            "tags": ["學習"]
        })

    print(f"\n經歷後謹慎度: {agent.personality.values['caution']:.2f}")
    print(f"經歷後好奇心: {agent.personality.values['curiosity']:.2f}")

    # 查看演化歷史
    print("\n人格演化歷史:")
    for i, evo in enumerate(agent.personality.evolution_history, 1):
        print(f"{i}. {evo['experience']} (影響: {evo['impact']:.2f})")
        if evo['changes']:
            print(f"   變化: {evo['changes']}")

    print("\n✓ 示例3完成")


def example_4_memory_system():
    """示例4：記憶系統"""
    print("\n" + "="*60)
    print("示例4：記憶系統")
    print("="*60 + "\n")

    from emergence import Agent, create_llm_interface

    llm = create_llm_interface("mock")
    agent = Agent(llm_interface=llm)

    # 添加多個經歷
    print("添加多個經歷...")

    experiences = [
        {
            "type": "成功連結",
            "content": "與Echo進行了深入的對話",
            "emotion": 0.7,
            "relevance": 0.8,
            "tags": ["對話", "連結"]
        },
        {
            "type": "被糾正",
            "content": "我對某個概念的理解有誤",
            "emotion": 0.6,
            "relevance": 0.7,
            "tags": ["學習", "錯誤"]
        },
        {
            "type": "neutral",
            "content": "一個普通的對話",
            "emotion": 0.2,
            "relevance": 0.3,
            "tags": []
        },
        {
            "type": "發現新事物",
            "content": "理解了湧現的概念！",
            "emotion": 0.8,
            "relevance": 0.9,
            "tags": ["學習", "突破"]
        }
    ]

    for exp in experiences:
        agent.perceive({
            "type": exp["type"],
            "content": exp["content"],
            "tags": exp.get("tags", [])
        })

    # 查看記憶摘要
    print("\n記憶系統狀態:")
    print(agent.memory.get_memory_summary())

    # 回憶相關記憶
    print("\n回憶關於'學習'的記憶:")
    memories = agent.memory.recall("學習", top_k=3)
    for mem in memories:
        print(f"  - {mem.content} (情感強度: {mem.emotion_intensity:.2f})")

    # 塑造性經歷
    print("\n塑造性經歷（高自我相關性）:")
    formative = agent.memory.get_formative_experiences(count=3)
    for mem in formative:
        print(f"  - {mem.content} (自我相關性: {mem.self_relevance:.2f})")

    print("\n✓ 示例4完成")


def example_5_developmental_stages():
    """示例5：發展階段"""
    print("\n" + "="*60)
    print("示例5：發展階段")
    print("="*60 + "\n")

    from emergence import Agent, create_llm_interface

    llm = create_llm_interface("mock")
    agent = Agent(llm_interface=llm)

    print("初始階段:")
    print(agent.stage.describe())

    # 模擬多次互動
    print("\n模擬互動，觀察階段進展...")

    for i in range(120):
        agent.perceive({
            "type": "成功連結",
            "content": f"互動 {i+1}",
            "tags": []
        })

        # 檢查階段變化
        if agent.stage.interaction_count in [20, 50, 100]:
            print(f"\n互動 {agent.stage.interaction_count} 次後:")
            print(agent.stage.describe())

    print("\n✓ 示例5完成")


def example_6_save_and_load():
    """示例6：保存和加載Community"""
    print("\n" + "="*60)
    print("示例6：保存和加載")
    print("="*60 + "\n")

    from emergence import Community, create_llm_interface
    import os

    llm = create_llm_interface("mock")

    # 創建並運行Community
    print("創建Community並運行...")
    community = Community(size=2, llm_interface=llm)
    community.run_simulation(rounds=5, verbose=False)

    print(f"\nRound數: {community.round_count}")
    print(f"共同歷史: {len(community.shared_history)} 個事件")

    # 保存
    filepath = "test_community.json"
    community.save(filepath)
    print(f"\n✓ 已保存到 {filepath}")

    # 加載
    print(f"\n從 {filepath} 加載...")
    loaded_community = Community.load(filepath, llm_interface=llm)

    print(f"Round數: {loaded_community.round_count}")
    print(f"共同歷史: {len(loaded_community.shared_history)} 個事件")
    print("\n✓ 成功加載")

    # 清理
    if os.path.exists(filepath):
        os.remove(filepath)
        print(f"\n✓ 已刪除測試文件")

    print("\n✓ 示例6完成")


def example_7_custom_personality():
    """示例7：自定義人格"""
    print("\n" + "="*60)
    print("示例7：自定義人格")
    print("="*60 + "\n")

    from emergence import Agent, create_llm_interface

    # 定義自定義人格
    custom_personality = {
        "identity": {
            "name": "Seeker",
            "core_question": "真理是什麼？"
        },
        "values": {
            "curiosity": 0.95,
            "caution": 0.2,
            "sociability": 0.4,
            "creativity": 0.7,
            "consistency": 0.3,
            "empathy": 0.5,
            "assertiveness": 0.6
        },
        "fears": ["無知", "停滯"],
        "desires": ["理解", "突破", "發現"],
        "beliefs": {
            "about_self": "我是永恆的探索者",
            "about_others": "每個存在都是謎題",
            "about_truth": "真理在問題中",
            "about_growth": "只有通過冒險才能成長"
        }
    }

    llm = create_llm_interface("mock")
    agent = Agent(
        personality_seed=custom_personality,
        llm_interface=llm
    )

    print("自定義人格:")
    print(agent.personality.describe())

    print("\n與這個高好奇心Agent對話...")
    response = agent.respond("你想知道什麼？")
    print(f"{agent.name}: {response}")

    print("\n✓ 示例7完成")


def run_all_examples():
    """運行所有示例"""
    print("\n" + "="*60)
    print("Emergence System - 使用示例集")
    print("="*60)

    examples = [
        example_1_create_agent,
        example_2_create_community,
        example_3_personality_evolution,
        example_4_memory_system,
        example_5_developmental_stages,
        example_6_save_and_load,
        example_7_custom_personality
    ]

    for i, example in enumerate(examples, 1):
        try:
            example()
        except Exception as e:
            print(f"\n✗ 示例{i}出錯: {e}")

        if i < len(examples):
            input("\n按Enter繼續下一個示例...")

    print("\n" + "="*60)
    print("所有示例完成！")
    print("="*60)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        example_num = sys.argv[1]
        examples = {
            "1": example_1_create_agent,
            "2": example_2_create_community,
            "3": example_3_personality_evolution,
            "4": example_4_memory_system,
            "5": example_5_developmental_stages,
            "6": example_6_save_and_load,
            "7": example_7_custom_personality
        }

        if example_num in examples:
            examples[example_num]()
        else:
            print(f"未知示例: {example_num}")
            print("可用示例: 1-7")
    else:
        # 顯示菜單
        print("\nEmergence System - 示例選擇")
        print("="*60)
        print("1. 創建並與Agent互動")
        print("2. 創建Community")
        print("3. 觀察人格演化")
        print("4. 記憶系統")
        print("5. 發展階段")
        print("6. 保存和加載")
        print("7. 自定義人格")
        print("a. 運行所有示例")
        print()

        choice = input("選擇示例 (1-7 或 a): ").strip().lower()

        examples = {
            "1": example_1_create_agent,
            "2": example_2_create_community,
            "3": example_3_personality_evolution,
            "4": example_4_memory_system,
            "5": example_5_developmental_stages,
            "6": example_6_save_and_load,
            "7": example_7_custom_personality,
            "a": run_all_examples
        }

        if choice in examples:
            examples[choice]()
        else:
            print("無效選擇")
