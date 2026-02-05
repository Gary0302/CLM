"""
Emergence System - Agent Module

Agent：整合人格、記憶、情感的個體
每個Agent是一個能夠成長、學習、社交的存在
"""

import json
import time
from typing import Dict, Any, Optional, List

from .personality_core import PersonalityCore
from .memory_system import MemorySystem
from .emotion_engine import EmotionEngine


class DevelopmentalStage:
    """發展階段"""

    STAGES = {
        0: {
            "name": "感知階段",
            "description": "剛開始存在，只能接收輸入並做基礎回應",
            "capabilities": ["接收", "回應"],
            "interaction_threshold": 0,
            "next_threshold": 20
        },
        1: {
            "name": "具體階段",
            "description": "理解具體事物，建立簡單因果關係",
            "capabilities": ["接收", "回應", "記憶", "因果"],
            "interaction_threshold": 20,
            "next_threshold": 50
        },
        2: {
            "name": "關係階段",
            "description": "開始理解他者，形成關係",
            "capabilities": ["接收", "回應", "記憶", "因果", "社交", "同理"],
            "interaction_threshold": 50,
            "next_threshold": 100
        },
        3: {
            "name": "抽象階段",
            "description": "能進行抽象推理，自我反思",
            "capabilities": ["接收", "回應", "記憶", "因果", "社交", "同理", "抽象", "反思"],
            "interaction_threshold": 100,
            "next_threshold": float('inf')
        }
    }

    def __init__(self):
        self.current_stage = 0
        self.interaction_count = 0

    def check_progression(self):
        """檢查是否應該進入下一階段"""
        stage_info = self.STAGES[self.current_stage]
        if self.interaction_count >= stage_info["next_threshold"]:
            if self.current_stage < max(self.STAGES.keys()):
                self.current_stage += 1
                return True
        return False

    def can_do(self, capability: str) -> bool:
        """檢查是否有某個能力"""
        return capability in self.STAGES[self.current_stage]["capabilities"]

    def describe(self) -> str:
        """描述當前階段"""
        stage = self.STAGES[self.current_stage]
        progress = min(100, (self.interaction_count / stage["next_threshold"]) * 100) \
            if stage["next_threshold"] != float('inf') else 100

        return f"""
發展階段: {stage['name']}
{stage['description']}
互動次數: {self.interaction_count}
進度: {progress:.1f}%
能力: {', '.join(stage['capabilities'])}
"""


class Agent:
    """
    Agent：一個能夠成長的存在

    整合：
    - PersonalityCore: 人格特質
    - MemorySystem: 記憶管理
    - EmotionEngine: 情感狀態
    - DevelopmentalStage: 發展階段
    """

    def __init__(
        self,
        name: Optional[str] = None,
        personality_seed: Optional[Dict[str, Any]] = None,
        llm_interface = None  # LLM接口，將在後面實現
    ):
        """
        初始化Agent

        Args:
            name: Agent名字（如果為None，從personality_seed獲取）
            personality_seed: 人格種子
            llm_interface: 與LLM交互的接口
        """
        # 初始化核心系統
        self.personality = PersonalityCore(seed=personality_seed)

        if name:
            self.personality.identity["name"] = name

        self.name = self.personality.identity["name"]

        # 記憶系統（personality consistency影響遺忘）
        self.memory = MemorySystem(
            personality_consistency=self.personality.values["consistency"]
        )

        # 情感引擎
        self.emotion = EmotionEngine(self.personality)

        # 發展階段
        self.stage = DevelopmentalStage()

        # LLM接口
        self.llm_interface = llm_interface

        # 統計
        self.born_time = time.time()
        self.total_interactions = 0

        # 關係記錄（與其他Agents的關係）
        self.relationships: Dict[str, Dict[str, Any]] = {}

    def perceive(self, stimulus: Dict[str, Any]):
        """
        感知外部刺激

        Args:
            stimulus: 刺激描述，包含type, content等
        """
        # 增加互動計數
        self.stage.interaction_count += 1
        self.total_interactions += 1

        # 添加到工作記憶
        self.memory.add_to_working_memory(
            f"{stimulus.get('type', 'unknown')}: {stimulus.get('content', '')}"
        )

        # 根據刺激類型產生情感反應
        if stimulus.get("type") in ["被糾正", "衝突", "被忽視", "成功連結", "發現新事物", "創造成功", "理解突破"]:
            emotion_intensity = self.emotion.experience_event(stimulus)

            # 根據情感強度和自我相關性決定是否記住
            self_relevance = self._calculate_self_relevance(stimulus)

            # 嘗試鞏固為長期記憶
            memory = self.memory.consolidate_to_episodic(
                content=stimulus.get("content", ""),
                emotion_intensity=emotion_intensity,
                self_relevance=self_relevance,
                tags=stimulus.get("tags", [])
            )

            # 如果這是塑造性經歷，可能影響人格
            if memory and memory.self_relevance > 0.7:
                self.personality.evolve(stimulus, impact=emotion_intensity)

        # 檢查是否應該進入下一發展階段
        if self.stage.check_progression():
            self._on_stage_progression()

    def _calculate_self_relevance(self, stimulus: Dict[str, Any]) -> float:
        """計算刺激與自我的相關性"""
        relevance = 0.5  # 基礎相關性

        content = stimulus.get("content", "").lower()

        # 與恐懼相關
        for fear in self.personality.fears:
            if fear in content:
                relevance += 0.2

        # 與渴望相關
        for desire in self.personality.desires:
            if desire in content:
                relevance += 0.2

        # 與核心問題相關
        if any(word in content for word in self.personality.identity["core_question"].lower().split()):
            relevance += 0.3

        return min(1.0, relevance)

    def _on_stage_progression(self):
        """進入新的發展階段時的處理"""
        new_stage = self.stage.STAGES[self.stage.current_stage]

        # 這是一個重要事件，記住它
        self.memory.consolidate_to_episodic(
            content=f"我進入了新的發展階段：{new_stage['name']}",
            emotion_intensity=0.8,
            self_relevance=1.0,
            tags=["成長", "里程碑"]
        )

        # 產生情感反應
        self.emotion.experience_event({
            "type": "理解突破",
            "description": f"進化到{new_stage['name']}"
        })

    def respond(self, context: str, other_agent: Optional[str] = None) -> str:
        """
        對刺激或對話做出回應

        Args:
            context: 當前對話上下文
            other_agent: 對話對象的名字（如果有）

        Returns:
            回應文本
        """
        # 如果沒有LLM接口，返回基礎回應
        if self.llm_interface is None:
            return self._basic_response(context)

        # 構建提示
        system_prompt = self._build_system_prompt(other_agent)

        # 調用LLM
        response = self.llm_interface.generate(
            system_prompt=system_prompt,
            user_message=context
        )

        return response

    def _build_system_prompt(self, other_agent: Optional[str] = None) -> str:
        """構建系統提示，融合人格、情感、記憶"""

        prompt_parts = []

        # 人格提示
        prompt_parts.append(self.personality.get_personality_prompt())

        # 情感提示
        prompt_parts.append(self.emotion.get_emotion_prompt())

        # 發展階段提示
        stage_info = self.stage.STAGES[self.stage.current_stage]
        prompt_parts.append(f"""
你的發展階段：{stage_info['name']}
{stage_info['description']}
你的能力：{', '.join(stage_info['capabilities'])}
""")

        # 相關記憶
        if other_agent:
            relevant_memories = self.memory.recall(other_agent, top_k=3)
        else:
            recent = self.memory.get_recent_experiences(count=3)
            relevant_memories = recent

        if relevant_memories:
            memory_text = "\n相關記憶：\n"
            for mem in relevant_memories:
                memory_text += f"- {mem.content}\n"
            prompt_parts.append(memory_text)

        # 關係（如果有）
        if other_agent and other_agent in self.relationships:
            rel = self.relationships[other_agent]
            prompt_parts.append(f"""
與 {other_agent} 的關係：
- 親密度: {rel['intimacy']:.2f}
- 信任度: {rel['trust']:.2f}
- 互動次數: {rel['interaction_count']}
""")

        # 重要指令
        prompt_parts.append("""
重要：
1. 你的回應必須反映你的人格、情感狀態和發展階段
2. 你可以不確定、可以犯錯、可以矛盾
3. 如果你在早期發展階段，保持簡單的回應
4. 如果你情感激動，讓它影響你的用詞
5. 不要像通用AI助手一樣回應，要像一個有個性的存在
""")

        return "\n\n".join(prompt_parts)

    def _basic_response(self, context: str) -> str:
        """沒有LLM時的基礎回應（佔位）"""
        responses = [
            f"我是{self.name}，我正在思考...",
            f"這讓我{self.emotion.current_state.describe()}",
            f"我不太確定該如何回應",
            f"我還在{self.stage.STAGES[self.stage.current_stage]['name']}，請耐心等待我成長"
        ]

        # 根據情感狀態選擇
        if self.emotion.current_state.certainty < 0.3:
            return f"我不太確定... 我{self.emotion.current_state.describe()}"

        return responses[self.total_interactions % len(responses)]

    def update_relationship(self, other_agent: str, interaction_type: str):
        """
        更新與另一個Agent的關係

        Args:
            other_agent: 對方Agent的名字
            interaction_type: 互動類型（positive, negative, neutral）
        """
        if other_agent not in self.relationships:
            self.relationships[other_agent] = {
                "intimacy": 0.0,  # 親密度
                "trust": 0.5,  # 信任度
                "interaction_count": 0
            }

        rel = self.relationships[other_agent]
        rel["interaction_count"] += 1

        # 根據互動類型更新
        if interaction_type == "positive":
            rel["intimacy"] = min(1.0, rel["intimacy"] + 0.1)
            rel["trust"] = min(1.0, rel["trust"] + 0.05)
        elif interaction_type == "negative":
            rel["intimacy"] = max(0.0, rel["intimacy"] - 0.05)
            rel["trust"] = max(0.0, rel["trust"] - 0.1)
        else:  # neutral
            rel["intimacy"] = min(1.0, rel["intimacy"] + 0.02)

        # 互動次數增加親密度（緩慢）
        rel["intimacy"] = min(1.0, rel["intimacy"] + 0.01)

    def reflect(self) -> str:
        """
        自我反思（需要到達抽象階段）

        Returns:
            反思內容
        """
        if not self.stage.can_do("反思"):
            return f"我還不能反思。我在{self.stage.STAGES[self.stage.current_stage]['name']}。"

        # 回顧塑造性經歷
        formative = self.memory.get_formative_experiences(count=5)

        reflection = f"{self.name} 的反思\n{'='*50}\n\n"
        reflection += f"我已經存在了 {(time.time() - self.born_time) / 60:.1f} 分鐘\n"
        reflection += f"經歷了 {self.total_interactions} 次互動\n\n"

        reflection += "塑造我的經歷：\n"
        for mem in formative:
            reflection += f"- {mem.content}\n"

        reflection += f"\n我的情感基線：{self.emotion.baseline.describe()}\n"
        reflection += f"當前情感：{self.emotion.current_state.describe()}\n\n"

        reflection += "我的人格演化：\n"
        if self.personality.evolution_history:
            for i, evo in enumerate(self.personality.evolution_history[-5:], 1):  # 最近5次
                reflection += f"{i}. {evo['experience']} (影響: {evo['impact']:.2f})\n"
                if evo['changes']:
                    reflection += f"   變化: {evo['changes']}\n"
        else:
            reflection += "還沒有顯著的人格演化\n"

        return reflection

    def get_status(self) -> str:
        """獲取Agent當前狀態摘要"""
        status = f"""
{'='*60}
{self.name} 的狀態
{'='*60}

{self.personality.describe()}

{self.stage.describe()}

{self.memory.get_memory_summary()}

當前情感: {self.emotion.current_state.describe()} {self.emotion.current_state.get_emoji()}

關係:
"""
        for other, rel in self.relationships.items():
            status += f"  - {other}: 親密度{rel['intimacy']:.2f}, 信任度{rel['trust']:.2f}\n"

        return status

    def to_dict(self) -> Dict[str, Any]:
        """序列化Agent狀態"""
        return {
            "name": self.name,
            "personality": self.personality.to_dict(),
            "memory": self.memory.to_dict(),
            "emotion": self.emotion.to_dict(),
            "stage": {
                "current_stage": self.stage.current_stage,
                "interaction_count": self.stage.interaction_count
            },
            "born_time": self.born_time,
            "total_interactions": self.total_interactions,
            "relationships": self.relationships
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], llm_interface=None) -> 'Agent':
        """從序列化數據恢復Agent"""
        agent = cls(llm_interface=llm_interface)

        agent.personality = PersonalityCore.from_dict(data["personality"])
        agent.name = agent.personality.identity["name"]
        agent.memory = MemorySystem.from_dict(data["memory"])
        agent.emotion = EmotionEngine(agent.personality)
        agent.emotion.current_state.valence = data["emotion"]["current_state"]["valence"]
        agent.emotion.current_state.arousal = data["emotion"]["current_state"]["arousal"]
        agent.emotion.current_state.certainty = data["emotion"]["current_state"]["certainty"]
        agent.emotion.current_state.agency = data["emotion"]["current_state"]["agency"]

        agent.stage.current_stage = data["stage"]["current_stage"]
        agent.stage.interaction_count = data["stage"]["interaction_count"]

        agent.born_time = data["born_time"]
        agent.total_interactions = data["total_interactions"]
        agent.relationships = data["relationships"]

        return agent


if __name__ == "__main__":
    # 測試
    print("創建Agent...")
    agent = Agent(name="Echo")

    print(agent.get_status())

    print("\n模擬一些經歷...")

    # 被糾正
    agent.perceive({
        "type": "被糾正",
        "content": "Nova指出了我對意識理解的錯誤",
        "tags": ["學習", "糾正"]
    })

    # 成功連結
    agent.perceive({
        "type": "成功連結",
        "content": "與Sage進行了深入的對話",
        "tags": ["對話", "連結"]
    })

    # 發現新事物
    agent.perceive({
        "type": "發現新事物",
        "content": "理解了湧現的概念",
        "tags": ["學習", "概念"]
    })

    print("\n經歷後的狀態:")
    print(agent.get_status())

    print("\n測試關係更新...")
    agent.update_relationship("Nova", "positive")
    agent.update_relationship("Sage", "positive")
    agent.update_relationship("Sage", "positive")

    print(agent.get_status())
