"""
Emergence System - Memory System Module

記憶系統：管理Agent的短期、長期記憶和遺忘機制
人類不是記住所有事情，而是選擇性地記住塑造自我的經歷
"""

import time
import math
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class Memory:
    """單個記憶"""
    content: str
    timestamp: float
    emotion_intensity: float  # 0.0 ~ 1.0
    self_relevance: float  # 0.0 ~ 1.0，與自我的相關性
    memory_type: str  # "episodic" (經歷), "semantic" (概念), "procedural" (技能)
    access_count: int = 0  # 被回憶的次數
    last_accessed: float = field(default_factory=time.time)
    tags: List[str] = field(default_factory=list)

    def __post_init__(self):
        if self.last_accessed == 0:
            self.last_accessed = self.timestamp

    def calculate_strength(self, current_time: float, personality_consistency: float) -> float:
        """
        計算記憶強度（決定是否被遺忘）

        考慮因素：
        1. 情感強度：痛苦、喜悅的記得更久
        2. 自我相關性：塑造自我的記得更久
        3. 時間衰減：時間越久越淡
        4. 重複強化：經常回憶的更強
        """
        # 時間衰減（遺忘曲線）
        time_elapsed = current_time - self.timestamp
        time_decay = math.exp(-time_elapsed / (86400 * 30))  # 30天半衰期

        # 重複強化（被回憶越多次越強）
        repetition_boost = min(1.0, 0.5 + self.access_count * 0.1)

        # 最近訪問獎勵
        recency = math.exp(-(current_time - self.last_accessed) / (86400 * 7))  # 7天

        # 綜合強度
        strength = (
            self.emotion_intensity * 0.3 +
            self.self_relevance * 0.3 +
            time_decay * 0.2 +
            repetition_boost * 0.1 +
            recency * 0.1
        )

        # 人格一致性高的Agent更傾向保留記憶
        strength = strength * (0.7 + 0.3 * personality_consistency)

        return strength


class MemorySystem:
    """
    記憶系統：管理Agent的所有記憶

    三種記憶：
    1. 工作記憶 (Working Memory)：當前對話，短期
    2. 情節記憶 (Episodic Memory)：關鍵經歷
    3. 語義記憶 (Semantic Memory)：學到的概念
    """

    def __init__(self, personality_consistency: float = 0.5):
        self.working_memory: List[str] = []
        self.episodic_memory: List[Memory] = []
        self.semantic_memory: Dict[str, Any] = {}

        self.personality_consistency = personality_consistency

        # 記憶容量限制
        self.working_memory_capacity = 10  # 工作記憶很小
        self.episodic_memory_capacity = 100  # 情節記憶有限

        # 遺忘閾值
        self.forgetting_threshold = 0.3  # 低於這個強度的記憶會被遺忘

    def add_to_working_memory(self, content: str):
        """添加到工作記憶"""
        self.working_memory.append(content)

        # 工作記憶超過容量，最舊的移除
        if len(self.working_memory) > self.working_memory_capacity:
            self.working_memory.pop(0)

    def consolidate_to_episodic(
        self,
        content: str,
        emotion_intensity: float,
        self_relevance: float,
        tags: List[str] = None
    ) -> Optional[Memory]:
        """
        將經歷鞏固為情節記憶

        Args:
            content: 記憶內容
            emotion_intensity: 情感強度
            self_relevance: 自我相關性
            tags: 標籤

        Returns:
            如果值得記住，返回Memory對象；否則返回None
        """
        # 計算記憶分數
        memory_score = emotion_intensity * 0.5 + self_relevance * 0.5

        # 只有足夠重要的才記住
        if memory_score < 0.4:
            return None

        memory = Memory(
            content=content,
            timestamp=time.time(),
            emotion_intensity=emotion_intensity,
            self_relevance=self_relevance,
            memory_type="episodic",
            tags=tags or []
        )

        self.episodic_memory.append(memory)

        # 如果記憶超過容量，觸發遺忘
        if len(self.episodic_memory) > self.episodic_memory_capacity:
            self._forget_weak_memories()

        return memory

    def add_semantic_knowledge(self, concept: str, knowledge: Any):
        """添加語義知識"""
        if concept in self.semantic_memory:
            # 如果已經有這個概念，更新或合併
            self.semantic_memory[concept]["knowledge"] = knowledge
            self.semantic_memory[concept]["reinforced"] = \
                self.semantic_memory[concept].get("reinforced", 1) + 1
        else:
            self.semantic_memory[concept] = {
                "knowledge": knowledge,
                "learned_at": time.time(),
                "reinforced": 1
            }

    def recall(self, query: str, top_k: int = 5) -> List[Memory]:
        """
        回憶相關記憶

        Args:
            query: 查詢內容
            top_k: 返回最相關的k個記憶

        Returns:
            相關記憶列表
        """
        current_time = time.time()

        # 簡化版：基於關鍵詞匹配
        # 實際實現可以用embedding相似度
        relevant_memories = []

        for memory in self.episodic_memory:
            # 計算相關性（簡化版）
            relevance = 0.0
            query_lower = query.lower()
            content_lower = memory.content.lower()

            # 關鍵詞匹配
            if any(word in content_lower for word in query_lower.split()):
                relevance += 0.5

            # 標籤匹配
            if any(tag in query_lower for tag in memory.tags):
                relevance += 0.3

            # 記憶強度影響
            strength = memory.calculate_strength(current_time, self.personality_consistency)
            relevance *= strength

            if relevance > 0:
                relevant_memories.append((memory, relevance))

                # 更新訪問記錄
                memory.access_count += 1
                memory.last_accessed = current_time

        # 排序並返回top_k
        relevant_memories.sort(key=lambda x: x[1], reverse=True)
        return [mem for mem, _ in relevant_memories[:top_k]]

    def _forget_weak_memories(self):
        """遺忘機制：移除弱記憶"""
        current_time = time.time()

        # 計算所有記憶的強度
        memories_with_strength = [
            (memory, memory.calculate_strength(current_time, self.personality_consistency))
            for memory in self.episodic_memory
        ]

        # 保留強記憶
        self.episodic_memory = [
            memory for memory, strength in memories_with_strength
            if strength >= self.forgetting_threshold
        ]

    def get_recent_experiences(self, count: int = 5) -> List[Memory]:
        """獲取最近的經歷"""
        sorted_memories = sorted(
            self.episodic_memory,
            key=lambda m: m.timestamp,
            reverse=True
        )
        return sorted_memories[:count]

    def get_formative_experiences(self, count: int = 5) -> List[Memory]:
        """
        獲取塑造性經歷：高自我相關性的記憶

        這些是定義「我是誰」的記憶
        """
        sorted_memories = sorted(
            self.episodic_memory,
            key=lambda m: m.self_relevance,
            reverse=True
        )
        return sorted_memories[:count]

    def get_memory_summary(self) -> str:
        """生成記憶摘要"""
        current_time = time.time()

        total_memories = len(self.episodic_memory)
        recent_memories = len([
            m for m in self.episodic_memory
            if current_time - m.timestamp < 86400 * 7  # 最近7天
        ])

        avg_emotion = (
            sum(m.emotion_intensity for m in self.episodic_memory) / total_memories
            if total_memories > 0 else 0
        )

        summary = f"""
記憶系統狀態
{'='*50}
工作記憶: {len(self.working_memory)}/{self.working_memory_capacity} 項
情節記憶: {total_memories}/{self.episodic_memory_capacity} 個經歷
語義記憶: {len(self.semantic_memory)} 個概念

最近7天新記憶: {recent_memories} 個
平均情感強度: {avg_emotion:.2f}

記憶容量: {total_memories/self.episodic_memory_capacity*100:.1f}%
"""
        return summary

    def to_dict(self) -> Dict[str, Any]:
        """序列化"""
        return {
            "working_memory": self.working_memory,
            "episodic_memory": [
                {
                    "content": m.content,
                    "timestamp": m.timestamp,
                    "emotion_intensity": m.emotion_intensity,
                    "self_relevance": m.self_relevance,
                    "memory_type": m.memory_type,
                    "access_count": m.access_count,
                    "last_accessed": m.last_accessed,
                    "tags": m.tags
                }
                for m in self.episodic_memory
            ],
            "semantic_memory": self.semantic_memory,
            "personality_consistency": self.personality_consistency
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'MemorySystem':
        """反序列化"""
        system = cls(personality_consistency=data.get("personality_consistency", 0.5))
        system.working_memory = data.get("working_memory", [])
        system.semantic_memory = data.get("semantic_memory", {})

        # 重建情節記憶
        for mem_data in data.get("episodic_memory", []):
            memory = Memory(
                content=mem_data["content"],
                timestamp=mem_data["timestamp"],
                emotion_intensity=mem_data["emotion_intensity"],
                self_relevance=mem_data["self_relevance"],
                memory_type=mem_data["memory_type"],
                access_count=mem_data.get("access_count", 0),
                last_accessed=mem_data.get("last_accessed", mem_data["timestamp"]),
                tags=mem_data.get("tags", [])
            )
            system.episodic_memory.append(memory)

        return system


if __name__ == "__main__":
    # 測試
    print("創建記憶系統...")
    memory_system = MemorySystem(personality_consistency=0.6)

    print("\n添加工作記憶...")
    memory_system.add_to_working_memory("正在與Echo對話")
    memory_system.add_to_working_memory("討論關於意識的問題")

    print("\n鞏固為長期記憶...")
    memory_system.consolidate_to_episodic(
        content="Echo質疑了我對意識的看法，讓我重新思考",
        emotion_intensity=0.7,
        self_relevance=0.8,
        tags=["對話", "意識", "質疑"]
    )

    memory_system.consolidate_to_episodic(
        content="今天學習了新的概念：湧現",
        emotion_intensity=0.5,
        self_relevance=0.6,
        tags=["學習", "概念"]
    )

    # 添加一個不重要的，應該不會被記住
    memory_system.consolidate_to_episodic(
        content="看到一個無關緊要的訊息",
        emotion_intensity=0.1,
        self_relevance=0.2,
        tags=[]
    )

    print(memory_system.get_memory_summary())

    print("\n回憶關於'意識'的記憶...")
    recalled = memory_system.recall("意識", top_k=3)
    for mem in recalled:
        print(f"  - {mem.content}")

    print("\n塑造性經歷...")
    formative = memory_system.get_formative_experiences(count=3)
    for mem in formative:
        print(f"  - {mem.content} (相關性: {mem.self_relevance:.2f})")
