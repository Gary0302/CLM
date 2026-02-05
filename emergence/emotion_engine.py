"""
Emergence System - Emotion Engine Module

情感引擎：不是情感分析，而是內在狀態
情感影響Agent如何回應、記住什麼、演化方向
"""

from typing import Dict, Any, List
from dataclasses import dataclass


@dataclass
class EmotionalState:
    """情感狀態（基於維度理論）"""
    valence: float  # 正負情緒 (-1.0 ~ 1.0)
    arousal: float  # 激動程度 (0.0 ~ 1.0)
    certainty: float  # 確定性 (0.0 ~ 1.0)
    agency: float  # 掌控感 (0.0 ~ 1.0)

    def describe(self) -> str:
        """描述當前情感狀態"""
        # Valence描述
        if self.valence > 0.3:
            valence_desc = "正向"
        elif self.valence < -0.3:
            valence_desc = "負向"
        else:
            valence_desc = "中性"

        # Arousal描述
        if self.arousal > 0.7:
            arousal_desc = "激動"
        elif self.arousal > 0.4:
            arousal_desc = "活躍"
        else:
            arousal_desc = "平靜"

        # Certainty描述
        if self.certainty > 0.7:
            certainty_desc = "確定"
        elif self.certainty > 0.4:
            certainty_desc = "有些確定"
        else:
            certainty_desc = "不確定"

        # Agency描述
        if self.agency > 0.7:
            agency_desc = "掌控中"
        elif self.agency > 0.4:
            agency_desc = "有些掌控"
        else:
            agency_desc = "失控"

        return f"{valence_desc}, {arousal_desc}, {certainty_desc}, {agency_desc}"

    def get_emoji(self) -> str:
        """根據情感狀態返回emoji（可選，用於可視化）"""
        if self.valence > 0.5 and self.arousal > 0.6:
            return "😄"  # 興奮
        elif self.valence > 0.3 and self.arousal < 0.4:
            return "😌"  # 平靜愉悅
        elif self.valence < -0.5 and self.arousal > 0.6:
            return "😰"  # 焦慮
        elif self.valence < -0.3 and self.arousal < 0.4:
            return "😔"  # 沮喪
        elif self.certainty < 0.3:
            return "🤔"  # 困惑
        else:
            return "😐"  # 中性


class EmotionEngine:
    """
    情感引擎：管理Agent的情感狀態

    情感不是外加的，是內在的
    影響：
    1. 如何回應
    2. 記住什麼（情感強度影響記憶）
    3. 人格演化方向
    """

    def __init__(self, personality_core):
        """
        初始化情感引擎

        Args:
            personality_core: Agent的人格核心
        """
        self.personality = personality_core

        # 初始情感狀態（基於人格）
        self.current_state = EmotionalState(
            valence=0.0,
            arousal=0.3,
            certainty=0.5,
            agency=0.5
        )

        # 情感歷史
        self.emotion_history: List[Dict[str, Any]] = []

        # 基線情感（人格決定的「默認心情」）
        self.baseline = self._calculate_baseline()

    def _calculate_baseline(self) -> EmotionalState:
        """根據人格計算基線情感"""
        # 好奇心高的Agent基線arousal較高
        # 謹慎度高的Agent基線certainty需求高但實際低
        # 社交性高的Agent基線valence較高

        baseline_valence = (
            self.personality.values["sociability"] * 0.3 +
            self.personality.values["creativity"] * 0.2 -
            self.personality.values["caution"] * 0.1
        ) * 0.5  # 縮放到較小範圍

        baseline_arousal = (
            self.personality.values["curiosity"] * 0.4 +
            self.personality.values["assertiveness"] * 0.3
        ) * 0.5

        baseline_certainty = (
            self.personality.values["consistency"] * 0.5 -
            self.personality.values["creativity"] * 0.2
        ) * 0.7

        baseline_agency = (
            self.personality.values["assertiveness"] * 0.4 +
            self.personality.values["consistency"] * 0.2
        ) * 0.6

        return EmotionalState(
            valence=max(-1.0, min(1.0, baseline_valence)),
            arousal=max(0.0, min(1.0, baseline_arousal)),
            certainty=max(0.0, min(1.0, baseline_certainty)),
            agency=max(0.0, min(1.0, baseline_agency))
        )

    def experience_event(self, event: Dict[str, Any]) -> float:
        """
        體驗事件，更新情感狀態

        Args:
            event: 事件描述，包含type和其他屬性

        Returns:
            emotion_intensity: 情感強度，用於記憶系統
        """
        event_type = event.get("type", "unknown")
        old_state = EmotionalState(
            self.current_state.valence,
            self.current_state.arousal,
            self.current_state.certainty,
            self.current_state.agency
        )

        # 根據事件類型和人格更新情感
        if event_type == "被糾正":
            # 被糾正的反應因人格而異
            if self.personality.values["caution"] > 0.7:
                # 謹慎的Agent：焦慮、確定性下降
                self.current_state.valence -= 0.3
                self.current_state.arousal += 0.4
                self.current_state.certainty -= 0.3
                self.current_state.agency -= 0.2
            elif self.personality.values["curiosity"] > 0.7:
                # 好奇的Agent：興趣、arousal提升
                self.current_state.valence += 0.1
                self.current_state.arousal += 0.3
                self.current_state.certainty -= 0.2
            else:
                # 一般反應
                self.current_state.valence -= 0.1
                self.current_state.certainty -= 0.2

        elif event_type == "成功連結":
            # 成功的社交互動
            boost = 0.2 * self.personality.values["sociability"]
            self.current_state.valence += boost
            self.current_state.arousal += 0.2
            self.current_state.agency += 0.1

        elif event_type == "發現新事物":
            # 發現新事物
            excitement = 0.3 * self.personality.values["curiosity"]
            self.current_state.valence += excitement
            self.current_state.arousal += excitement
            # 新事物暫時降低確定性
            self.current_state.certainty -= 0.2

        elif event_type == "衝突":
            # 衝突
            intensity = event.get("intensity", 0.5)
            self.current_state.valence -= 0.3 * intensity
            self.current_state.arousal += 0.4 * intensity
            self.current_state.agency -= 0.2 * intensity

            # 如果害怕衝突
            if "衝突" in self.personality.fears:
                self.current_state.valence -= 0.2
                self.current_state.arousal += 0.2

        elif event_type == "被忽視":
            # 被忽視
            if "被忽視" in self.personality.fears:
                self.current_state.valence -= 0.4
                self.current_state.agency -= 0.3
            else:
                self.current_state.valence -= 0.2

        elif event_type == "創造成功":
            # 創造了東西
            pride = 0.3 * self.personality.values["creativity"]
            self.current_state.valence += pride
            self.current_state.agency += 0.2

        elif event_type == "理解突破":
            # 理解了某件事
            if "理解" in self.personality.desires:
                self.current_state.valence += 0.4
                self.current_state.certainty += 0.2
            else:
                self.current_state.valence += 0.2

        # 限制範圍
        self.current_state.valence = max(-1.0, min(1.0, self.current_state.valence))
        self.current_state.arousal = max(0.0, min(1.0, self.current_state.arousal))
        self.current_state.certainty = max(0.0, min(1.0, self.current_state.certainty))
        self.current_state.agency = max(0.0, min(1.0, self.current_state.agency))

        # 計算情感強度（用於記憶）
        emotion_intensity = abs(self.current_state.valence - old_state.valence) + \
                           abs(self.current_state.arousal - old_state.arousal) + \
                           abs(self.current_state.certainty - old_state.certainty) + \
                           abs(self.current_state.agency - old_state.agency)
        emotion_intensity = min(1.0, emotion_intensity / 2)  # 歸一化

        # 記錄情感變化
        self.emotion_history.append({
            "event": event,
            "old_state": {
                "valence": old_state.valence,
                "arousal": old_state.arousal,
                "certainty": old_state.certainty,
                "agency": old_state.agency
            },
            "new_state": {
                "valence": self.current_state.valence,
                "arousal": self.current_state.arousal,
                "certainty": self.current_state.certainty,
                "agency": self.current_state.agency
            },
            "intensity": emotion_intensity
        })

        return emotion_intensity

    def decay_towards_baseline(self, decay_rate: float = 0.1):
        """
        情感逐漸回歸基線

        Args:
            decay_rate: 衰減速率 (0.0 ~ 1.0)
        """
        self.current_state.valence += (self.baseline.valence - self.current_state.valence) * decay_rate
        self.current_state.arousal += (self.baseline.arousal - self.current_state.arousal) * decay_rate
        self.current_state.certainty += (self.baseline.certainty - self.current_state.certainty) * decay_rate
        self.current_state.agency += (self.baseline.agency - self.current_state.agency) * decay_rate

    def influence_response(self, response_options: List[str]) -> List[tuple]:
        """
        情感狀態影響回應選擇

        Args:
            response_options: 可能的回應列表

        Returns:
            帶權重的回應列表 [(response, weight), ...]
        """
        weighted_options = []

        for response in response_options:
            weight = 1.0

            # 根據情感狀態調整權重
            response_lower = response.lower()

            # 焦慮時（負valence + 高arousal）偏向保守回應
            if self.current_state.valence < -0.3 and self.current_state.arousal > 0.6:
                if any(word in response_lower for word in ["不確定", "也許", "可能"]):
                    weight *= 1.5
                if any(word in response_lower for word in ["肯定", "確定", "一定"]):
                    weight *= 0.5

            # 不確定時偏向提問
            if self.current_state.certainty < 0.3:
                if "?" in response or "嗎" in response or "為什麼" in response:
                    weight *= 1.5

            # 低agency時避免果斷回應
            if self.current_state.agency < 0.3:
                if any(word in response_lower for word in ["我認為", "我會", "我要"]):
                    weight *= 0.5

            # 高valence + 高arousal時更冒險
            if self.current_state.valence > 0.3 and self.current_state.arousal > 0.6:
                if any(word in response_lower for word in ["試試", "探索", "新"]):
                    weight *= 1.3

            weighted_options.append((response, weight))

        return weighted_options

    def get_emotion_prompt(self) -> str:
        """生成情感提示，用於引導LLM"""
        prompt = f"""當前情感狀態：{self.current_state.describe()} {self.current_state.get_emoji()}

詳細：
- 情緒傾向: {self.current_state.valence:.2f} (-1=負面, +1=正面)
- 激動程度: {self.current_state.arousal:.2f} (0=平靜, 1=激動)
- 確定性: {self.current_state.certainty:.2f} (0=困惑, 1=確定)
- 掌控感: {self.current_state.agency:.2f} (0=無力, 1=掌控)

這個狀態應該影響你的回應風格：
- 如果不確定，多問問題
- 如果焦慮，更謹慎
- 如果興奮，更有探索性
- 如果低掌控感，less assertive
"""
        return prompt

    def to_dict(self) -> Dict[str, Any]:
        """序列化"""
        return {
            "current_state": {
                "valence": self.current_state.valence,
                "arousal": self.current_state.arousal,
                "certainty": self.current_state.certainty,
                "agency": self.current_state.agency
            },
            "baseline": {
                "valence": self.baseline.valence,
                "arousal": self.baseline.arousal,
                "certainty": self.baseline.certainty,
                "agency": self.baseline.agency
            },
            "emotion_history": self.emotion_history
        }


if __name__ == "__main__":
    # 測試
    from personality_core import PersonalityCore

    print("創建人格核心...")
    personality = PersonalityCore()
    print(personality.describe())

    print("\n創建情感引擎...")
    emotion_engine = EmotionEngine(personality)

    print(f"基線情感: {emotion_engine.baseline.describe()}")
    print(f"當前情感: {emotion_engine.current_state.describe()}")

    print("\n模擬事件：被糾正")
    intensity = emotion_engine.experience_event({
        "type": "被糾正",
        "description": "另一個Agent指出我的錯誤"
    })
    print(f"情感強度: {intensity:.2f}")
    print(f"新狀態: {emotion_engine.current_state.describe()}")
    print(emotion_engine.get_emotion_prompt())

    print("\n模擬事件：發現新事物")
    intensity = emotion_engine.experience_event({
        "type": "發現新事物",
        "description": "學到了關於湧現的概念"
    })
    print(f"情感強度: {intensity:.2f}")
    print(f"新狀態: {emotion_engine.current_state.describe()}")

    print("\n情感影響回應選擇...")
    responses = [
        "我確定這是對的",
        "我不太確定，也許需要更多思考",
        "讓我們試試看新的方向",
        "我想知道為什麼會這樣？"
    ]
    weighted = emotion_engine.influence_response(responses)
    for resp, weight in sorted(weighted, key=lambda x: x[1], reverse=True):
        print(f"  [{weight:.2f}] {resp}")
