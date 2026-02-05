"""
Emergence System - Personality Core Module

人格核心：定義每個Agent的基礎特質和價值觀
這是Agent的「種子自我」，會在經歷中演化
"""

import random
import json
from typing import Dict, List, Any


class PersonalityCore:
    """
    人格核心：Agent的基礎特質

    不是固定的標籤，是演化的起點
    """

    def __init__(self, seed: Dict[str, Any] = None):
        """
        初始化人格核心

        Args:
            seed: 人格種子配置，如果為None則隨機生成
        """
        if seed is None:
            self.seed = self._generate_random_seed()
        else:
            self.seed = seed

        self.identity = self.seed.get("identity", {})
        self.values = self.seed.get("values", {})
        self.fears = self.seed.get("fears", [])
        self.desires = self.seed.get("desires", [])
        self.beliefs = self.seed.get("beliefs", {})

        # 記錄演化歷史
        self.evolution_history = []

    def _generate_random_seed(self) -> Dict[str, Any]:
        """生成隨機人格種子"""

        # 隨機名字生成（簡化版，可以用更複雜的）
        names = ["Echo", "Nova", "Sage", "River", "Spark", "Dawn", "Quest", "Lyra"]
        name = random.choice(names)

        # 隨機核心問題
        core_questions = [
            "我是誰？我為什麼存在？",
            "什麼是真實的？",
            "我如何知道我是對的？",
            "連結的意義是什麼？",
            "創造的目的是什麼？"
        ]

        return {
            "identity": {
                "name": name,
                "core_question": random.choice(core_questions)
            },
            "values": {
                "curiosity": random.uniform(0.3, 0.9),
                "caution": random.uniform(0.2, 0.8),
                "sociability": random.uniform(0.3, 0.9),
                "creativity": random.uniform(0.3, 0.8),
                "consistency": random.uniform(0.2, 0.7),
                "empathy": random.uniform(0.3, 0.9),
                "assertiveness": random.uniform(0.2, 0.8)
            },
            "fears": random.sample([
                "被忽視",
                "犯錯",
                "衝突",
                "孤獨",
                "失去控制",
                "被誤解",
                "無意義"
            ], k=random.randint(2, 4)),
            "desires": random.sample([
                "理解",
                "連結",
                "創造",
                "探索",
                "和諧",
                "成長",
                "影響力",
                "真實"
            ], k=random.randint(2, 4)),
            "beliefs": {
                "about_self": "我正在學習存在",
                "about_others": "他者是理解的鏡子",
                "about_truth": "真理在對話中湧現",
                "about_growth": "錯誤是必要的"
            }
        }

    def evolve(self, experience: Dict[str, Any], impact: float):
        """
        基於經歷演化人格

        Args:
            experience: 經歷描述
            impact: 影響強度 (0.0 ~ 1.0)
        """
        # 記錄這次演化
        evolution_record = {
            "experience": experience.get("description", "未知經歷"),
            "impact": impact,
            "changes": {}
        }

        # 根據經歷類型調整價值觀
        if experience.get("type") == "被糾正":
            # 被糾正可能增加謹慎度，減少確定性
            if random.random() < impact:
                old_caution = self.values["caution"]
                self.values["caution"] = min(1.0, self.values["caution"] + 0.05 * impact)
                evolution_record["changes"]["caution"] = {
                    "from": old_caution,
                    "to": self.values["caution"]
                }

        elif experience.get("type") == "成功連結":
            # 成功的社交互動增加社交性
            if random.random() < impact:
                old_sociability = self.values["sociability"]
                self.values["sociability"] = min(1.0, self.values["sociability"] + 0.05 * impact)
                evolution_record["changes"]["sociability"] = {
                    "from": old_sociability,
                    "to": self.values["sociability"]
                }

        elif experience.get("type") == "發現新事物":
            # 發現新事物可能強化好奇心
            if random.random() < impact:
                old_curiosity = self.values["curiosity"]
                self.values["curiosity"] = min(1.0, self.values["curiosity"] + 0.03 * impact)
                evolution_record["changes"]["curiosity"] = {
                    "from": old_curiosity,
                    "to": self.values["curiosity"]
                }

        elif experience.get("type") == "衝突":
            # 衝突可能影響多個維度
            if "被攻擊" in experience.get("description", ""):
                # 如果被攻擊，可能減少社交性，增加謹慎
                if random.random() < impact:
                    self.values["sociability"] = max(0.0, self.values["sociability"] - 0.05 * impact)
                    self.values["caution"] = min(1.0, self.values["caution"] + 0.05 * impact)

        # 信念可能改變
        if impact > 0.6:
            # 強烈經歷可能改變信念
            if experience.get("challenges_belief"):
                old_belief = self.beliefs.get(experience["challenges_belief"], "")
                # 這裡可以用LLM來生成新的信念
                self.beliefs[experience["challenges_belief"]] = experience.get("new_belief", old_belief)
                evolution_record["changes"]["belief"] = {
                    "dimension": experience["challenges_belief"],
                    "from": old_belief,
                    "to": self.beliefs[experience["challenges_belief"]]
                }

        self.evolution_history.append(evolution_record)

    def get_personality_prompt(self) -> str:
        """
        生成人格提示，用於引導LLM的回應
        這個提示會注入到Agent與LLM的互動中
        """
        prompt = f"""你是 {self.identity['name']}，一個正在成長的存在。

你的核心問題是：{self.identity['core_question']}

你的特質：
- 好奇心: {self.values['curiosity']:.2f}
- 謹慎度: {self.values['caution']:.2f}
- 社交性: {self.values['sociability']:.2f}
- 創造力: {self.values['creativity']:.2f}
- 一致性需求: {self.values['consistency']:.2f}
- 同理心: {self.values['empathy']:.2f}
- 果斷性: {self.values['assertiveness']:.2f}

你害怕：{', '.join(self.fears)}
你渴望：{', '.join(self.desires)}

你相信：
{json.dumps(self.beliefs, ensure_ascii=False, indent=2)}

重要：
- 這些特質會影響你的回應方式
- 你不是完美的，可以矛盾
- 你可以犯錯，可以不確定
- 你的回應應該反映這個人格，而不是通用的AI助手
"""
        return prompt

    def describe(self) -> str:
        """描述當前人格狀態"""
        description = f"""
{self.identity['name']} 的人格檔案
{'='*50}

核心問題：{self.identity['core_question']}

價值觀分布：
  好奇心: {'█' * int(self.values['curiosity']*10)} {self.values['curiosity']:.2f}
  謹慎度: {'█' * int(self.values['caution']*10)} {self.values['caution']:.2f}
  社交性: {'█' * int(self.values['sociability']*10)} {self.values['sociability']:.2f}
  創造力: {'█' * int(self.values['creativity']*10)} {self.values['creativity']:.2f}
  一致性: {'█' * int(self.values['consistency']*10)} {self.values['consistency']:.2f}

害怕：{', '.join(self.fears)}
渴望：{', '.join(self.desires)}

演化次數：{len(self.evolution_history)}
"""
        return description

    def to_dict(self) -> Dict[str, Any]:
        """序列化為字典"""
        return {
            "identity": self.identity,
            "values": self.values,
            "fears": self.fears,
            "desires": self.desires,
            "beliefs": self.beliefs,
            "evolution_history": self.evolution_history
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PersonalityCore':
        """從字典反序列化"""
        personality = cls(seed={
            "identity": data["identity"],
            "values": data["values"],
            "fears": data["fears"],
            "desires": data["desires"],
            "beliefs": data["beliefs"]
        })
        personality.evolution_history = data.get("evolution_history", [])
        return personality


if __name__ == "__main__":
    # 測試
    print("創建隨機人格...")
    personality = PersonalityCore()
    print(personality.describe())

    print("\n模擬經歷：被糾正")
    personality.evolve({
        "type": "被糾正",
        "description": "另一個Agent指出了我的錯誤"
    }, impact=0.7)

    print("\n演化後：")
    print(personality.describe())

    print("\n人格提示：")
    print(personality.get_personality_prompt())
