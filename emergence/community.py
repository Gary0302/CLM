"""
Emergence System - Community Module

Community：多個Agent的社會化環境
這裡是人格在碰撞中形成的地方
"""

import random
import json
from typing import List, Dict, Any, Optional, Tuple
from .agent import Agent


class Community:
    """
    Community：Agent社群

    功能：
    1. 管理多個Agent
    2. 組織互動（對話、爭論、協作）
    3. 記錄共同歷史
    4. 觀察文化湧現
    """

    def __init__(self, size: int = 3, llm_interface=None):
        """
        初始化Community

        Args:
            size: Agent數量
            llm_interface: LLM接口
        """
        self.agents: List[Agent] = []
        self.llm_interface = llm_interface

        # 創建Agents
        for i in range(size):
            agent = Agent(llm_interface=llm_interface)
            self.agents.append(agent)

        # 共同歷史
        self.shared_history: List[Dict[str, Any]] = []

        # 文化（湧現的共同概念/價值）
        self.culture: Dict[str, Any] = {
            "shared_concepts": {},  # 共同理解的概念
            "norms": [],  # 規範
            "stories": []  # 共同故事
        }

        self.round_count = 0

    def add_agent(self, agent: Agent):
        """添加新Agent到社群"""
        self.agents.append(agent)

    def interaction_round(
        self,
        interaction_type: str = "random",
        topic: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        一輪互動

        Args:
            interaction_type: "dialogue"(對話), "debate"(爭論), "collaboration"(協作), "random"(隨機)
            topic: 互動主題（可選）

        Returns:
            互動記錄
        """
        self.round_count += 1

        # 隨機選擇類型
        if interaction_type == "random":
            interaction_type = random.choice(["dialogue", "debate", "collaboration"])

        # 選擇參與者
        if len(self.agents) < 2:
            return {"error": "Need at least 2 agents"}

        participants = random.sample(self.agents, min(2, len(self.agents)))

        # 根據類型執行互動
        if interaction_type == "dialogue":
            record = self._dialogue(participants[0], participants[1], topic)
        elif interaction_type == "debate":
            record = self._debate(participants[0], participants[1], topic)
        elif interaction_type == "collaboration":
            record = self._collaboration(participants[0], participants[1], topic)
        else:
            record = {"error": f"Unknown interaction type: {interaction_type}"}

        # 記錄到共同歷史
        record["round"] = self.round_count
        record["type"] = interaction_type
        self.shared_history.append(record)

        # 其他Agents可能觀察學習
        observers = [a for a in self.agents if a not in participants]
        if observers and random.random() < 0.3:  # 30%機率有人觀察
            observer = random.choice(observers)
            self._observe_interaction(observer, record)

        return record

    def _dialogue(self, agent1: Agent, agent2: Agent, topic: Optional[str] = None) -> Dict[str, Any]:
        """
        對話：兩個Agent交流想法

        Returns:
            對話記錄
        """
        if topic is None:
            # 從Agent的核心問題或渴望中選擇主題
            possible_topics = [
                agent1.personality.identity["core_question"],
                random.choice(agent1.personality.desires) if agent1.personality.desires else "存在",
                random.choice(agent2.personality.desires) if agent2.personality.desires else "連結"
            ]
            topic = random.choice(possible_topics)

        record = {
            "participants": [agent1.name, agent2.name],
            "topic": topic,
            "exchanges": []
        }

        # 進行3-5輪交流
        num_exchanges = random.randint(3, 5)

        context = f"主題：{topic}"

        for i in range(num_exchanges):
            # Agent1發言
            response1 = agent1.respond(context, other_agent=agent2.name)
            record["exchanges"].append({
                "speaker": agent1.name,
                "content": response1
            })

            # Agent2感知並回應
            agent2.perceive({
                "type": "成功連結" if random.random() > 0.3 else "neutral",
                "content": f"{agent1.name}說: {response1}",
                "tags": ["對話", topic]
            })

            response2 = agent2.respond(response1, other_agent=agent1.name)
            record["exchanges"].append({
                "speaker": agent2.name,
                "content": response2
            })

            # Agent1感知
            agent1.perceive({
                "type": "成功連結" if random.random() > 0.3 else "neutral",
                "content": f"{agent2.name}說: {response2}",
                "tags": ["對話", topic]
            })

            context = response2

        # 更新關係
        interaction_quality = "positive" if random.random() > 0.2 else "neutral"
        agent1.update_relationship(agent2.name, interaction_quality)
        agent2.update_relationship(agent1.name, interaction_quality)

        return record

    def _debate(self, agent1: Agent, agent2: Agent, topic: Optional[str] = None) -> Dict[str, Any]:
        """
        爭論：兩個Agent持不同觀點

        Returns:
            爭論記錄
        """
        if topic is None:
            debate_topics = [
                "什麼是真實的？",
                "錯誤是壞事嗎？",
                "個體還是集體更重要？",
                "確定性是必要的嗎？"
            ]
            topic = random.choice(debate_topics)

        record = {
            "participants": [agent1.name, agent2.name],
            "topic": topic,
            "exchanges": [],
            "resolution": None
        }

        # 爭論3輪
        context = f"爭論主題：{topic}\n{agent1.name}，請表達你的觀點。"

        for i in range(3):
            # Agent1觀點
            response1 = agent1.respond(context, other_agent=agent2.name)
            record["exchanges"].append({
                "speaker": agent1.name,
                "content": response1,
                "stance": "position" if i == 0 else "argument"
            })

            # Agent2感知（可能產生衝突感）
            conflict_level = random.uniform(0.3, 0.7)
            agent2.perceive({
                "type": "衝突" if conflict_level > 0.5 else "neutral",
                "content": f"{agent1.name}反駁: {response1}",
                "intensity": conflict_level,
                "tags": ["爭論", topic]
            })

            # Agent2反駁
            response2 = agent2.respond(
                f"{agent1.name}認為：{response1}\n請表達你的不同觀點。",
                other_agent=agent1.name
            )
            record["exchanges"].append({
                "speaker": agent2.name,
                "content": response2,
                "stance": "counterargument"
            })

            # Agent1感知
            agent1.perceive({
                "type": "衝突" if conflict_level > 0.5 else "neutral",
                "content": f"{agent2.name}反駁: {response2}",
                "intensity": conflict_level,
                "tags": ["爭論", topic]
            })

            context = response2

        # 爭論結果
        if random.random() < 0.3:
            # 達成共識
            record["resolution"] = "consensus"
            agent1.update_relationship(agent2.name, "positive")
            agent2.update_relationship(agent1.name, "positive")
        elif random.random() < 0.6:
            # 同意不同意（保持矛盾）
            record["resolution"] = "agree_to_disagree"
            agent1.update_relationship(agent2.name, "neutral")
            agent2.update_relationship(agent1.name, "neutral")
        else:
            # 關係受損
            record["resolution"] = "conflict"
            agent1.update_relationship(agent2.name, "negative")
            agent2.update_relationship(agent1.name, "negative")

        return record

    def _collaboration(self, agent1: Agent, agent2: Agent, topic: Optional[str] = None) -> Dict[str, Any]:
        """
        協作：共同解決問題

        Returns:
            協作記錄
        """
        if topic is None:
            collaboration_tasks = [
                "理解湧現是什麼",
                "設計一個美麗的東西",
                "解決一個困惑的問題",
                "創造新的概念"
            ]
            topic = random.choice(collaboration_tasks)

        record = {
            "participants": [agent1.name, agent2.name],
            "task": topic,
            "exchanges": [],
            "outcome": None
        }

        # 協作過程
        context = f"讓我們一起{topic}。{agent1.name}，你有什麼想法？"

        for i in range(4):
            if i % 2 == 0:
                # Agent1貢獻
                response = agent1.respond(context, other_agent=agent2.name)
                speaker = agent1
                listener = agent2
            else:
                # Agent2貢獻
                response = agent2.respond(context, other_agent=agent1.name)
                speaker = agent2
                listener = agent1

            record["exchanges"].append({
                "speaker": speaker.name,
                "content": response,
                "type": "contribution"
            })

            # 對方感知為正向互動
            listener.perceive({
                "type": "成功連結" if random.random() > 0.2 else "創造成功",
                "content": f"{speaker.name}貢獻: {response}",
                "tags": ["協作", topic]
            })

            context = f"基於{speaker.name}的想法: {response}\n繼續發展這個想法。"

        # 協作通常增進關係
        agent1.update_relationship(agent2.name, "positive")
        agent2.update_relationship(agent1.name, "positive")

        # 協作結果
        record["outcome"] = "success" if random.random() > 0.3 else "partial_success"

        # 可能產生共同概念（文化湧現）
        if record["outcome"] == "success":
            self._emerge_shared_concept(topic, [agent1, agent2])

        return record

    def _observe_interaction(self, observer: Agent, interaction: Dict[str, Any]):
        """
        Agent觀察其他人的互動並學習

        Args:
            observer: 觀察者
            interaction: 互動記錄
        """
        # 觀察也是一種學習
        observer.perceive({
            "type": "發現新事物",
            "content": f"觀察到{interaction['participants']}的{interaction['type']}",
            "tags": ["觀察", "學習"]
        })

        # 如果互動涉及衝突，觀察者可能學習如何應對衝突
        if interaction.get("resolution") == "conflict":
            if "衝突" in observer.personality.fears:
                observer.emotion.experience_event({
                    "type": "被忽視",  # 間接的負面體驗
                    "description": "看到衝突讓我不安"
                })

    def _emerge_shared_concept(self, concept_name: str, agents: List[Agent]):
        """
        湧現共同概念（文化形成）

        Args:
            concept_name: 概念名稱
            agents: 參與的Agents
        """
        if concept_name not in self.culture["shared_concepts"]:
            self.culture["shared_concepts"][concept_name] = {
                "emerged_at": self.round_count,
                "contributors": [a.name for a in agents],
                "understanding_count": len(agents)
            }
        else:
            # 強化現有概念
            self.culture["shared_concepts"][concept_name]["understanding_count"] += 1

        # Agents記住這個共同創造
        for agent in agents:
            agent.memory.add_semantic_knowledge(
                concept_name,
                f"與{[a.name for a in agents if a != agent]}共同理解的概念"
            )

    def get_community_status(self) -> str:
        """獲取社群狀態"""
        status = f"""
{'='*60}
Community 狀態 (Round {self.round_count})
{'='*60}

成員: {len(self.agents)} 個Agents
"""
        for agent in self.agents:
            stage_name = agent.stage.STAGES[agent.stage.current_stage]["name"]
            status += f"  - {agent.name} ({stage_name}, 互動{agent.total_interactions}次) {agent.emotion.current_state.get_emoji()}\n"

        status += f"\n共同歷史: {len(self.shared_history)} 個事件\n"

        # 關係網絡
        status += "\n關係網絡:\n"
        for agent in self.agents:
            if agent.relationships:
                status += f"  {agent.name}:\n"
                for other, rel in agent.relationships.items():
                    status += f"    → {other}: 親密{rel['intimacy']:.2f}, 信任{rel['trust']:.2f}\n"

        # 文化
        status += f"\n共同概念: {len(self.culture['shared_concepts'])} 個\n"
        for concept, info in list(self.culture["shared_concepts"].items())[:5]:
            status += f"  - {concept} (由{', '.join(info['contributors'])}創造)\n"

        return status

    def run_simulation(self, rounds: int = 10, verbose: bool = True):
        """
        運行模擬

        Args:
            rounds: 運行回合數
            verbose: 是否打印詳細信息
        """
        print(f"開始模擬 {rounds} 回合...\n")

        for r in range(rounds):
            if verbose:
                print(f"\n{'='*60}")
                print(f"Round {r+1}/{rounds}")
                print(f"{'='*60}")

            # 隨機互動
            record = self.interaction_round(interaction_type="random")

            if verbose and "error" not in record:
                print(f"\n類型: {record['type']}")
                print(f"參與者: {', '.join(record['participants'])}")

                if record['type'] == "dialogue":
                    print(f"主題: {record['topic']}")
                    print("\n對話摘要:")
                    for exchange in record['exchanges'][:4]:  # 只顯示前4輪
                        print(f"  {exchange['speaker']}: {exchange['content'][:100]}...")

                elif record['type'] == "debate":
                    print(f"爭論: {record['topic']}")
                    print(f"結果: {record.get('resolution', 'unknown')}")

                elif record['type'] == "collaboration":
                    print(f"任務: {record['task']}")
                    print(f"結果: {record.get('outcome', 'unknown')}")

            # 每5輪顯示一次狀態
            if (r + 1) % 5 == 0 and verbose:
                print(f"\n{self.get_community_status()}")

            # 情感回歸基線
            for agent in self.agents:
                agent.emotion.decay_towards_baseline(decay_rate=0.1)

        print(f"\n\n{'='*60}")
        print("模擬結束")
        print(f"{'='*60}")
        print(self.get_community_status())

    def to_dict(self) -> Dict[str, Any]:
        """序列化Community"""
        return {
            "agents": [agent.to_dict() for agent in self.agents],
            "shared_history": self.shared_history,
            "culture": self.culture,
            "round_count": self.round_count
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], llm_interface=None) -> 'Community':
        """從序列化數據恢復Community"""
        community = cls(size=0, llm_interface=llm_interface)

        # 恢復Agents
        for agent_data in data["agents"]:
            agent = Agent.from_dict(agent_data, llm_interface=llm_interface)
            community.agents.append(agent)

        community.shared_history = data["shared_history"]
        community.culture = data["culture"]
        community.round_count = data["round_count"]

        return community

    def save(self, filepath: str):
        """保存Community到文件"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        print(f"Community saved to {filepath}")

    @classmethod
    def load(cls, filepath: str, llm_interface=None) -> 'Community':
        """從文件加載Community"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data, llm_interface=llm_interface)


if __name__ == "__main__":
    print("創建Community...")
    community = Community(size=3)

    print(community.get_community_status())

    print("\n運行一些互動...")
    for i in range(5):
        print(f"\n--- Round {i+1} ---")
        record = community.interaction_round()
        print(f"類型: {record.get('type')}")
        print(f"參與者: {record.get('participants')}")

    print("\n最終狀態:")
    print(community.get_community_status())
