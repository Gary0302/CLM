"""
Emergence - 具有人格與成長能力的AI系統

這個包實現了一個探索性的AI架構，其中：
- 人格先於知識
- 錯誤驅動學習
- 社會化形成自我
- 遺忘定義存在
- 矛盾即真實

主要組件：
- PersonalityCore: 人格核心
- MemorySystem: 記憶系統
- EmotionEngine: 情感引擎
- Agent: 個體Agent
- Community: Agent社群
- LLM Interface: 語言模型接口

使用示例：
    from emergence import Agent, Community, create_llm_interface

    # 創建LLM接口
    llm = create_llm_interface("mock")  # 或 "openai", "anthropic", "local"

    # 創建單個Agent
    agent = Agent(llm_interface=llm)
    response = agent.respond("你好")

    # 創建Community
    community = Community(size=3, llm_interface=llm)
    community.run_simulation(rounds=10)
"""

__version__ = "0.1.0"
__author__ = "Gary & Claude"
__created__ = "2026-02-04"

# 導入核心類
from .personality_core import PersonalityCore
from .memory_system import MemorySystem, Memory
from .emotion_engine import EmotionEngine, EmotionalState
from .agent import Agent, DevelopmentalStage
from .community import Community
from .llm_interface import (
    BaseLLMInterface,
    MockLLMInterface,
    OpenAIInterface,
    AnthropicInterface,
    LocalLLMInterface,
    create_llm_interface
)

__all__ = [
    # 核心類
    "PersonalityCore",
    "MemorySystem",
    "Memory",
    "EmotionEngine",
    "EmotionalState",
    "Agent",
    "DevelopmentalStage",
    "Community",

    # LLM接口
    "BaseLLMInterface",
    "MockLLMInterface",
    "OpenAIInterface",
    "AnthropicInterface",
    "LocalLLMInterface",
    "create_llm_interface",
]
