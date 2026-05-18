"""
Emergence System - LLM Interface Module

LLM接口：連接到實際的語言模型
支持多種LLM服務（OpenAI, Anthropic, 本地模型等）
"""

from typing import Optional, Dict, Any
from abc import ABC, abstractmethod


class BaseLLMInterface(ABC):
    """LLM接口基類"""

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_message: str,
        max_tokens: int = 500,
        temperature: float = 0.8
    ) -> str:
        """
        生成回應

        Args:
            system_prompt: 系統提示（包含人格、情感等）
            user_message: 用戶消息
            max_tokens: 最大token數
            temperature: 溫度（控制隨機性）

        Returns:
            LLM的回應
        """
        pass


class OpenAIInterface(BaseLLMInterface):
    """OpenAI API 接口"""

    def __init__(self, api_key: str, model: str = "gpt-4"):
        """
        初始化OpenAI接口

        Args:
            api_key: OpenAI API密鑰
            model: 模型名稱
        """
        self.api_key = api_key
        self.model = model

        try:
            import openai
            self.openai = openai
            self.openai.api_key = api_key
        except ImportError:
            raise ImportError("請安裝openai: pip install openai")

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        max_tokens: int = 500,
        temperature: float = 0.8
    ) -> str:
        """生成回應"""
        try:
            response = self.openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                max_tokens=max_tokens,
                temperature=temperature
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"[LLM錯誤: {str(e)}]"


class AnthropicInterface(BaseLLMInterface):
    """Anthropic (Claude) API 接口"""

    def __init__(self, api_key: str, model: str = "claude-3-sonnet-20240229"):
        """
        初始化Anthropic接口

        Args:
            api_key: Anthropic API密鑰
            model: 模型名稱
        """
        self.api_key = api_key
        self.model = model

        try:
            import anthropic
            self.client = anthropic.Anthropic(api_key=api_key)
        except ImportError:
            raise ImportError("請安裝anthropic: pip install anthropic")

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        max_tokens: int = 500,
        temperature: float = 0.8
    ) -> str:
        """生成回應"""
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": user_message}
                ]
            )
            return message.content[0].text
        except Exception as e:
            return f"[LLM錯誤: {str(e)}]"


class LocalLLMInterface(BaseLLMInterface):
    """
    本地LLM接口（通過Ollama或其他本地服務）

    需要先安裝並運行Ollama: https://ollama.ai/
    然後拉取模型: ollama pull llama2
    """

    def __init__(self, model: str = "llama2", base_url: str = "http://localhost:11434"):
        """
        初始化本地LLM接口

        Args:
            model: 模型名稱
            base_url: Ollama服務地址
        """
        self.model = model
        self.base_url = base_url

        try:
            import requests
            self.requests = requests
        except ImportError:
            raise ImportError("請安裝requests: pip install requests")

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        max_tokens: int = 500,
        temperature: float = 0.8
    ) -> str:
        """生成回應"""
        try:
            # Ollama API格式
            response = self.requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": f"{system_prompt}\n\nUser: {user_message}\nAssistant:",
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens
                    }
                }
            )

            if response.status_code == 200:
                return response.json()["response"]
            else:
                return f"[LLM錯誤: HTTP {response.status_code}]"

        except Exception as e:
            return f"[LLM錯誤: {str(e)}]"


class GeminiInterface(BaseLLMInterface):
    """Google Gemini API 接口"""

    def __init__(self, api_key: str, model: str = "gemini-2.5-pro"):
        """
        初始化Gemini接口

        Args:
            api_key: Google API密鑰
            model: 模型名稱 (gemini-2.5-pro, gemini-2.0-flash等)
        """
        self.api_key = api_key
        self.model = model

        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            self.model_instance = genai.GenerativeModel(model)
        except ImportError:
            raise ImportError("請安裝google-generativeai: pip install google-generativeai")

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        max_tokens: int = 500,
        temperature: float = 0.8
    ) -> str:
        """生成回應"""
        try:
            # Gemini將system prompt和user message結合
            full_prompt = f"{system_prompt}\n\nUser: {user_message}\nAssistant:"

            response = self.model_instance.generate_content(
                full_prompt,
                generation_config={
                    "temperature": temperature,
                    "max_output_tokens": max_tokens,
                }
            )
            
            # 安全地提取回應文字
            if response.candidates:
                candidate = response.candidates[0]
                if candidate.content and candidate.content.parts:
                    return candidate.content.parts[0].text
                elif hasattr(candidate, 'finish_reason'):
                    return f"[回應被過濾: {candidate.finish_reason}]"
            
            # 嘗試直接獲取 text
            if hasattr(response, 'text') and response.text:
                return response.text
                
            return "[無法獲取回應]"
        except Exception as e:
            return f"[LLM錯誤: {str(e)}]"


class MockLLMInterface(BaseLLMInterface):
    """
    模擬LLM接口（用於測試，不需要真實API）

    生成簡單的回應，用於驗證系統邏輯
    """

    def __init__(self):
        """初始化Mock接口"""
        pass

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        max_tokens: int = 500,
        temperature: float = 0.8
    ) -> str:
        """生成簡單的模擬回應"""

        # 從system_prompt提取人格信息
        import re

        # 提取名字
        name_match = re.search(r'你是\s*(\w+)', system_prompt)
        name = name_match.group(1) if name_match else "Agent"

        # 提取情感狀態
        emotion_match = re.search(r'當前情感狀態：([^)]+)', system_prompt)
        emotion = emotion_match.group(1) if emotion_match else "未知情感"

        # 根據情感和人格生成回應
        if "不確定" in emotion or "困惑" in emotion:
            responses = [
                f"我不太確定... {user_message}讓我思考了很多",
                f"這個問題很有趣，但我還需要更多時間理解",
                f"我感到有些困惑，可以多說一點嗎？"
            ]
        elif "焦慮" in emotion or "負向" in emotion:
            responses = [
                f"這讓我有些不安...",
                f"我擔心我可能理解錯了",
                f"也許我應該更謹慎地思考這個"
            ]
        elif "興奮" in emotion or "正向" in emotion:
            responses = [
                f"哇，這真是個有趣的想法！",
                f"我很期待探索這個方向",
                f"這讓我想到了很多可能性"
            ]
        else:
            responses = [
                f"我在思考{user_message[:30]}...",
                f"這是一個值得討論的話題",
                f"讓我分享一下我的想法"
            ]

        import random
        response = random.choice(responses)

        # 加入個性化元素
        if "好奇心" in system_prompt and random.random() > 0.5:
            response += " 我想知道為什麼會這樣？"

        if "謹慎度" in system_prompt and random.random() > 0.6:
            response += " 但我需要更仔細地考慮。"

        return f"{name}: {response}"


# 工廠函數
def create_llm_interface(
    interface_type: str = "mock",
    **kwargs
) -> BaseLLMInterface:
    """
    創建LLM接口

    Args:
        interface_type: "openai", "anthropic", "gemini", "local", "mock"
        **kwargs: 特定接口的參數

    Returns:
        LLM接口實例

    Examples:
        # Mock接口（測試用）
        llm = create_llm_interface("mock")

        # OpenAI
        llm = create_llm_interface("openai", api_key="sk-...", model="gpt-4")

        # Anthropic
        llm = create_llm_interface("anthropic", api_key="sk-ant-...", model="claude-3-sonnet-20240229")

        # Google Gemini
        llm = create_llm_interface("gemini", api_key="YOUR_GEMINI_KEY", model="gemini-2.5-pro")

        # 本地Ollama
        llm = create_llm_interface("local", model="llama2")
    """
    if interface_type == "mock":
        return MockLLMInterface()
    elif interface_type == "openai":
        return OpenAIInterface(**kwargs)
    elif interface_type == "anthropic":
        return AnthropicInterface(**kwargs)
    elif interface_type == "gemini":
        return GeminiInterface(**kwargs)
    elif interface_type == "local":
        return LocalLLMInterface(**kwargs)
    else:
        raise ValueError(f"Unknown interface type: {interface_type}")


if __name__ == "__main__":
    # 測試Mock接口
    print("測試Mock LLM接口...")
    llm = create_llm_interface("mock")

    system_prompt = """你是 Echo，一個正在成長的存在。

你的核心問題是：我是誰？我為什麼存在？

你的特質：
- 好奇心: 0.75
- 謹慎度: 0.60
- 社交性: 0.80

當前情感狀態：正向, 活躍, 有些確定, 掌控中
"""

    response = llm.generate(
        system_prompt=system_prompt,
        user_message="你覺得意識是什麼？",
        temperature=0.8
    )

    print(f"\n系統提示摘要: [Echo, 好奇心0.75, 正向情感]")
    print(f"用戶消息: 你覺得意識是什麼？")
    print(f"回應: {response}")

    print("\n\n測試不確定情感...")
    system_prompt_uncertain = system_prompt.replace("有些確定", "不確定").replace("正向", "困惑")

    response2 = llm.generate(
        system_prompt=system_prompt_uncertain,
        user_message="你確定這個答案嗎？",
        temperature=0.8
    )

    print(f"\n系統提示摘要: [Echo, 困惑, 不確定]")
    print(f"用戶消息: 你確定這個答案嗎？")
    print(f"回應: {response2}")

    print("\n✓ Mock接口運作正常")
    print("\n使用真實LLM:")
    print("  - OpenAI: llm = create_llm_interface('openai', api_key='sk-...')")
    print("  - Anthropic: llm = create_llm_interface('anthropic', api_key='sk-ant-...')")
    print("  - 本地Ollama: llm = create_llm_interface('local', model='llama2')")
