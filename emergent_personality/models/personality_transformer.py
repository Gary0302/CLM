"""
Emergent Personality Transformer

核心架構：讓人格從隨機初始化中湧現，並透過互動持續發展

研究假設：
1. 人格可以從隨機初始化的 embedding 中湧現
2. 透過互動學習，人格會逐漸分化和穩定
3. 自我建模能力是人格發展的關鍵
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
import math


@dataclass
class PersonalityConfig:
    """人格模型配置"""
    # 基礎模型配置
    vocab_size: int = 50257  # GPT-2 vocab size
    hidden_size: int = 2048
    intermediate_size: int = 5504
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    max_position_embeddings: int = 4096
    
    # 人格特有配置
    personality_dim: int = 256          # 人格 embedding 維度
    num_personality_traits: int = 16    # 人格特質數量 (類似 Big Five 但更細緻)
    memory_size: int = 1024             # 記憶槽位數量
    memory_dim: int = 512               # 記憶向量維度
    
    # 發展階段配置
    num_developmental_stages: int = 5   # 發展階段數量
    
    # 訓練配置
    dropout: float = 0.1
    use_cache: bool = True
    
    # 自我建模配置
    self_model_layers: int = 4          # 自我建模模組層數


class RotaryEmbedding(nn.Module):
    """旋轉位置編碼 (RoPE)"""
    def __init__(self, dim, max_position_embeddings=4096, base=10000):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq)
        
    def forward(self, x, seq_len=None):
        if seq_len is None:
            seq_len = x.shape[1]
        t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()


def rotate_half(x):
    """RoPE 輔助函數"""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    """應用旋轉位置編碼"""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class PersonalityEmbedding(nn.Module):
    """
    人格 Embedding 模組
    
    關鍵設計：
    1. personality_base: 從隨機初始化開始，代表"先天"特質
    2. personality_learned: 從互動中學習，代表"後天"發展
    3. developmental_stage: 影響人格表達的發展階段
    """
    
    def __init__(self, config: PersonalityConfig):
        super().__init__()
        self.config = config
        
        # 先天人格基礎 (隨機初始化，訓練時緩慢更新)
        self.personality_base = nn.Parameter(
            torch.randn(config.num_personality_traits, config.personality_dim) * 0.02
        )
        
        # 後天人格發展 (從互動中快速學習)
        self.personality_learned = nn.Parameter(
            torch.zeros(config.num_personality_traits, config.personality_dim)
        )
        
        # 發展階段 embedding
        self.stage_embedding = nn.Embedding(
            config.num_developmental_stages, 
            config.personality_dim
        )
        
        # 人格融合層
        self.personality_fusion = nn.Sequential(
            nn.Linear(config.personality_dim * 2, config.personality_dim),
            nn.GELU(),
            nn.Linear(config.personality_dim, config.personality_dim),
            nn.LayerNorm(config.personality_dim)
        )
        
        # 投影到隱藏層維度
        self.personality_proj = nn.Linear(
            config.personality_dim, 
            config.hidden_size
        )
        
        # 當前發展階段 (可學習的軟標籤)
        self.register_buffer(
            "current_stage", 
            torch.zeros(config.num_developmental_stages)
        )
        self.current_stage[0] = 1.0  # 初始在第一階段
        
        # 互動計數器 (用於發展階段轉換)
        self.register_buffer("interaction_count", torch.tensor(0))
        
    def get_personality_vector(self) -> torch.Tensor:
        """
        獲取當前人格向量
        
        Returns:
            personality: [num_traits, personality_dim]
        """
        # 融合先天和後天
        combined = torch.cat([
            self.personality_base,
            self.personality_learned
        ], dim=-1)
        
        personality = self.personality_fusion(combined)
        
        # 根據發展階段調制
        stage_weights = F.softmax(self.current_stage, dim=0)
        stage_emb = (stage_weights.unsqueeze(-1) * self.stage_embedding.weight).sum(dim=0)
        
        # 人格 + 階段影響
        personality = personality + stage_emb.unsqueeze(0) * 0.1
        
        return personality
    
    def forward(self, batch_size: int) -> torch.Tensor:
        """
        生成 batch 的人格條件向量
        
        Returns:
            personality_hidden: [batch_size, hidden_size]
        """
        personality = self.get_personality_vector()  # [num_traits, personality_dim]
        
        # 聚合所有特質
        aggregated = personality.mean(dim=0)  # [personality_dim]
        
        # 投影到隱藏層維度
        hidden = self.personality_proj(aggregated)  # [hidden_size]
        
        # 擴展到 batch
        return hidden.unsqueeze(0).expand(batch_size, -1)  # [batch_size, hidden_size]
    
    def update_development(self, experience_quality: float = 0.0):
        """
        根據經驗更新發展階段
        
        Args:
            experience_quality: 經驗品質 (-1 到 1)
        """
        self.interaction_count += 1
        
        # 每 1000 次互動有機會進入下一階段
        stage_thresholds = [100, 500, 2000, 5000]
        
        for i, threshold in enumerate(stage_thresholds):
            if self.interaction_count >= threshold and self.current_stage[i+1] < 0.5:
                # 逐漸轉移到下一階段
                transfer_rate = 0.01
                self.current_stage[i] -= transfer_rate
                self.current_stage[i+1] += transfer_rate
                self.current_stage.clamp_(0, 1)
                break
    
    def get_personality_traits(self) -> Dict[str, float]:
        """獲取可解釋的人格特質"""
        personality = self.get_personality_vector().detach()
        
        # 計算每個特質的"強度"
        trait_names = [
            "openness", "conscientiousness", "extraversion", 
            "agreeableness", "neuroticism",  # Big Five
            "curiosity", "creativity", "empathy",
            "assertiveness", "adaptability", "resilience",
            "humor", "patience", "ambition",
            "introspection", "sociability"
        ]
        
        traits = {}
        for i, name in enumerate(trait_names[:self.config.num_personality_traits]):
            # 使用向量的 L2 norm 作為強度指標
            traits[name] = personality[i].norm().item()
            
        return traits


class MemoryModule(nn.Module):
    """
    記憶模組
    
    設計理念：
    1. 短期記憶: Attention 上下文 (在 Transformer 內)
    2. 中期記憶: 可檢索的經驗記憶
    3. 長期記憶: 權重本身 (透過訓練更新)
    """
    
    def __init__(self, config: PersonalityConfig):
        super().__init__()
        self.config = config
        
        # 記憶鍵值存儲
        self.memory_keys = nn.Parameter(
            torch.randn(config.memory_size, config.memory_dim) * 0.02
        )
        self.memory_values = nn.Parameter(
            torch.randn(config.memory_size, config.memory_dim) * 0.02
        )
        
        # 記憶重要性權重
        self.memory_importance = nn.Parameter(
            torch.zeros(config.memory_size)
        )
        
        # 查詢投影
        self.query_proj = nn.Linear(config.hidden_size, config.memory_dim)
        
        # 輸出投影
        self.output_proj = nn.Linear(config.memory_dim, config.hidden_size)
        
        # 門控機制 (決定多少使用記憶)
        self.gate = nn.Sequential(
            nn.Linear(config.hidden_size * 2, config.hidden_size),
            nn.Sigmoid()
        )
        
    def forward(
        self, 
        hidden_states: torch.Tensor,
        update_memory: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        檢索和更新記憶
        
        Args:
            hidden_states: [batch_size, seq_len, hidden_size]
            update_memory: 是否更新記憶
            
        Returns:
            output: 增強後的隱藏狀態
            memory_info: 記憶檢索信息
        """
        batch_size, seq_len, hidden_size = hidden_states.shape
        
        # 使用最後一個 token 作為查詢
        query = self.query_proj(hidden_states[:, -1, :])  # [batch_size, memory_dim]
        
        # 計算注意力權重
        attention_weights = torch.matmul(
            query, 
            self.memory_keys.t()
        ) / math.sqrt(self.config.memory_dim)  # [batch_size, memory_size]
        
        # 加入重要性權重
        attention_weights = attention_weights + self.memory_importance.unsqueeze(0) * 0.1
        attention_weights = F.softmax(attention_weights, dim=-1)
        
        # 檢索記憶
        retrieved = torch.matmul(
            attention_weights, 
            self.memory_values
        )  # [batch_size, memory_dim]
        
        # 投影回隱藏維度
        memory_output = self.output_proj(retrieved)  # [batch_size, hidden_size]
        
        # 門控融合
        gate_input = torch.cat([
            hidden_states[:, -1, :], 
            memory_output
        ], dim=-1)
        gate_value = self.gate(gate_input)
        
        # 更新最後一個位置
        output = hidden_states.clone()
        output[:, -1, :] = hidden_states[:, -1, :] + gate_value * memory_output
        
        memory_info = {
            "attention_weights": attention_weights,
            "gate_value": gate_value.mean().item(),
            "top_memories": attention_weights.topk(5, dim=-1).indices
        }
        
        # 可選：更新記憶
        if update_memory:
            self._update_memory(hidden_states[:, -1, :], attention_weights)
        
        return output, memory_info
    
    def _update_memory(
        self, 
        new_content: torch.Tensor, 
        attention_weights: torch.Tensor
    ):
        """更新記憶 (使用最少使用的槽位)"""
        with torch.no_grad():
            # 找到最不重要的記憶槽位
            least_important_idx = self.memory_importance.argmin()
            
            # 更新該槽位
            new_key = self.query_proj(new_content).mean(dim=0)
            new_value = self.query_proj(new_content).mean(dim=0)
            
            self.memory_keys.data[least_important_idx] = new_key
            self.memory_values.data[least_important_idx] = new_value
            
            # 更新重要性 (新記憶給予中等重要性)
            self.memory_importance.data[least_important_idx] = 0.5
            
            # 衰減其他記憶的重要性
            self.memory_importance.data *= 0.999


class SelfModelingModule(nn.Module):
    """
    自我建模模組
    
    關鍵假設：自我意識和人格發展需要自我建模能力
    這個模組嘗試預測自己的行為和狀態
    """
    
    def __init__(self, config: PersonalityConfig):
        super().__init__()
        self.config = config
        
        # 自我狀態編碼器
        self.state_encoder = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.personality_dim)
        )
        
        # 行為預測器 (預測下一個 token 的分佈特徵)
        self.behavior_predictor = nn.Sequential(
            nn.Linear(config.personality_dim * 2, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size)
        )
        
        # 狀態預測器 (預測互動後的情感/狀態變化)
        self.state_predictor = nn.Sequential(
            nn.Linear(config.personality_dim + config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.personality_dim)
        )
        
        # 自我一致性評估
        self.consistency_evaluator = nn.Sequential(
            nn.Linear(config.personality_dim * 2, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
    def forward(
        self, 
        hidden_states: torch.Tensor,
        personality: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        自我建模前向傳播
        
        Args:
            hidden_states: [batch_size, seq_len, hidden_size]
            personality: [num_traits, personality_dim]
            
        Returns:
            self_model_outputs: 包含預測和一致性評估
        """
        batch_size = hidden_states.shape[0]
        
        # 編碼當前狀態
        current_state = self.state_encoder(
            hidden_states[:, -1, :]
        )  # [batch_size, personality_dim]
        
        # 聚合人格
        personality_agg = personality.mean(dim=0).unsqueeze(0).expand(batch_size, -1)
        
        # 預測行為
        behavior_input = torch.cat([current_state, personality_agg], dim=-1)
        predicted_behavior = self.behavior_predictor(behavior_input)
        
        # 預測狀態變化
        state_input = torch.cat([
            personality_agg,
            hidden_states[:, -1, :]
        ], dim=-1)
        predicted_state = self.state_predictor(state_input)
        
        # 評估一致性 (當前狀態與人格的一致性)
        consistency_input = torch.cat([current_state, personality_agg], dim=-1)
        consistency_score = self.consistency_evaluator(consistency_input)
        
        return {
            "current_state": current_state,
            "predicted_behavior": predicted_behavior,
            "predicted_state": predicted_state,
            "consistency_score": consistency_score
        }
    
    def compute_self_modeling_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        actual_behavior: torch.Tensor,
        actual_next_state: torch.Tensor
    ) -> torch.Tensor:
        """計算自我建模損失"""
        # 行為預測損失
        behavior_loss = F.mse_loss(
            predictions["predicted_behavior"], 
            actual_behavior
        )
        
        # 狀態預測損失
        state_loss = F.mse_loss(
            predictions["predicted_state"],
            actual_next_state
        )
        
        # 一致性正則化 (鼓勵高一致性)
        consistency_loss = -predictions["consistency_score"].mean()
        
        return behavior_loss + state_loss + 0.1 * consistency_loss


class PersonalityAttention(nn.Module):
    """人格條件化的注意力層"""
    
    def __init__(self, config: PersonalityConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        
        # 人格調制 (影響注意力模式)
        self.personality_modulation = nn.Linear(config.hidden_size, self.num_heads)
        
        self.rotary_emb = RotaryEmbedding(self.head_dim)
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        personality_hidden: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        
        # QKV 投影
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        
        # 重塑為多頭
        query_states = query_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        
        # 旋轉位置編碼
        cos, sin = self.rotary_emb(hidden_states, seq_len)
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        
        # GQA 擴展
        key_states = key_states.repeat_interleave(self.num_key_value_groups, dim=1)
        value_states = value_states.repeat_interleave(self.num_key_value_groups, dim=1)
        
        # 注意力分數
        attn_weights = torch.matmul(query_states, key_states.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # 人格調制注意力
        personality_bias = self.personality_modulation(personality_hidden)  # [batch_size, num_heads]
        personality_bias = personality_bias.unsqueeze(-1).unsqueeze(-1)  # [batch_size, num_heads, 1, 1]
        attn_weights = attn_weights + personality_bias * 0.1
        
        # 因果遮罩
        if attention_mask is None:
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=hidden_states.device) * float('-inf'),
                diagonal=1
            )
            attn_weights = attn_weights + causal_mask
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        
        # 注意力輸出
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        
        return self.o_proj(attn_output)


class PersonalityMLP(nn.Module):
    """人格條件化的 MLP"""
    
    def __init__(self, config: PersonalityConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        
        # 人格調制
        self.personality_gate = nn.Linear(config.hidden_size, self.intermediate_size)
        
    def forward(self, x: torch.Tensor, personality_hidden: torch.Tensor) -> torch.Tensor:
        # SwiGLU 變體
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        
        # 人格調制
        personality_mod = torch.sigmoid(self.personality_gate(personality_hidden))
        personality_mod = personality_mod.unsqueeze(1)  # [batch_size, 1, intermediate_size]
        
        intermediate = gate * up * (1 + personality_mod * 0.1)
        
        return self.down_proj(intermediate)


class PersonalityTransformerBlock(nn.Module):
    """單個 Transformer 層"""
    
    def __init__(self, config: PersonalityConfig, layer_idx: int):
        super().__init__()
        self.attention = PersonalityAttention(config, layer_idx)
        self.mlp = PersonalityMLP(config)
        self.input_layernorm = nn.RMSNorm(config.hidden_size)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size)
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        personality_hidden: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Self-attention with residual
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.attention(hidden_states, personality_hidden, attention_mask)
        hidden_states = residual + hidden_states
        
        # MLP with residual
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, personality_hidden)
        hidden_states = residual + hidden_states
        
        return hidden_states


class PersonalityTransformer(nn.Module):
    """
    完整的人格 Transformer 模型
    
    特點：
    1. 人格從隨機初始化中湧現
    2. 透過互動持續學習和發展
    3. 具備自我建模能力
    4. 支援發展階段轉換
    """
    
    def __init__(self, config: PersonalityConfig):
        super().__init__()
        self.config = config
        
        # Token embedding
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        
        # 人格模組
        self.personality = PersonalityEmbedding(config)
        
        # 記憶模組
        self.memory = MemoryModule(config)
        
        # 自我建模模組
        self.self_modeling = SelfModelingModule(config)
        
        # Transformer 層
        self.layers = nn.ModuleList([
            PersonalityTransformerBlock(config, i)
            for i in range(config.num_hidden_layers)
        ])
        
        # 輸出層
        self.norm = nn.RMSNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # 權重綁定
        self.lm_head.weight = self.embed_tokens.weight
        
        # Gradient checkpointing 標記
        self.gradient_checkpointing = False
        
        # 初始化
        self.apply(self._init_weights)
    
    def enable_gradient_checkpointing(self):
        """啟用 gradient checkpointing 來節省記憶體"""
        self.gradient_checkpointing = True
    
    def disable_gradient_checkpointing(self):
        """禁用 gradient checkpointing"""
        self.gradient_checkpointing = False
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_memory: bool = True,
        update_memory: bool = False,
        return_self_model: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        前向傳播
        
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
            labels: [batch_size, seq_len] 用於計算損失
            use_memory: 是否使用記憶模組
            update_memory: 是否更新記憶
            return_self_model: 是否返回自我建模輸出
        """
        batch_size, seq_len = input_ids.shape
        
        # Token embedding
        hidden_states = self.embed_tokens(input_ids)
        
        # 獲取人格條件向量
        personality_hidden = self.personality(batch_size)
        
        # 加入人格影響 (作為額外的 bias)
        hidden_states = hidden_states + personality_hidden.unsqueeze(1) * 0.1
        
        # Transformer 層
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                hidden_states = torch.utils.checkpoint.checkpoint(
                    layer,
                    hidden_states,
                    personality_hidden,
                    attention_mask,
                    use_reentrant=False
                )
            else:
                hidden_states = layer(hidden_states, personality_hidden, attention_mask)
        
        # 記憶增強
        memory_info = None
        if use_memory:
            hidden_states, memory_info = self.memory(hidden_states, update_memory)
        
        # 自我建模
        self_model_output = None
        if return_self_model:
            personality_vectors = self.personality.get_personality_vector()
            self_model_output = self.self_modeling(hidden_states, personality_vectors)
        
        # 輸出
        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)
        
        # 計算損失
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100
            )
        
        outputs = {
            "logits": logits,
            "loss": loss,
            "hidden_states": hidden_states,
            "personality_hidden": personality_hidden,
        }
        
        if memory_info is not None:
            outputs["memory_info"] = memory_info
        
        if self_model_output is not None:
            outputs["self_model"] = self_model_output
        
        return outputs
    
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_p: float = 0.9,
        do_sample: bool = True,
    ) -> torch.Tensor:
        """生成文本"""
        self.eval()
        
        with torch.no_grad():
            for _ in range(max_new_tokens):
                # 限制輸入長度
                if input_ids.shape[1] > self.config.max_position_embeddings:
                    input_ids = input_ids[:, -self.config.max_position_embeddings:]
                
                outputs = self(input_ids, use_memory=True, update_memory=False)
                logits = outputs["logits"][:, -1, :] / temperature
                
                if do_sample:
                    # Top-p sampling
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    
                    indices_to_remove = sorted_indices_to_remove.scatter(
                        1, sorted_indices, sorted_indices_to_remove
                    )
                    logits[indices_to_remove] = float('-inf')
                    
                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = logits.argmax(dim=-1, keepdim=True)
                
                input_ids = torch.cat([input_ids, next_token], dim=1)
                
                # 檢查是否生成結束符 (假設 2 是 EOS)
                if next_token.item() == 2:
                    break
        
        return input_ids
    
    def get_personality_summary(self) -> Dict[str, Any]:
        """獲取人格摘要"""
        traits = self.personality.get_personality_traits()
        stage_weights = F.softmax(self.personality.current_stage, dim=0)
        
        stage_names = ["感知", "具體", "抽象", "整合", "超越"]
        current_stage = stage_names[stage_weights.argmax().item()]
        
        return {
            "traits": traits,
            "current_stage": current_stage,
            "stage_distribution": {
                name: weight.item() 
                for name, weight in zip(stage_names, stage_weights)
            },
            "interaction_count": self.personality.interaction_count.item()
        }
    
    def update_from_interaction(self, experience_quality: float = 0.0):
        """從互動中更新 (用於持續學習)"""
        self.personality.update_development(experience_quality)


# 工廠函數
def create_personality_model(
    size: str = "small",
    **kwargs
) -> PersonalityTransformer:
    """
    創建人格模型
    
    Args:
        size: "small" (125M), "medium" (350M), "large" (1.3B), "xlarge" (3B)
    """
    configs = {
        "small": PersonalityConfig(  # ~125M
            hidden_size=768,
            intermediate_size=2048,
            num_hidden_layers=12,
            num_attention_heads=12,
            num_key_value_heads=12,
        ),
        "medium": PersonalityConfig(  # ~350M
            hidden_size=1024,
            intermediate_size=2816,
            num_hidden_layers=24,
            num_attention_heads=16,
            num_key_value_heads=16,
        ),
        "large": PersonalityConfig(  # ~1.3B
            hidden_size=2048,
            intermediate_size=5504,
            num_hidden_layers=24,
            num_attention_heads=16,
            num_key_value_heads=16,
        ),
        "xlarge": PersonalityConfig(  # ~3B
            hidden_size=2560,
            intermediate_size=6912,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
        ),
        "7b": PersonalityConfig(  # ~7B (類似 Llama-2-7B)
            hidden_size=4096,
            intermediate_size=11008,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=32,  # 可改為 8 使用 GQA 省記憶體
            max_position_embeddings=4096,
        ),
    }
    
    config = configs.get(size, configs["medium"])
    
    # 覆蓋配置
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
    
    return PersonalityTransformer(config)


if __name__ == "__main__":
    # 測試
    print("Creating PersonalityTransformer...")
    model = create_personality_model("small")
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Vocab size: {model.config.vocab_size}")
    
    # 測試前向傳播
    input_ids = torch.randint(0, model.config.vocab_size, (2, 128))
    outputs = model(input_ids, return_self_model=True)
    
    print(f"Logits shape: {outputs['logits'].shape}")
    print(f"Personality summary: {model.get_personality_summary()}")
