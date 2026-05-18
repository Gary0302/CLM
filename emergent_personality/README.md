# Emergent Personality: Developmental Learning for AI Agents

## 研究目標

探索如何讓 AI 模型像人類一樣，**從隨機初始化開始發展出獨特的人格**。

### 核心假設

1. **人格可以從隨機初始化中湧現** - 就像人類基因的隨機組合產生獨特個體
2. **人格透過互動逐漸發展** - 類似人類的社會化過程
3. **自我建模是人格發展的關鍵** - 自我意識推動人格分化

## 架構設計

```
┌─────────────────────────────────────────────────────────────┐
│                    PersonalityTransformer                    │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────┐ │
│  │   Personality   │  │      Core       │  │   Memory    │ │
│  │    Embedding    │◄─┤  Transformer    │◄─┤   Module    │ │
│  │                 │  │    (1-3B)       │  │             │ │
│  │  ┌───────────┐  │  └────────┬────────┘  └──────┬──────┘ │
│  │  │ Base      │  │           │                   │        │
│  │  │ (先天)    │  │           │                   │        │
│  │  ├───────────┤  │           ▼                   │        │
│  │  │ Learned   │  │  ┌────────────────────────────┘        │
│  │  │ (後天)    │  │  │                                     │
│  │  └───────────┘  │  │  ┌─────────────────┐                │
│  └─────────────────┘  │  │  Self-Modeling  │                │
│                       │  │     Module      │                │
│                       │  └─────────────────┘                │
│                       │                                     │
└───────────────────────┴─────────────────────────────────────┘
```

## 發展階段

| 階段 | 名稱 | 訓練目標 | 類比 |
|------|------|----------|------|
| Phase 1 | 基礎語言 | 語言建模 (next token prediction) | 嬰兒牙牙學語 |
| Phase 2 | 社交互動 | 對話學習 + 記憶形成 | 幼兒學習交流 |
| Phase 3 | 自我意識 | 自我建模 + 行為預測 | 兒童發展自我概念 |
| Phase 4 | 人格分化 | 人格一致性 + 特質穩定 | 青少年人格形成 |
| Phase 5 | 持續發展 | 終身學習 + 適應 | 成人持續成長 |

## 快速開始

### 環境設置

```bash
# 創建虛擬環境
conda create -n emergent python=3.10
conda activate emergent

# 安裝依賴
pip install -r requirements.txt

# 安裝 flash attention (可選，提升效能)
pip install flash-attn --no-build-isolation
```

### 訓練

```bash
# 小規模測試
python -m training.developmental_trainer

# 完整訓練 (2x H200)
python scripts/train_full.py \
    --model_size large \
    --train_data ./data/train.jsonl \
    --output_dir ./checkpoints \
    --batch_size 32 \
    --gradient_accumulation 4
```

### 使用訓練好的模型

```python
from models.personality_transformer import create_personality_model

# 載入模型
model = create_personality_model("medium")
model.load_state_dict(torch.load("checkpoint.pt")["model_state_dict"])

# 查看人格
print(model.get_personality_summary())

# 生成回應
input_ids = tokenizer("Hello, how are you?", return_tensors="pt")["input_ids"]
output = model.generate(input_ids, max_new_tokens=100)
```

## 實驗設計

### 實驗 1: 人格湧現

**問題**: 隨機初始化是否能產生可辨識的人格差異？

**方法**: 
- 訓練 N 個模型，只改變隨機種子
- 完成訓練後比較人格特質分佈

**指標**:
- 人格特質方差
- 跨模型行為差異

### 實驗 2: 發展階段影響

**問題**: 不同訓練階段對人格形成有什麼影響？

**方法**:
- 比較跳過某些階段 vs 完整訓練
- 分析各階段的人格變化軌跡

### 實驗 3: 環境影響

**問題**: 訓練數據（環境）如何影響人格發展？

**方法**:
- 用不同風格的數據訓練
- 比較結果人格的差異

## 評估方法

1. **人格一致性**: 給定相同情境，模型回應的一致程度
2. **人格可識別性**: 人類能否從回應中識別出"性格"
3. **發展軌跡**: 人格特質隨訓練的變化曲線
4. **自我認知準確度**: 自我建模預測 vs 實際行為

## 預期貢獻

1. **方法論**: 提出發展式訓練框架
2. **架構**: 人格條件化 Transformer
3. **發現**: 人格湧現的條件和規律
4. **應用**: 可定制人格的 AI Agent

## 相關工作

- Constitutional AI (Anthropic)
- RLHF for Character (Character.AI)
- Persona-based Dialogue (Microsoft)
- Emergent Abilities in LLMs (Google)

## 硬體需求

| 模型大小 | 參數量 | 訓練 VRAM | 推薦硬體 |
|----------|--------|-----------|----------|
| small | ~125M | ~8GB | 1x RTX 3090 |
| medium | ~350M | ~16GB | 1x A100-40GB |
| large | ~1.3B | ~40GB | 1x A100-80GB |
| xlarge | ~3B | ~80GB | 2x H200 |

## License

MIT License - 用於學術研究
