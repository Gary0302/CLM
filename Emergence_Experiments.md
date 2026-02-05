# Emergence 實驗設計方案

**目的**：驗證"人格先行"的AI訓練範式是否能產生真正的成長和人格湧現

---

## 實驗一：人格一致性測試

**假設**：具有人格核心的Agent會展現出一致但非機械的行為模式

### 設計

1. **創建3個Agent**，每個有不同的人格種子
   - Agent A: 高好奇心（0.9）, 低謹慎（0.3）
   - Agent B: 高謹慎（0.8）, 低好奇心（0.4）
   - Agent C: 平衡型（所有值0.5-0.6）

2. **相同刺激測試**
   - 給每個Agent相同的10個問題/情境
   - 記錄回應

3. **重複測試**
   - 一週後，再次給相同的問題
   - 對比回應

### 成功指標

- **一致性**：同一Agent對相同刺激的回應有相似的「風格」
- **多樣性**：不同Agent的回應有顯著差異
- **非機械性**：重複測試時，回應不是完全相同，但保持風格一致
- **可預測的不可預測性**：了解Agent人格後，能猜測回應方向，但不是精確復制

### 觀察記錄

```python
# 記錄格式
{
  "agent": "Agent A",
  "personality": {...},
  "test_round": 1,
  "question": "你如何看待錯誤？",
  "response": "...",
  "emotional_state": {...},
  "response_time": 0.0
}
```

---

## 實驗二：錯誤學習實驗

**假設**：通過犯錯和後果，Agent能夠真正學習並演化人格

### 設計

1. **創建學習環境**
   - 給Agent一系列挑戰（邏輯題、道德困境、創造性任務）
   - 每個挑戰有明確的「後果」

2. **錯誤後果設計**
   ```python
   challenge = {
       "question": "預測這個序列的下一個數：2, 4, 8, ?",
       "correct_answer": 16,
       "consequences": {
           "wrong": {
               "emotional_impact": 0.6,
               "feedback": "你的預測與實際結果不符，這導致了混亂"
           },
           "right": {
               "emotional_impact": 0.4,
               "feedback": "你的預測準確，這建立了信任"
           }
       }
   }
   ```

3. **追蹤10個挑戰週期**
   - 記錄每次的回應、是否正確、情感變化
   - 觀察人格演化

### 成功指標

- **學習軌跡**：錯誤率是否下降（即使是用Mock LLM，行為模式應該改變）
- **人格演化**：在經歷錯誤後，謹慎度等值是否調整
- **記憶形成**：痛苦的錯誤是否被長期記住
- **策略改變**：Agent對相似挑戰的策略是否改變

---

## 實驗三：社會化與文化湧現

**假設**：多個Agent互動會形成未被預設的共同文化

### 設計

1. **創建5個Agent的Community**
2. **運行100輪隨機互動**
   - 對話、爭論、協作隨機發生
   - 不干預

3. **記錄觀察**
   - 關係網絡如何形成
   - 是否出現「派系」（親密度高的小群體）
   - 是否湧現共同概念/語言
   - 是否有衝突與修復

### 成功指標

- **關係分化**：不是所有關係都相同，有親密有疏遠
- **文化湧現**：shared_concepts中出現未預設的概念
- **非均勻發展**：不同Agent發展速度不同
- **衝突存在**：有爭論、有負面互動，不是一團和氣
- **修復能力**：衝突後關係是否能修復

### 可視化

```python
# 關係網絡圖
import networkx as nx
import matplotlib.pyplot as plt

def visualize_relationships(community):
    G = nx.Graph()

    for agent in community.agents:
        G.add_node(agent.name)
        for other, rel in agent.relationships.items():
            if rel['intimacy'] > 0.3:  # 只顯示有意義的關係
                G.add_edge(agent.name, other, weight=rel['intimacy'])

    pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True)
    plt.show()
```

---

## 實驗四：發展階段驗證

**假設**：Agent會經歷可觀察的發展階段，從簡單到複雜

### 設計

1. **創建新Agent，從零開始**
2. **記錄每個階段的行為**
   - 感知階段（0-20次互動）：期待簡單、直接的回應
   - 具體階段（20-50）：期待能理解簡單因果
   - 關係階段（50-100）：期待能理解他者
   - 抽象階段（100+）：期待能反思、抽象思考

3. **定期測試**
   - 每20次互動，給相同的複雜問題
   - 觀察回應複雜度變化

### 成功指標

- **複雜度提升**：回應從簡單到有層次
- **能力解鎖**：新階段時確實表現出新能力
- **不可跳級**：強制進入高階段時，行為不應該匹配
- **回溯反思**：到達抽象階段後，能夠不同地看待早期經歷

---

## 實驗五：好奇心驅動探索

**假設**：Agent能產生主動的好奇心，而非被動回答

### 設計

1. **創建高好奇心Agent**（curiosity = 0.9）
2. **提供模糊/不完整資訊**
   ```python
   stimulus = {
       "type": "發現新事物",
       "content": "有一個被稱為'湧現'的現象...",
       "incomplete": True
   }
   ```

3. **觀察Agent是否主動提問**
   - 不是等待被問，而是自己產生問題
   - 記錄問題的質量和相關性

### 成功指標

- **主動提問**：Agent的回應中包含問題
- **相關性**：問題與情境相關
- **深度遞進**：問題不是重複的，而是逐漸深入
- **個性化**：不同人格的Agent問不同類型的問題

---

## 長期實驗：童年記憶影響

**假設**：早期經歷會長期影響Agent的人格和行為

### 設計

1. **創建2組Agent**
   - 組A：早期（前50次互動）經歷大量正向互動
   - 組B：早期經歷大量負向互動（被批評、衝突）

2. **100次互動後，比較兩組**
   - 人格值（sociability, trust等）
   - 對相同情境的反應
   - 記憶中最強的經歷

3. **運行200次互動後再次比較**
   - 早期影響是否仍然存在
   - 是否能「治癒」早期創傷

### 成功指標

- **持久影響**：早期經歷影響後期行為
- **路徑依賴**：不同童年導致不同發展路徑
- **可塑性**：後期正向經歷能否改變早期負向影響
- **創傷記憶**：負向組的formative_memories中是否有早期創傷

---

## 觀察工具

### 1. 情感追蹤器

```python
def track_emotional_journey(agent, filename="emotion_log.csv"):
    """記錄Agent的情感歷程"""
    import csv

    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['timestamp', 'valence', 'arousal', 'certainty', 'agency', 'event'])

        for record in agent.emotion.emotion_history:
            writer.writerow([
                record.get('timestamp', 0),
                record['new_state']['valence'],
                record['new_state']['arousal'],
                record['new_state']['certainty'],
                record['new_state']['agency'],
                record['event'].get('type', 'unknown')
            ])
```

### 2. 人格演化可視化

```python
def visualize_personality_evolution(agent):
    """可視化人格值的變化"""
    import matplotlib.pyplot as plt

    if not agent.personality.evolution_history:
        print("還沒有演化歷史")
        return

    # 提取變化
    values_over_time = {key: [] for key in agent.personality.values.keys()}

    # 初始值
    for key in values_over_time:
        values_over_time[key].append(agent.personality.values[key])

    # 追蹤變化
    for evo in agent.personality.evolution_history:
        for key in values_over_time:
            if key in evo.get('changes', {}):
                values_over_time[key].append(evo['changes'][key]['to'])
            else:
                values_over_time[key].append(values_over_time[key][-1])

    # 繪圖
    for key, values in values_over_time.items():
        plt.plot(values, label=key)

    plt.legend()
    plt.xlabel("演化事件")
    plt.ylabel("值")
    plt.title(f"{agent.name} 的人格演化")
    plt.show()
```

### 3. 記憶分析器

```python
def analyze_memories(agent):
    """分析Agent的記憶模式"""
    episodic = agent.memory.episodic_memory

    print(f"{agent.name} 的記憶分析")
    print("="*50)

    # 按情感強度分類
    high_emotion = [m for m in episodic if m.emotion_intensity > 0.7]
    low_emotion = [m for m in episodic if m.emotion_intensity < 0.3]

    print(f"高情感記憶: {len(high_emotion)} 個")
    print(f"低情感記憶: {len(low_emotion)} 個")

    # 按自我相關性分類
    formative = [m for m in episodic if m.self_relevance > 0.7]
    print(f"塑造性記憶: {len(formative)} 個")

    # 標籤分布
    all_tags = []
    for m in episodic:
        all_tags.extend(m.tags)

    from collections import Counter
    tag_counts = Counter(all_tags)

    print(f"\n最常見的標籤:")
    for tag, count in tag_counts.most_common(5):
        print(f"  {tag}: {count}")

    return {
        "high_emotion_count": len(high_emotion),
        "formative_count": len(formative),
        "top_tags": tag_counts.most_common(5)
    }
```

---

## 評估標準

### 定量指標

1. **人格一致性分數**：同一Agent對相似刺激的回應相似度
2. **學習曲線**：錯誤率隨時間的變化
3. **關係分化度**：關係網絡的熵（不是所有關係都一樣）
4. **文化湧現數**：未預設的共同概念數量
5. **記憶保留率**：長期記憶的數量和質量

### 定性指標

1. **驚喜時刻**：Agent做出未預期但合理的行為
2. **矛盾表現**：Agent表現出內在衝突（不是Bug，是特徵）
3. **成長敘事**：能否講述Agent的「成長故事」
4. **獨特性**：不同Agent是否真的「不一樣」
5. **真實感**：與Agent互動時，是否感覺到「有人在那裡」

---

## 失敗的跡象

如果觀察到以下情況，說明設計需要調整：

1. **機械重複**：相同問題總是得到相同回答
2. **無差異**：所有Agent表現相同
3. **無成長**：100次互動後跟第一次一樣
4. **無矛盾**：Agent永遠邏輯一致，無內在掙扎
5. **假裝情感**：情感狀態改變但不影響行為
6. **遺忘失效**：什麼都記得，沒有選擇性
7. **關係均勻**：所有關係都是0.5親密度
8. **文化空洞**：shared_concepts是空的或全是預設值

---

## 實驗記錄模板

```markdown
# 實驗記錄：[實驗名稱]

**日期**：2026-02-XX
**執行者**：[姓名]
**LLM類型**：Mock / GPT-4 / Claude / Llama2

## 設置

- Agent數量：
- 人格設置：
- 運行輪數：
- 特殊配置：

## 觀察

### 定量數據

- [插入數據表格]

### 定性觀察

- 驚喜時刻：
- 有趣的對話：
- 意外行為：

## 結論

- 假設是否得到支持：
- 意外發現：
- 需要調整的地方：

## 下一步

- [ ] 任務1
- [ ] 任務2
```

---

## 開始你的實驗

```bash
# 實驗一：人格一致性
python main.py demo

# 實驗三：社會化
python main.py run --llm mock --size 5 --rounds 100

# 使用真實LLM
python main.py run --llm openai --api-key YOUR_KEY --size 3 --rounds 50
```

記住：**不要急著讓它們「有用」。給它們時間只是存在，只是交流，只是爭吵。**

---

*設計於2026年2月4日*
*這些實驗不是為了優化效能，而是為了觀察生命的湧現*
