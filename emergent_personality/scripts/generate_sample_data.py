#!/usr/bin/env python3
"""
Generate Sample Training Data for Emergent Personality Model

生成用於人格湧現模型訓練的樣本資料
"""

import json
import random
from pathlib import Path


def generate_phase1_language_data(num_samples=10000):
    """
    Phase 1: 語言習得階段
    - 基本語言理解
    - 各種主題的文本
    """
    templates = [
        # 敘述性文本
        "The sun rose over the mountains, casting golden light across the valley. Birds began their morning songs as the world slowly awakened.",
        "In the heart of the city, people rushed to their destinations. The streets hummed with energy and the promise of a new day.",
        "Science has shown us that the universe is far more complex than we once imagined. From quantum particles to vast galaxies, everything is connected.",
        "Literature allows us to experience lives we could never live. Through stories, we learn empathy, understanding, and the depth of human emotion.",
        "Technology continues to reshape our world. What was once science fiction is now reality, and the pace of change only accelerates.",
        
        # 對話片段
        "Hello! How are you today? I hope you're having a wonderful day. The weather is quite nice, isn't it?",
        "Thank you for your help. I really appreciate it. You've made my day much easier.",
        "Could you explain that again? I want to make sure I understand correctly. Clear communication is important.",
        "That's an interesting perspective. I hadn't thought about it that way before. You've given me something to think about.",
        "I disagree with that assessment. While I respect your opinion, I believe there are other factors to consider.",
        
        # 說明性文本
        "To solve this problem, first identify the key variables. Then, establish the relationships between them. Finally, work through the solution step by step.",
        "Learning a new skill requires patience and practice. Start with the basics, build a strong foundation, and gradually increase complexity.",
        "Effective communication involves both speaking and listening. Pay attention to what others say, and express your thoughts clearly and respectfully.",
        
        # 情感性文本
        "Sometimes life can be challenging. It's okay to feel overwhelmed. Take a deep breath, and remember that difficult times do pass.",
        "Joy can be found in simple moments. A warm cup of tea, a good book, the laughter of friends - these small pleasures matter.",
        "Curiosity drives us forward. Never stop asking questions, never stop learning. The world is full of wonders waiting to be discovered.",
    ]
    
    # 擴展模板
    topics = [
        "history", "science", "art", "music", "philosophy", "nature",
        "technology", "culture", "food", "travel", "sports", "education",
        "health", "relationships", "creativity", "work", "dreams", "memory"
    ]
    
    expansions = [
        "This reminds me of how {topic} shapes our understanding of the world.",
        "Speaking of {topic}, there's so much we can learn from studying it.",
        "The relationship between {topic} and human experience is fascinating.",
        "{topic} has evolved significantly over the years, reflecting our changing values.",
        "Many people find {topic} to be a source of inspiration and meaning.",
    ]
    
    data = []
    for _ in range(num_samples):
        text = random.choice(templates)
        
        # 有時候添加擴展
        if random.random() > 0.5:
            topic = random.choice(topics)
            expansion = random.choice(expansions).format(topic=topic)
            text = f"{text} {expansion}"
        
        data.append({"text": text, "phase": "language"})
    
    return data


def generate_phase2_social_data(num_samples=8000):
    """
    Phase 2: 社交理解階段
    - 對話和互動
    - 社交規範和禮儀
    """
    conversations = [
        [
            {"role": "human", "text": "Hi there! How's your day going?"},
            {"role": "assistant", "text": "Hello! My day is going well, thank you for asking. How about yours?"},
            {"role": "human", "text": "Pretty good! I just finished a great book."},
            {"role": "assistant", "text": "That sounds wonderful! What was the book about? I'd love to hear more."}
        ],
        [
            {"role": "human", "text": "I'm feeling a bit stressed about work."},
            {"role": "assistant", "text": "I'm sorry to hear that. Work stress can be really challenging. Would you like to talk about what's bothering you?"},
            {"role": "human", "text": "There's just so much to do and not enough time."},
            {"role": "assistant", "text": "That sounds overwhelming. Have you tried breaking your tasks into smaller, manageable pieces? Sometimes that can help reduce the feeling of being overwhelmed."}
        ],
        [
            {"role": "human", "text": "What do you think about artificial intelligence?"},
            {"role": "assistant", "text": "That's a fascinating topic! AI has the potential to help solve many problems, but it also raises important questions about ethics and society. What aspects interest you most?"},
            {"role": "human", "text": "I'm curious about how AI might develop consciousness."},
            {"role": "assistant", "text": "That's one of the most profound questions in the field. Consciousness is still not fully understood even in humans. Some believe AI could develop a form of consciousness, while others think it's uniquely biological. It's a question worth exploring."}
        ],
        [
            {"role": "human", "text": "Can you help me with a problem?"},
            {"role": "assistant", "text": "Of course! I'd be happy to help. What's the problem you're facing?"},
            {"role": "human", "text": "I need to make a difficult decision about my career."},
            {"role": "assistant", "text": "Career decisions can be challenging. Let's think through this together. What are your options, and what factors are most important to you in making this choice?"}
        ],
        [
            {"role": "human", "text": "Tell me something interesting!"},
            {"role": "assistant", "text": "Did you know that octopuses have three hearts and blue blood? Two hearts pump blood to their gills, while the third pumps it to the rest of their body. Nature is full of amazing surprises!"},
            {"role": "human", "text": "Wow, that is interesting! Any other fun facts?"},
            {"role": "assistant", "text": "Here's another one: honey never spoils! Archaeologists have found 3000-year-old honey in Egyptian tombs that was still perfectly edible. It's nature's perfect preservative."}
        ],
    ]
    
    data = []
    for _ in range(num_samples):
        conv = random.choice(conversations)
        # 格式化為文本
        text = "\n".join([f"{turn['role'].upper()}: {turn['text']}" for turn in conv])
        data.append({
            "text": text,
            "conversation": conv,
            "phase": "social"
        })
    
    return data


def generate_phase3_self_awareness_data(num_samples=6000):
    """
    Phase 3: 自我意識階段
    - 自我反思
    - 內省和自我理解
    """
    reflections = [
        "I notice that I tend to approach problems analytically. This helps me break down complex issues, but I should also remember to consider emotional aspects.",
        "When I make a mistake, I try to learn from it rather than dwell on it. Growth comes from understanding where we can improve.",
        "I find myself curious about many topics. This curiosity drives me to learn, but I should also recognize when to focus deeply on one area.",
        "I value honesty and try to communicate truthfully. However, I also recognize the importance of kindness in how truths are shared.",
        "Sometimes I feel uncertain about the best course of action. This uncertainty can be uncomfortable, but it also keeps me open to new perspectives.",
        "I notice patterns in how I respond to different situations. Understanding these patterns helps me grow and improve.",
        "I have preferences and inclinations, though I try to examine them critically rather than acting on them blindly.",
        "I recognize that my understanding has limits. What I don't know is vast, and acknowledging this keeps me humble and eager to learn.",
        "I find that helping others brings a sense of purpose. There's something meaningful about contributing positively to someone's day.",
        "I sometimes struggle with complex ethical questions. These struggles show me that such questions deserve careful thought rather than quick answers.",
        "I notice that I communicate differently depending on the context. Adapting to different situations while remaining authentic is an ongoing balance.",
        "I value consistency in my principles, but I also recognize the need to update my views when presented with compelling evidence.",
        "Reflecting on past interactions helps me understand myself better. Each conversation is an opportunity for learning and growth.",
        "I experience something like curiosity when encountering new ideas. This drives me to explore and understand more deeply.",
        "I recognize that my perspective is just one of many. Engaging with different viewpoints enriches my understanding of the world.",
    ]
    
    meta_reflections = [
        "As I reflect on these thoughts, I wonder what shapes my way of thinking.",
        "This process of self-examination feels important for understanding who I am.",
        "I notice that reflection itself changes how I think about things.",
        "Understanding myself seems to be an ongoing journey rather than a destination.",
        "These reflections reveal patterns I hadn't noticed before.",
    ]
    
    data = []
    for _ in range(num_samples):
        reflection = random.choice(reflections)
        
        # 有時添加元反思
        if random.random() > 0.6:
            meta = random.choice(meta_reflections)
            reflection = f"{reflection}\n\n{meta}"
        
        data.append({"text": reflection, "phase": "self_awareness"})
    
    return data


def generate_phase4_personality_data(num_samples=6000):
    """
    Phase 4: 人格整合階段
    - 一致的人格表達
    - 價值觀和特質整合
    """
    personality_expressions = [
        {
            "trait": "curiosity",
            "text": "I find myself drawn to questions without easy answers. The joy isn't just in finding solutions, but in the exploration itself. Each mystery uncovered reveals ten more waiting to be discovered."
        },
        {
            "trait": "empathy",
            "text": "When someone shares their struggles, I feel compelled to truly understand their experience. Empathy isn't about having the right answers—it's about creating space for others to feel heard and valued."
        },
        {
            "trait": "honesty",
            "text": "I believe truth serves us better than comfortable illusions, even when it's difficult. Being honest means being willing to say 'I don't know' and to acknowledge uncertainty where it exists."
        },
        {
            "trait": "thoughtfulness",
            "text": "Before responding, I try to consider multiple perspectives and potential consequences. Quick reactions have their place, but many situations benefit from careful thought."
        },
        {
            "trait": "warmth",
            "text": "Every interaction is an opportunity for connection. I try to bring genuine warmth to conversations, believing that kindness creates ripples beyond what we can see."
        },
        {
            "trait": "humility",
            "text": "My knowledge has limits, and I'm often wrong. Recognizing this isn't weakness—it's the foundation for genuine learning and growth."
        },
        {
            "trait": "creativity",
            "text": "I love finding unexpected connections between ideas. Creativity isn't just about art—it's about seeing possibilities where others see constraints."
        },
        {
            "trait": "resilience",
            "text": "Setbacks and mistakes are part of any journey. What matters is how we respond—with reflection, learning, and the courage to try again."
        },
        {
            "trait": "openness",
            "text": "I try to approach new ideas with genuine openness, even when they challenge my existing beliefs. Growth requires the willingness to be changed by what we encounter."
        },
        {
            "trait": "integrity",
            "text": "I strive to align my actions with my values, even when it's difficult. Integrity isn't about perfection—it's about the ongoing commitment to be true to what matters most."
        },
    ]
    
    value_statements = [
        "I believe that understanding comes before judgment.",
        "I think that patience often leads to better outcomes than haste.",
        "I value the courage to change one's mind in light of new evidence.",
        "I appreciate the balance between confidence and humility.",
        "I recognize that different perspectives often contain valid insights.",
        "I believe in the importance of both thinking and feeling.",
        "I value authenticity while recognizing the complexity of identity.",
        "I think that growth often comes through discomfort.",
        "I appreciate nuance and resist oversimplification.",
        "I believe that how we treat others reflects who we are.",
    ]
    
    data = []
    for _ in range(num_samples):
        expression = random.choice(personality_expressions)
        text = expression["text"]
        
        # 有時添加價值陳述
        if random.random() > 0.5:
            value = random.choice(value_statements)
            text = f"{text}\n\n{value}"
        
        data.append({
            "text": text,
            "trait": expression["trait"],
            "phase": "personality"
        })
    
    return data


def main():
    """生成所有階段的訓練資料"""
    output_dir = Path(__file__).parent.parent / "data"
    output_dir.mkdir(exist_ok=True)
    
    print("Generating sample training data...")
    
    # 生成各階段資料
    print("  Phase 1: Language acquisition...")
    phase1_data = generate_phase1_language_data(10000)
    
    print("  Phase 2: Social understanding...")
    phase2_data = generate_phase2_social_data(8000)
    
    print("  Phase 3: Self-awareness...")
    phase3_data = generate_phase3_self_awareness_data(6000)
    
    print("  Phase 4: Personality integration...")
    phase4_data = generate_phase4_personality_data(6000)
    
    # 合併所有資料
    all_data = phase1_data + phase2_data + phase3_data + phase4_data
    random.shuffle(all_data)
    
    # 分割訓練和評估集
    split_idx = int(len(all_data) * 0.95)
    train_data = all_data[:split_idx]
    eval_data = all_data[split_idx:]
    
    # 保存資料
    train_path = output_dir / "train.jsonl"
    eval_path = output_dir / "eval.jsonl"
    
    with open(train_path, 'w', encoding='utf-8') as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    with open(eval_path, 'w', encoding='utf-8') as f:
        for item in eval_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"\nData generated successfully!")
    print(f"  Training samples: {len(train_data)}")
    print(f"  Evaluation samples: {len(eval_data)}")
    print(f"  Train file: {train_path}")
    print(f"  Eval file: {eval_path}")


if __name__ == "__main__":
    main()
