#!/usr/bin/env python3
"""
Quick Demo: 展示人格模型的基本功能
"""

import torch
from models.personality_transformer import create_personality_model


def main():
    print("=" * 60)
    print("Emergent Personality - Quick Demo")
    print("=" * 60)
    
    # 檢查 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # 創建模型
    print("\n" + "-" * 40)
    print("Creating PersonalityTransformer (small)...")
    model = create_personality_model("small")
    model = model.to(device)
    
    # 顯示參數量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # 顯示初始人格
    print("\n" + "-" * 40)
    print("Initial Personality:")
    personality = model.get_personality_summary()
    
    print(f"  Stage: {personality['current_stage']}")
    print(f"  Interactions: {personality['interaction_count']}")
    print("\n  Traits:")
    for trait, value in list(personality['traits'].items())[:8]:
        bar = "█" * int(value * 20) + "░" * (20 - int(value * 20))
        print(f"    {trait:20s} [{bar}] {value:.3f}")
    
    # 測試前向傳播
    print("\n" + "-" * 40)
    print("Testing forward pass...")
    
    # 創建假輸入
    batch_size = 2
    seq_len = 128
    input_ids = torch.randint(0, 32000, (batch_size, seq_len), device=device)
    
    # 前向傳播
    with torch.no_grad():
        outputs = model(input_ids, return_self_model=True)
    
    print(f"  Input shape: {input_ids.shape}")
    print(f"  Output logits shape: {outputs['logits'].shape}")
    print(f"  Memory gate value: {outputs.get('memory_info', {}).get('gate_value', 'N/A')}")
    
    if "self_model" in outputs:
        consistency = outputs["self_model"]["consistency_score"].mean().item()
        print(f"  Self-model consistency: {consistency:.3f}")
    
    # 模擬一些互動
    print("\n" + "-" * 40)
    print("Simulating interactions...")
    
    for i in range(5):
        model.update_from_interaction(experience_quality=0.5)
    
    print(f"  After 5 interactions:")
    new_personality = model.get_personality_summary()
    print(f"    Interactions: {new_personality['interaction_count']}")
    
    # 測試生成
    print("\n" + "-" * 40)
    print("Testing generation (note: model is untrained)...")
    
    # 簡單的 prompt
    prompt = torch.randint(0, 32000, (1, 10), device=device)
    
    with torch.no_grad():
        generated = model.generate(
            prompt, 
            max_new_tokens=20,
            temperature=0.8,
            do_sample=True
        )
    
    print(f"  Input tokens: {prompt.shape[1]}")
    print(f"  Generated tokens: {generated.shape[1]}")
    
    # 比較兩個隨機初始化的模型
    print("\n" + "-" * 40)
    print("Comparing two randomly initialized models...")
    
    torch.manual_seed(42)
    model1 = create_personality_model("small")
    
    torch.manual_seed(123)
    model2 = create_personality_model("small")
    
    p1 = model1.get_personality_summary()["traits"]
    p2 = model2.get_personality_summary()["traits"]
    
    print("\n  Trait comparison:")
    print(f"  {'Trait':<20s} {'Model 1':<10s} {'Model 2':<10s} {'Diff':<10s}")
    print("  " + "-" * 50)
    
    for trait in list(p1.keys())[:8]:
        v1, v2 = p1[trait], p2[trait]
        diff = abs(v1 - v2)
        print(f"  {trait:<20s} {v1:<10.3f} {v2:<10.3f} {diff:<10.3f}")
    
    print("\n" + "=" * 60)
    print("Demo Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Prepare training data (JSONL format)")
    print("2. Run: bash scripts/run_training.sh")
    print("3. Or: python -m training.developmental_trainer")


if __name__ == "__main__":
    main()
