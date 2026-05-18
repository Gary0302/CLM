#!/usr/bin/env python3
"""
Full Developmental Training Script

針對 2x H200 (282GB VRAM) 優化的訓練腳本
"""

import os
import sys
import argparse
import torch
import torch.distributed as dist
from pathlib import Path
from datetime import datetime

# 添加父目錄到路徑
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.personality_transformer import create_personality_model, PersonalityConfig
from training.developmental_trainer import DevelopmentalTrainer, DevelopmentalTrainingConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Emergent Personality Training")
    
    # 模型配置
    parser.add_argument("--model_size", type=str, default="7b",
                        choices=["small", "medium", "large", "xlarge", "7b"],
                        help="Model size")
    
    # 數據配置
    parser.add_argument("--train_data", type=str, required=True,
                        help="Path to training data (JSONL format)")
    parser.add_argument("--eval_data", type=str, default=None,
                        help="Path to evaluation data")
    
    # 訓練配置
    parser.add_argument("--output_dir", type=str, default="./checkpoints",
                        help="Output directory for checkpoints")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size per GPU")
    parser.add_argument("--gradient_accumulation", type=int, default=4,
                        help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--max_seq_length", type=int, default=2048,
                        help="Maximum sequence length")
    
    # 階段配置
    parser.add_argument("--phase1_steps", type=int, default=50000,
                        help="Phase 1 (Language) training steps")
    parser.add_argument("--phase2_steps", type=int, default=30000,
                        help="Phase 2 (Social) training steps")
    parser.add_argument("--phase3_steps", type=int, default=20000,
                        help="Phase 3 (Self-awareness) training steps")
    parser.add_argument("--phase4_steps", type=int, default=20000,
                        help="Phase 4 (Personality) training steps")
    
    # 硬體配置
    parser.add_argument("--fp16", action="store_true",
                        help="Use FP16 training")
    parser.add_argument("--bf16", action="store_true", default=True,
                        help="Use BF16 training (recommended for H200)")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True,
                        help="Use gradient checkpointing to save memory")
    
    # 恢復訓練
    parser.add_argument("--resume_from", type=str, default=None,
                        help="Resume from checkpoint")
    
    # Wandb
    parser.add_argument("--wandb_project", type=str, default="emergent-personality",
                        help="Wandb project name")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                        help="Wandb run name")
    
    return parser.parse_args()


def setup_distributed():
    """設置分佈式訓練"""
    if 'RANK' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
        
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
        
        return rank, world_size, local_rank
    
    return 0, 1, 0


def main():
    args = parse_args()
    
    # 分佈式設置
    rank, world_size, local_rank = setup_distributed()
    
    is_main_process = rank == 0
    
    if is_main_process:
        print("=" * 60)
        print("Emergent Personality Training")
        print("=" * 60)
        print(f"Model size: {args.model_size}")
        print(f"World size: {world_size}")
        print(f"Train data: {args.train_data}")
        print(f"Output dir: {args.output_dir}")
        print("=" * 60)
    
    # 創建配置
    config = DevelopmentalTrainingConfig(
        model_size=args.model_size,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        max_seq_length=args.max_seq_length,
        phase1_steps=args.phase1_steps,
        phase2_steps=args.phase2_steps,
        phase3_steps=args.phase3_steps,
        phase4_steps=args.phase4_steps,
        output_dir=args.output_dir,
        fp16=args.fp16,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        local_rank=local_rank,
        world_size=world_size,
    )
    
    # 創建輸出目錄
    if is_main_process:
        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 保存配置
        import json
        with open(output_path / "config.json", 'w') as f:
            json.dump(vars(args), f, indent=2)
    
    # 初始化 wandb
    if is_main_process:
        try:
            import wandb
            run_name = args.wandb_run_name or f"{args.model_size}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            wandb.init(
                project=args.wandb_project,
                name=run_name,
                config=vars(args)
            )
        except ImportError:
            print("Wandb not installed, skipping logging")
    
    # 創建訓練器
    trainer = DevelopmentalTrainer(config)
    
    # 顯示模型信息
    if is_main_process:
        unwrapped_model = trainer._get_unwrapped_model()
        total_params = sum(p.numel() for p in unwrapped_model.parameters())
        trainable_params = sum(p.numel() for p in unwrapped_model.parameters() if p.requires_grad)
        
        print(f"\nModel Statistics:")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        
        # 分佈式模式下可能無法直接訪問人格摘要
        try:
            print(f"  Initial personality: {unwrapped_model.get_personality_summary()}")
        except Exception:
            print("  Initial personality: (unavailable in distributed mode)")
    
    # 恢復訓練
    if args.resume_from:
        if is_main_process:
            print(f"\nResuming from: {args.resume_from}")
        trainer.load_checkpoint(args.resume_from)
    
    # 開始訓練
    if is_main_process:
        print("\n" + "=" * 60)
        print("Starting Developmental Training")
        print("=" * 60)
    
    trainer.full_developmental_training(
        train_data_path=args.train_data,
        eval_data_path=args.eval_data
    )
    
    # 最終保存
    if is_main_process:
        print("\n" + "=" * 60)
        print("Training Complete!")
        print("=" * 60)
        
        try:
            unwrapped_model = trainer._get_unwrapped_model()
            print(f"Final personality: {unwrapped_model.get_personality_summary()}")
        except Exception:
            print("Final personality: (unavailable)")
        
        try:
            import wandb
            wandb.finish()
        except Exception:
            pass
    
    # 清理分佈式
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
