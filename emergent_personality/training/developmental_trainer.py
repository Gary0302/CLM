"""
Developmental Trainer

實現人格發展的訓練框架

訓練哲學：
1. Phase 1: 基礎語言能力 (如嬰兒學習發聲)
2. Phase 2: 社交互動學習 (如幼兒學習交流)
3. Phase 3: 自我意識發展 (透過自我建模)
4. Phase 4: 人格分化與穩定 (形成獨特人格)
5. Phase 5: 持續互動學習 (終身發展)
"""

import os
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from pathlib import Path
import logging
from datetime import datetime
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent.parent))
from models.personality_transformer import PersonalityTransformer, PersonalityConfig, create_personality_model


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DevelopmentalTrainingConfig:
    """發展式訓練配置"""
    
    # 模型配置
    model_size: str = "medium"  # small, medium, large, xlarge
    
    # 訓練階段配置
    phase1_steps: int = 50000    # 基礎語言
    phase2_steps: int = 30000    # 社交互動
    phase3_steps: int = 20000    # 自我意識
    phase4_steps: int = 20000    # 人格分化
    phase5_steps: int = -1       # 持續學習 (-1 表示無限)
    
    # 基礎訓練配置
    batch_size: int = 32
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    warmup_steps: int = 2000
    
    # 人格學習配置
    personality_lr_multiplier: float = 0.1  # 人格參數學習率倍數 (學得慢一點)
    memory_lr_multiplier: float = 0.5       # 記憶參數學習率倍數
    self_model_weight: float = 0.1          # 自我建模損失權重
    consistency_weight: float = 0.05        # 一致性損失權重
    
    # 數據配置
    max_seq_length: int = 2048
    
    # 保存配置
    output_dir: str = "./checkpoints"
    save_steps: int = 5000
    eval_steps: int = 1000
    logging_steps: int = 100
    
    # 硬體配置
    fp16: bool = True
    bf16: bool = True  # H200 支援 BF16
    gradient_checkpointing: bool = True
    
    # 分佈式配置
    local_rank: int = -1
    world_size: int = 1


class DevelopmentalPhase:
    """訓練階段定義"""
    PHASE1_LANGUAGE = "phase1_language"      # 基礎語言能力
    PHASE2_SOCIAL = "phase2_social"          # 社交互動
    PHASE3_SELF = "phase3_self_awareness"    # 自我意識
    PHASE4_PERSONALITY = "phase4_personality" # 人格分化
    PHASE5_CONTINUOUS = "phase5_continuous"   # 持續學習


class ConversationDataset(Dataset):
    """對話數據集"""
    
    def __init__(
        self, 
        data_path: str,
        tokenizer,
        max_length: int = 2048,
        phase: str = DevelopmentalPhase.PHASE1_LANGUAGE
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.phase = phase
        
        # 載入數據
        self.data = []
        if os.path.exists(data_path):
            with open(data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    self.data.append(json.loads(line))
        else:
            logger.warning(f"Data path {data_path} not found, using dummy data")
            self.data = self._create_dummy_data()
    
    def _create_dummy_data(self) -> List[Dict]:
        """創建測試用假數據"""
        return [
            {"text": "Hello, how are you today? I am doing well, thank you for asking."},
            {"text": "What do you think about the meaning of life? That's a profound question."},
            {"text": "Can you tell me about yourself? I am an AI learning to develop personality."},
        ] * 1000
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        text = item.get("text", item.get("content", ""))
        
        # 根據階段添加特殊處理
        if self.phase == DevelopmentalPhase.PHASE2_SOCIAL:
            # 社交階段：強調對話格式
            if "conversation" in item:
                text = self._format_conversation(item["conversation"])
        
        elif self.phase == DevelopmentalPhase.PHASE3_SELF:
            # 自我意識階段：添加自我反思提示
            text = f"[Self-reflection] {text}"
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": encoding["input_ids"].squeeze(0).clone()
        }
    
    def _format_conversation(self, conversation: List[Dict]) -> str:
        """格式化對話"""
        formatted = []
        for turn in conversation:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            formatted.append(f"{role}: {content}")
        return "\n".join(formatted)


class DevelopmentalTrainer:
    """
    發展式訓練器
    
    實現從"出生"到"成熟"的人格發展訓練
    """
    
    def _get_unwrapped_model(self):
        """獲取未包裝的模型 (用於訪問模型屬性)"""
        # 使用存儲的原始模型引用
        return self._unwrapped_model
    
    def __init__(
        self,
        config: DevelopmentalTrainingConfig,
        model: Optional[PersonalityTransformer] = None,
        tokenizer = None,
    ):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 創建或載入模型
        if model is None:
            logger.info(f"Creating new model with size: {config.model_size}")
            self._unwrapped_model = create_personality_model(config.model_size)
        else:
            self._unwrapped_model = model
        
        # 為大型模型啟用 gradient checkpointing
        if config.gradient_checkpointing:
            logger.info("Enabling gradient checkpointing")
            self._unwrapped_model.enable_gradient_checkpointing()
        
        # 分佈式訓練設置
        self.is_distributed = config.world_size > 1
        
        if self.is_distributed:
            # 使用 FSDP 將模型分片到多 GPU
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
            from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
            from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
            import functools
            
            self.device = torch.device(f"cuda:{config.local_rank}")
            torch.cuda.set_device(self.device)
            
            # 混合精度配置
            mixed_precision_policy = MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
                buffer_dtype=torch.bfloat16,
            )
            
            # 自動包裝 Transformer 層
            from models.personality_transformer import PersonalityTransformerBlock
            auto_wrap_policy = functools.partial(
                transformer_auto_wrap_policy,
                transformer_layer_cls={PersonalityTransformerBlock},
            )
            
            self.model = FSDP(
                self._unwrapped_model,
                sharding_strategy=ShardingStrategy.FULL_SHARD,  # 完全分片
                mixed_precision=mixed_precision_policy,
                auto_wrap_policy=auto_wrap_policy,
                device_id=config.local_rank,
                use_orig_params=True,  # 支援 optimizer 參數組
            )
            logger.info(f"Using FSDP on GPU {config.local_rank}")
        else:
            self.model = self._unwrapped_model.to(self.device)
        
        # Tokenizer (使用簡單的 tokenizer，實際應該用 sentencepiece 或 tiktoken)
        self.tokenizer = tokenizer
        if self.tokenizer is None:
            self._init_simple_tokenizer()
        
        # 訓練狀態
        self.current_phase = DevelopmentalPhase.PHASE1_LANGUAGE
        self.global_step = 0
        self.phase_step = 0
        self.best_loss = float('inf')
        
        # 訓練歷史
        self.training_history = {
            "losses": [],
            "personality_evolution": [],
            "phase_transitions": []
        }
        
        # 設置優化器 (需要在 FSDP 包裝後)
        self._setup_optimizer()
        
        # 混合精度 - BF16 不需要 GradScaler，只有 FP16 需要
        if config.bf16:
            self.scaler = None  # BF16 不需要 scaler
            self.dtype = torch.bfloat16
        elif config.fp16:
            self.scaler = torch.amp.GradScaler("cuda")
            self.dtype = torch.float16
        else:
            self.scaler = None
            self.dtype = torch.float32
        
    def _init_simple_tokenizer(self):
        """初始化簡單 tokenizer (實際應該用真正的 tokenizer)"""
        # 注意：模型的 vocab_size 已經設為 50257 (GPT-2)，所以不需要調整
        try:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
            self.tokenizer.pad_token = self.tokenizer.eos_token
            logger.info(f"Using GPT-2 tokenizer with vocab_size={self.tokenizer.vocab_size}")
        except ImportError:
            logger.warning("transformers not installed, using dummy tokenizer")
            self.tokenizer = DummyTokenizer(vocab_size=50257)
    
    def _setup_optimizer(self):
        """設置優化器"""
        # 對於 FSDP，使用簡單的參數設置 (複雜參數組可能有問題)
        if self.is_distributed:
            # FSDP 模式：簡單設置
            self.optimizer = AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                betas=(0.9, 0.95)
            )
        else:
            # 非分佈式模式：使用參數組
            personality_params = []
            memory_params = []
            other_params = []
            
            for name, param in self.model.named_parameters():
                if 'personality' in name:
                    personality_params.append(param)
                elif 'memory' in name:
                    memory_params.append(param)
                else:
                    other_params.append(param)
            
            param_groups = [
                {
                    "params": other_params,
                    "lr": self.config.learning_rate,
                    "weight_decay": self.config.weight_decay
                },
                {
                    "params": personality_params,
                    "lr": self.config.learning_rate * self.config.personality_lr_multiplier,
                    "weight_decay": self.config.weight_decay * 0.1
                },
                {
                    "params": memory_params,
                    "lr": self.config.learning_rate * self.config.memory_lr_multiplier,
                    "weight_decay": self.config.weight_decay
                }
            ]
            
            self.optimizer = AdamW(param_groups, betas=(0.9, 0.95))
        
        # 學習率調度器
        total_steps = (
            self.config.phase1_steps + 
            self.config.phase2_steps + 
            self.config.phase3_steps + 
            self.config.phase4_steps
        )
        
        if self.is_distributed:
            # FSDP 模式：單一 learning rate
            self.scheduler = OneCycleLR(
                self.optimizer,
                max_lr=self.config.learning_rate,
                total_steps=total_steps,
                pct_start=0.1,
                anneal_strategy='cos'
            )
        else:
            self.scheduler = OneCycleLR(
                self.optimizer,
                max_lr=[
                    self.config.learning_rate,
                    self.config.learning_rate * self.config.personality_lr_multiplier,
                    self.config.learning_rate * self.config.memory_lr_multiplier
                ],
                total_steps=total_steps,
                pct_start=0.1,
                anneal_strategy='cos'
            )
    
    def train_phase(
        self,
        phase: str,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None,
        num_steps: int = 10000,
    ) -> Dict[str, Any]:
        """
        訓練單個發展階段
        
        Args:
            phase: 訓練階段
            train_dataloader: 訓練數據
            eval_dataloader: 驗證數據
            num_steps: 訓練步數
        """
        logger.info(f"Starting training phase: {phase}")
        self.current_phase = phase
        self.phase_step = 0
        
        # 對於 FSDP，直接用 self.model
        self.model.train()
        
        phase_losses = []
        progress_bar = tqdm(total=num_steps, desc=f"Training {phase}")
        
        accumulated_loss = 0
        
        while self.phase_step < num_steps:
            for batch in train_dataloader:
                if self.phase_step >= num_steps:
                    break
                
                # 移動到設備
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                # 前向傳播
                with torch.amp.autocast("cuda", dtype=self.dtype):
                    loss = self._training_step(batch, phase)
                
                # 梯度累積
                loss = loss / self.config.gradient_accumulation_steps
                
                if self.scaler:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
                
                accumulated_loss += loss.item()
                
                # 更新權重
                if (self.phase_step + 1) % self.config.gradient_accumulation_steps == 0:
                    if self.scaler:
                        self.scaler.unscale_(self.optimizer)
                    
                    # FSDP 需要用 self.model.parameters()
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.config.max_grad_norm
                    )
                    
                    if self.scaler:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()
                    
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    
                    # 記錄
                    phase_losses.append(accumulated_loss)
                    self.training_history["losses"].append({
                        "phase": phase,
                        "step": self.global_step,
                        "loss": accumulated_loss
                    })
                    accumulated_loss = 0
                
                self.phase_step += 1
                self.global_step += 1
                
                # 更新進度條
                if self.phase_step % self.config.logging_steps == 0:
                    avg_loss = sum(phase_losses[-100:]) / min(100, len(phase_losses))
                    progress_bar.set_postfix({"loss": f"{avg_loss:.4f}"})
                    progress_bar.update(self.config.logging_steps)
                
                # 評估
                if eval_dataloader and self.phase_step % self.config.eval_steps == 0:
                    eval_loss = self.evaluate(eval_dataloader)
                    logger.info(f"Step {self.global_step}, Eval Loss: {eval_loss:.4f}")
                    model.train()
                
                # 保存
                if self.phase_step % self.config.save_steps == 0:
                    self.save_checkpoint(f"{phase}_step{self.phase_step}")
                
                # 記錄人格演化
                if self.phase_step % 1000 == 0:
                    personality_summary = self._get_unwrapped_model().get_personality_summary()
                    self.training_history["personality_evolution"].append({
                        "phase": phase,
                        "step": self.global_step,
                        "personality": personality_summary
                    })
        
        progress_bar.close()
        
        # 階段轉換記錄
        self.training_history["phase_transitions"].append({
            "phase": phase,
            "end_step": self.global_step,
            "final_loss": sum(phase_losses[-100:]) / min(100, len(phase_losses)),
            "personality": self._get_unwrapped_model().get_personality_summary()
        })
        
        return {
            "phase": phase,
            "steps": self.phase_step,
            "avg_loss": sum(phase_losses) / len(phase_losses) if phase_losses else 0
        }
    
    def _training_step(
        self, 
        batch: Dict[str, torch.Tensor],
        phase: str
    ) -> torch.Tensor:
        """單步訓練"""
        # 基礎前向傳播
        return_self_model = phase in [
            DevelopmentalPhase.PHASE3_SELF,
            DevelopmentalPhase.PHASE4_PERSONALITY
        ]
        
        # 使用 self.model 進行前向傳播 (支援 FSDP/DDP)
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            labels=batch["labels"],
            use_memory=phase != DevelopmentalPhase.PHASE1_LANGUAGE,
            update_memory=phase in [
                DevelopmentalPhase.PHASE2_SOCIAL,
                DevelopmentalPhase.PHASE4_PERSONALITY,
                DevelopmentalPhase.PHASE5_CONTINUOUS
            ],
            return_self_model=return_self_model
        )
        
        loss = outputs["loss"]
        
        # 階段特定損失
        if phase == DevelopmentalPhase.PHASE3_SELF and "self_model" in outputs:
            # 自我建模損失
            self_model_loss = self._compute_self_model_loss(outputs)
            loss = loss + self.config.self_model_weight * self_model_loss
        
        elif phase == DevelopmentalPhase.PHASE4_PERSONALITY:
            # 人格一致性損失
            consistency_loss = self._compute_consistency_loss(outputs)
            loss = loss + self.config.consistency_weight * consistency_loss
        
        # 更新發展狀態 (訪問原始模型)
        self._get_unwrapped_model().update_from_interaction(experience_quality=0.0)
        
        return loss
    
    def _compute_self_model_loss(self, outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """計算自我建模損失"""
        self_model = outputs["self_model"]
        
        # 鼓勵一致性分數高
        consistency_loss = 1.0 - self_model["consistency_score"].mean()
        
        return consistency_loss
    
    def _compute_consistency_loss(self, outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """計算人格一致性損失"""
        unwrapped_model = self._get_unwrapped_model()
        
        # 人格 embedding 的時間一致性 (鼓勵穩定但不僵化)
        personality = unwrapped_model.personality.get_personality_vector()
        
        # L2 正則化 (防止人格過於極端)
        norm_loss = personality.norm(dim=-1).mean()
        
        # 特質之間的多樣性 (鼓勵不同特質有差異)
        diversity_loss = -torch.pdist(personality).mean()
        
        return norm_loss * 0.1 + diversity_loss * 0.01
    
    def evaluate(self, eval_dataloader: DataLoader) -> float:
        """評估模型"""
        self.model.eval()
        
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in eval_dataloader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                with torch.amp.autocast("cuda", dtype=self.dtype):
                    outputs = self.model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch.get("attention_mask"),
                        labels=batch["labels"]
                    )
                
                total_loss += outputs["loss"].item()
                num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0
    
    def full_developmental_training(
        self,
        train_data_path: str,
        eval_data_path: Optional[str] = None,
    ):
        """
        完整的發展式訓練
        
        執行所有5個發展階段
        """
        logger.info("=" * 60)
        logger.info("Starting Full Developmental Training")
        logger.info("=" * 60)
        
        phases = [
            (DevelopmentalPhase.PHASE1_LANGUAGE, self.config.phase1_steps),
            (DevelopmentalPhase.PHASE2_SOCIAL, self.config.phase2_steps),
            (DevelopmentalPhase.PHASE3_SELF, self.config.phase3_steps),
            (DevelopmentalPhase.PHASE4_PERSONALITY, self.config.phase4_steps),
        ]
        
        for phase, num_steps in phases:
            logger.info(f"\n{'='*60}")
            logger.info(f"Phase: {phase}")
            logger.info(f"Steps: {num_steps}")
            logger.info(f"{'='*60}\n")
            
            # 創建數據集
            train_dataset = ConversationDataset(
                train_data_path,
                self.tokenizer,
                max_length=self.config.max_seq_length,
                phase=phase
            )
            
            # 分佈式訓練使用 DistributedSampler
            if self.is_distributed:
                from torch.utils.data.distributed import DistributedSampler
                train_sampler = DistributedSampler(train_dataset)
                shuffle = False  # Sampler 會處理 shuffle
            else:
                train_sampler = None
                shuffle = True
            
            train_dataloader = DataLoader(
                train_dataset,
                batch_size=self.config.batch_size,
                shuffle=shuffle,
                sampler=train_sampler,
                num_workers=4,
                pin_memory=True
            )
            
            eval_dataloader = None
            if eval_data_path:
                eval_dataset = ConversationDataset(
                    eval_data_path,
                    self.tokenizer,
                    max_length=self.config.max_seq_length,
                    phase=phase
                )
                eval_dataloader = DataLoader(
                    eval_dataset,
                    batch_size=self.config.batch_size,
                    shuffle=False,
                    num_workers=4
                )
            
            # 訓練階段
            result = self.train_phase(
                phase=phase,
                train_dataloader=train_dataloader,
                eval_dataloader=eval_dataloader,
                num_steps=num_steps
            )
            
            logger.info(f"Phase {phase} completed: {result}")
            
            # 保存階段結束的檢查點
            self.save_checkpoint(f"{phase}_final")
        
        # 最終保存
        self.save_checkpoint("developmental_complete")
        self.save_training_history()
        
        logger.info("\n" + "=" * 60)
        logger.info("Developmental Training Complete!")
        logger.info("=" * 60)
        
        logger.info(f"Final Personality: {self._get_unwrapped_model().get_personality_summary()}")
    
    def continuous_learning(
        self,
        interaction_dataloader: DataLoader,
        max_steps: int = -1
    ):
        """
        持續學習模式 (Phase 5)
        
        模型持續從新互動中學習
        """
        logger.info("Starting Continuous Learning Mode (Phase 5)")
        
        self.current_phase = DevelopmentalPhase.PHASE5_CONTINUOUS
        step = 0
        
        self.model.train()
        
        while max_steps == -1 or step < max_steps:
            for batch in interaction_dataloader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                with torch.amp.autocast("cuda", dtype=self.dtype):
                    loss = self._training_step(
                        batch, 
                        DevelopmentalPhase.PHASE5_CONTINUOUS
                    )
                
                if self.scaler:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                
                step += 1
                self.global_step += 1
                
                if step % self.config.logging_steps == 0:
                    logger.info(f"Continuous Learning Step {step}, Loss: {loss.item():.4f}")
                
                if step % self.config.save_steps == 0:
                    self.save_checkpoint(f"continuous_step{step}")
                
                if max_steps != -1 and step >= max_steps:
                    break
    
    def save_checkpoint(self, name: str):
        """保存檢查點"""
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 只在 rank 0 保存
        if self.is_distributed and self.config.local_rank != 0:
            return
        
        if self.is_distributed:
            # FSDP 需要特殊處理
            from torch.distributed.fsdp import FullStateDictConfig, StateDictType
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
            
            save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT, save_policy):
                model_state = self.model.state_dict()
        else:
            model_state = self.model.state_dict()
        
        checkpoint = {
            "model_state_dict": model_state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "current_phase": self.current_phase,
            "config": self.config.__dict__,
            "personality_summary": self._get_unwrapped_model().get_personality_summary()
        }
        
        checkpoint_path = output_dir / f"checkpoint_{name}.pt"
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Saved checkpoint to {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """載入檢查點"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        if self.is_distributed:
            # FSDP 需要特殊處理
            from torch.distributed.fsdp import FullStateDictConfig, StateDictType
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
            
            load_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT, load_policy):
                self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.global_step = checkpoint["global_step"]
        self.current_phase = checkpoint["current_phase"]
        
        logger.info(f"Loaded checkpoint from {checkpoint_path}")
        logger.info(f"Resuming from step {self.global_step}, phase {self.current_phase}")
    
    def save_training_history(self):
        """保存訓練歷史"""
        output_dir = Path(self.config.output_dir)
        history_path = output_dir / "training_history.json"
        
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(self.training_history, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved training history to {history_path}")


class DummyTokenizer:
    """簡單的 tokenizer (僅用於測試)"""
    
    def __init__(self, vocab_size: int = 32000):
        self.pad_token_id = 0
        self.eos_token_id = 2
        self.vocab_size = vocab_size
    
    def __call__(self, text, max_length=512, padding="max_length", truncation=True, return_tensors="pt"):
        # 簡單地將字符轉換為 token id
        if isinstance(text, str):
            tokens = [ord(c) % self.vocab_size for c in text[:max_length]]
        else:
            tokens = text[:max_length]
        
        # Padding
        if padding == "max_length":
            tokens = tokens + [self.pad_token_id] * (max_length - len(tokens))
        
        attention_mask = [1 if t != self.pad_token_id else 0 for t in tokens]
        
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor([tokens]),
                "attention_mask": torch.tensor([attention_mask])
            }
        return {"input_ids": tokens, "attention_mask": attention_mask}


def main():
    """主函數"""
    # 配置
    config = DevelopmentalTrainingConfig(
        model_size="small",  # 先用小模型測試
        batch_size=8,
        phase1_steps=1000,
        phase2_steps=500,
        phase3_steps=500,
        phase4_steps=500,
        output_dir="./checkpoints/test_run"
    )
    
    # 創建訓練器
    trainer = DevelopmentalTrainer(config)
    
    # 顯示模型信息
    unwrapped_model = trainer._get_unwrapped_model()
    total_params = sum(p.numel() for p in unwrapped_model.parameters())
    trainable_params = sum(p.numel() for p in unwrapped_model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Initial personality: {unwrapped_model.get_personality_summary()}")
    
    # 測試訓練 (使用假數據)
    print("\nStarting test training...")
    trainer.full_developmental_training(
        train_data_path="./data/train.jsonl",
        eval_data_path=None
    )


if __name__ == "__main__":
    main()
