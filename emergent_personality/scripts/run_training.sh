#!/bin/bash
# Emergent Personality Training Script for 2x H200

# 設置環境變數
export CUDA_VISIBLE_DEVICES=0,1
export TOKENIZERS_PARALLELISM=false

# 訓練配置
MODEL_SIZE="large"  # small, medium, large, xlarge
BATCH_SIZE=32
GRAD_ACCUM=4
MAX_SEQ_LEN=2048

# 路徑配置
TRAIN_DATA="./data/train.jsonl"
OUTPUT_DIR="./checkpoints/run_$(date +%Y%m%d_%H%M%S)"

# 創建輸出目錄
mkdir -p $OUTPUT_DIR

echo "================================================"
echo "Emergent Personality Training"
echo "================================================"
echo "Model: $MODEL_SIZE"
echo "Output: $OUTPUT_DIR"
echo "================================================"

# 單 GPU 訓練
# python scripts/train_full.py \
#     --model_size $MODEL_SIZE \
#     --train_data $TRAIN_DATA \
#     --output_dir $OUTPUT_DIR \
#     --batch_size $BATCH_SIZE \
#     --gradient_accumulation $GRAD_ACCUM \
#     --max_seq_length $MAX_SEQ_LEN \
#     --bf16

# 多 GPU 訓練 (2x H200)
torchrun --nproc_per_node=2 \
    scripts/train_full.py \
    --model_size $MODEL_SIZE \
    --train_data $TRAIN_DATA \
    --output_dir $OUTPUT_DIR \
    --batch_size $BATCH_SIZE \
    --gradient_accumulation $GRAD_ACCUM \
    --max_seq_length $MAX_SEQ_LEN \
    --bf16

echo "================================================"
echo "Training Complete!"
echo "Checkpoints saved to: $OUTPUT_DIR"
echo "================================================"
