#!/bin/bash
# Setup Environment for Emergent Personality Training

echo "================================================"
echo "Setting up Emergent Personality Environment"
echo "================================================"

# 創建虛擬環境
python3 -m venv .venv
source .venv/bin/activate

# 升級 pip
pip install --upgrade pip

# 安裝 PyTorch (CUDA 12.1 for H200)
echo "Installing PyTorch with CUDA 12.1..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 安裝其他依賴
echo "Installing other dependencies..."
pip install transformers accelerate datasets
pip install wandb tensorboard tqdm
pip install numpy scipy scikit-learn
pip install matplotlib seaborn

# 可選：安裝 flash attention (需要 CUDA 編譯)
# pip install flash-attn --no-build-isolation

echo "================================================"
echo "Setup Complete!"
echo "================================================"
echo ""
echo "To activate the environment:"
echo "  source .venv/bin/activate"
echo ""
echo "To run demo:"
echo "  python demo.py"
echo ""
echo "To train:"
echo "  bash scripts/run_training.sh"
