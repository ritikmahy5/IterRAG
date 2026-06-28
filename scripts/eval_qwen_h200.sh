#!/bin/bash
#SBATCH --job-name=iterrag-qwen
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err
#SBATCH --time=1:00:00
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --export=ALL

# Baseline vs IterRAG on HotpotQA with a strong local instruct generator
# (Qwen2.5-7B-Instruct) on a single H200. No API key required.
#
# Args: N_QUERIES  GENERATOR  MAX_CTX_CHARS  PLANNER  DATASET  DEV_PATH
N=${1:-200}
GEN=${2:-Qwen/Qwen2.5-7B-Instruct}
MAX_CTX=${3:-4000}
PLANNER=${4:-checkpoints/planner_h200/best}
DATASET=${5:-hotpotqa}
DEV_PATH=${6:-}

cd /scratch/mahyavanshi.r/IterRAG
export PYTHONPATH=/scratch/mahyavanshi.r/IterRAG:$PYTHONPATH
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1            # models are pre-cached; do not hit the network
export TRANSFORMERS_OFFLINE=1
PY=/home/mahyavanshi.r/.conda/envs/forge/bin/python3

echo "=== IterRAG Eval (strong generator) ==="
echo "Node: $(hostname) | Date: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "N=$N GEN=$GEN MAX_CTX=$MAX_CTX PLANNER=$PLANNER"
$PY -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
echo ""

$PY scripts/run_eval_local.py "$N" "$GEN" "$MAX_CTX" "$PLANNER" "$DATASET" "$DEV_PATH"

echo "Done: $(date)"
