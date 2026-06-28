#!/bin/bash
#SBATCH --job-name=iterrag-abl
#SBATCH --output=logs/abl_%j.out
#SBATCH --error=logs/abl_%j.err
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --export=ALL

# Ablation + bootstrap-CI sweep on one dataset with one generator.
# Args: N  GEN  MAX_CTX  TRAINED_PLANNER  DATASET  DEV_PATH
N=${1:-500}
GEN=${2:-Qwen/Qwen2.5-7B-Instruct}
MAX_CTX=${3:-4000}
TRAINED=${4:-checkpoints/planner_h200/best}
DATASET=${5:-hotpotqa}
DEV_PATH=${6:-}

cd /scratch/mahyavanshi.r/IterRAG
export PYTHONPATH=/scratch/mahyavanshi.r/IterRAG:$PYTHONPATH
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
PY=/home/mahyavanshi.r/.conda/envs/forge/bin/python3

echo "=== IterRAG Ablation ==="
echo "Node: $(hostname) | Date: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "N=$N GEN=$GEN MAX_CTX=$MAX_CTX TRAINED=$TRAINED DATASET=$DATASET"
echo ""

$PY scripts/run_ablation.py "$N" "$GEN" "$MAX_CTX" "$TRAINED" "$DATASET" "$DEV_PATH"

echo "Done: $(date)"
