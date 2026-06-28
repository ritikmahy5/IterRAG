#!/bin/bash
#SBATCH --job-name=iterrag-err
#SBATCH --output=logs/err_%j.out
#SBATCH --error=logs/err_%j.err
#SBATCH --time=1:00:00
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --export=ALL

# Per-example error analysis on one dataset.
# Args: N  GEN  MAX_CTX  PLANNER  DATASET  DEV_PATH
N=${1:-200}
GEN=${2:-Qwen/Qwen2.5-7B-Instruct}
MAX_CTX=${3:-4000}
PLANNER=${4:-checkpoints/planner_h200/best}
DATASET=${5:-hotpotqa}
DEV_PATH=${6:-}

cd /scratch/mahyavanshi.r/IterRAG
export PYTHONPATH=/scratch/mahyavanshi.r/IterRAG:$PYTHONPATH
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
PY=/home/mahyavanshi.r/.conda/envs/forge/bin/python3

echo "=== IterRAG Error Analysis ==="
echo "Node: $(hostname) | Date: $(date) | DATASET=$DATASET N=$N GEN=$GEN"
$PY scripts/error_analysis.py "$N" "$GEN" "$MAX_CTX" "$PLANNER" "$DATASET" "$DEV_PATH"
echo "Done: $(date)"
