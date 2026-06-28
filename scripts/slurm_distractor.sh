#!/bin/bash
#SBATCH --job-name=iterrag-dist
#SBATCH --output=logs/dist_%j.out
#SBATCH --error=logs/dist_%j.err
#SBATCH --time=1:30:00
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --export=ALL

# Standard distractor-setting eval. Args: N GEN MAX_CTX PLANNER DATASET DEV_PATH TOP_K
cd /scratch/mahyavanshi.r/IterRAG
export PYTHONPATH=/scratch/mahyavanshi.r/IterRAG:$PYTHONPATH
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TQDM_DISABLE=1
PY=/home/mahyavanshi.r/.conda/envs/forge/bin/python3
echo "=== IterRAG Distractor Eval ==="; echo "Node: $(hostname) | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY scripts/run_distractor.py "${1:-500}" "${2:-Qwen/Qwen2.5-7B-Instruct}" "${3:-4000}" "${4:-checkpoints/planner_h200/best}" "${5:-hotpotqa}" "${6:-}" "${7:-5}"
echo "Done: $(date)"
