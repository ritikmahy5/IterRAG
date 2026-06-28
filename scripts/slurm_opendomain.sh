#!/bin/bash
#SBATCH --job-name=iterrag-od
#SBATCH --output=logs/od_%j.out
#SBATCH --error=logs/od_%j.err
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --partition=gpu
#SBATCH --export=ALL
cd /scratch/mahyavanshi.r/IterRAG
export PYTHONPATH=/scratch/mahyavanshi.r/IterRAG:$PYTHONPATH
export HF_HOME=/scratch/mahyavanshi.r/.cache/huggingface
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TQDM_DISABLE=1
PY=/home/mahyavanshi.r/.conda/envs/forge/bin/python3
echo "=== Open-domain eval ==="; echo "Node: $(hostname) | $(date)"; nvidia-smi --query-gpu=name --format=csv,noheader
$PY scripts/run_opendomain.py "${1:-300}" "${2:-Qwen/Qwen2.5-32B-Instruct}" "${3:-10}" "${4:-6000}" "${5:-checkpoints/planner_h200/best}" "data/opendomain/hotpotqa" "${6:-ircot}"
echo "Done: $(date)"
