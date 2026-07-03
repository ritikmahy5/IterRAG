#!/bin/bash
#SBATCH --job-name=iterrag-bench
#SBATCH --output=logs/bench_%j.out
#SBATCH --error=logs/bench_%j.err
#SBATCH --time=1:00:00
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --export=ALL
# Generator batching microbenchmark. Args: GEN N MAX_TOKENS BATCH_SIZES
cd /scratch/mahyavanshi.r/IterRAG
export PYTHONPATH=/scratch/mahyavanshi.r/IterRAG:$PYTHONPATH
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TQDM_DISABLE=1
PY=/home/mahyavanshi.r/.conda/envs/forge/bin/python3
echo "=== batching microbench ==="; echo "Node: $(hostname) | $(date)"; nvidia-smi --query-gpu=name --format=csv,noheader
$PY scripts/bench_batching.py "${1:-Qwen/Qwen2.5-7B-Instruct}" "${2:-64}" "${3:-64}" "${4:-1,2,4,8,16,32}" "${5:-3}"
echo "Done: $(date)"
