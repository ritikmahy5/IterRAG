#!/bin/bash
#SBATCH --job-name=iterrag-idx
#SBATCH --output=logs/idx_%j.out
#SBATCH --error=logs/idx_%j.err
#SBATCH --time=6:00:00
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
echo "=== Build open-domain index ==="; echo "Node: $(hostname) | $(date)"; nvidia-smi --query-gpu=name --format=csv,noheader
$PY scripts/build_opendomain_index.py "${1:-BAAI/bge-large-en-v1.5}" "${2:-data/opendomain/hotpotqa}"
echo "Done: $(date)"
