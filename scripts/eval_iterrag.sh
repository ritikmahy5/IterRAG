#!/bin/bash
#SBATCH --job-name=iterrag-full
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err
#SBATCH --time=1:00:00
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --export=ALL

cd /scratch/mahyavanshi.r/IterRAG
export TOKENIZERS_PARALLELISM=false

echo "=== IterRAG Full Stack Eval ==="
echo "Node: $(hostname) | Date: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo ""

python3 -c "
import logging, warnings, os
warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

from src.pipeline.orchestrator import run_baseline, run_iterrag

print()
print('--- BASELINE (flan-t5-large, 100 queries) ---')
b = run_baseline(dataset_name='hotpotqa', dev_path='data/hotpotqa/hotpot_dev_distractor_v1.json',
                 generator_model='google/flan-t5-large', max_tokens=128, top_k=5, max_queries=100, output_dir='outputs')
print()
delim = '=' * 55
print(delim)
for k in ['em','f1','recall@5','recall@10']:
    v = b['metrics'].get(k, 0)
    print(f'BASELINE {k}: {v:.4f}')

print()
print('--- IterRAG FUSION (trained planner + learned fusion, 100 queries) ---')
p = run_iterrag(dataset_name='hotpotqa', dev_path='data/hotpotqa/hotpot_dev_distractor_v1.json',
              generator_model='google/flan-t5-large', planner_path='checkpoints/planner_h200/best',
              max_tokens=128, top_k=5, max_plan_steps=5, max_queries=100, output_dir='outputs')
print()
print(delim)
for k in ['em','f1','recall@5','recall@10']:
    bv = b['metrics'].get(k, 0)
    pv = p['metrics'].get(k, 0)
    print(f'{k:>12s}  Baseline={bv:.4f}  IterRAG={pv:.4f}')
print(delim)
"

echo "Done: $(date)"
