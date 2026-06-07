#!/bin/bash
#SBATCH --job-name=parag-eval
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --export=ALL

cd /scratch/mahyavanshi.r/PARAG
export TOKENIZERS_PARALLELISM=false

echo "=== PARAG Evaluation (DeepSeek) ==="
echo "Node: $(hostname) | Date: $(date)"
nvidia-smi --query-gpu=name --format=csv,noheader
echo ""

python3 -c "
import logging, warnings, os
warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

from src.pipeline.orchestrator import run_baseline, run_parag

print()
print('--- BASELINE (DeepSeek) ---')
b = run_baseline(dataset_name='hotpotqa', dev_path='data/hotpotqa/hotpot_dev_distractor_v1.json',
                 generator_model='deepseek-chat', max_tokens=128, top_k=5, max_queries=50, output_dir='outputs')
print()
for k, v in b['metrics'].items():
    if isinstance(v, float):
        m = {k: round(v, 4) for k, v in b['metrics'].items() if isinstance(v, float)}
print('BASELINE:', m)

print()
print('--- PARAG FUSION (DeepSeek) ---')
p = run_parag(dataset_name='hotpotqa', dev_path='data/hotpotqa/hotpot_dev_distractor_v1.json',
              generator_model='deepseek-chat', planner_path='checkpoints/planner_h200/best',
              max_tokens=128, top_k=5, max_plan_steps=5, max_queries=50, output_dir='outputs')
print()
m = {k: round(v, 4) for k, v in p['metrics'].items() if isinstance(v, float)}
print('PARAG_FUSION:', m)

print()
print('=== DONE --===')
"

echo "Done: $(date)"
