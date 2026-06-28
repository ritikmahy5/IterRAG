#!/bin/bash
#SBATCH --job-name=iterrag-planner
#SBATCH --output=logs/planner_%j.out
#SBATCH --error=logs/planner_%j.err
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=gpu

set -euo pipefail

echo "=== IterRAG Planner Training ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo ""

# Activate environment (adjust path)
source ~/miniconda3/bin/activate iterrag || conda activate iterrag

# Verify GPU
nvidia-smi
echo ""

cd ~/IterRAG || cd "$(dirname "$0")/.."

# Download data if needed
if [ ! -f data/hotpotqa/hotpot_train_v1.1.json ]; then
    echo "Downloading HotpotQA..."
    python3 -c "
from datasets import load_dataset
import json
from pathlib import Path

def convert(item):
    ctx = item['context']
    return {
        '_id': item.get('id', ''),
        'question': item['question'],
        'answer': item['answer'],
        'type': item.get('type', ''),
        'level': item.get('level', 'medium'),
        'supporting_facts': [[sf[0], sf[1]] for sf in item.get('supporting_facts', [])],
        'context': [[str(t), list(s)] for t, s in zip(ctx['title'], ctx['sentences'])],
    }

Path('data/hotpotqa').mkdir(parents=True, exist_ok=True)
train = load_dataset('hotpotqa/hotpot_qa', 'distractor', split='train')
with open('data/hotpotqa/hotpot_train_v1.1.json', 'w') as f:
    json.dump([convert(item) for item in train], f)
print(f'Downloaded {len(train)} train examples')
"
fi

echo "Starting training..."
python3 scripts/train_planner_cluster.py \
    --epochs 3 \
    --batch_size 32 \
    --grad_accum 1 \
    --output_dir checkpoints/planner_h200

echo ""
echo "=== Training Complete ==="
echo "Checkpoints: checkpoints/planner_h200/"
echo "Date: $(date)"
