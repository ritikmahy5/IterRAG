#!/bin/bash
# Cluster training without SLURM — run directly on GPU node
# Usage: bash scripts/run_train_cluster.sh

set -euo pipefail

pip install -q -r requirements.txt 2>/dev/null

echo "=== IterRAG Planner (Cluster) ==="
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'none')"
echo ""

# Download data
if [ ! -f data/hotpotqa/hotpot_train_v1.1.json ]; then
    python3 -c "
from datasets import load_dataset
import json
from pathlib import Path
def convert(item):
    ctx = item['context']
    return {'_id': item.get('id',''), 'question': item['question'],
            'answer': item['answer'], 'type': item.get('type',''),
            'level': item.get('level','medium'),
            'supporting_facts': [[sf[0], sf[1]] for sf in item.get('supporting_facts', [])],
            'context': [[str(t), list(s)] for t, s in zip(ctx['title'], ctx['sentences'])]}
Path('data/hotpotqa').mkdir(parents=True, exist_ok=True)
train = load_dataset('hotpotqa/hotpot_qa', 'distractor', split='train')
with open('data/hotpotqa/hotpot_train_v1.1.json', 'w') as f:
    json.dump([convert(item) for item in train], f)
print(f'Downloaded {len(train)} train examples')
"
fi

python3 scripts/train_planner_cluster.py \
    --epochs 3 \
    --batch_size 32 \
    --output_dir checkpoints/planner_h200
