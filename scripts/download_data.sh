#!/usr/bin/env bash
set -euo pipefail

echo "=== IterRAG Data Download ==="
echo ""

python3 -c "
import json
from pathlib import Path
from datasets import load_dataset

DATA_DIR = Path('data')
DATA_DIR.mkdir(parents=True, exist_ok=True)

def convert(item):
    ctx = item['context']
    titles = ctx['title']
    sents_list = ctx['sentences']
    converted_ctx = []
    for title, sents in zip(titles, sents_list):
        converted_ctx.append([str(title), list(sents)])
    return {
        '_id': item.get('id', ''),
        'question': item['question'],
        'answer': item['answer'],
        'type': item.get('type', ''),
        'level': item.get('level', 'medium'),
        'supporting_facts': [[sf[0], sf[1]] for sf in item.get('supporting_facts', [])],
        'context': converted_ctx,
    }

for name, conf, split, out_name in [
    ('hotpotqa/hotpot_qa', 'distractor', 'train', 'hotpotqa/hotpot_train_v1.1.json'),
    ('hotpotqa/hotpot_qa', 'distractor', 'validation', 'hotpotqa/hotpot_dev_distractor_v1.json'),
]:
    out_path = DATA_DIR / out_name
    if out_path.exists():
        print(f'{out_name} already exists, skipping.')
        continue
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = load_dataset(name, conf, split=split)
    examples = [convert(item) for item in data]
    with open(out_path, 'w') as f:
        json.dump(examples, f)
    print(f'Saved {len(examples)} examples to {out_name}')

print('Data download complete.')
"
