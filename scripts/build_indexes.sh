#!/usr/bin/env bash
set -euo pipefail

echo "=== IterRAG Index Builder ==="
echo ""

DATASET="${1:-hotpotqa}"
DATA_PATH="${2:-data/hotpotqa/hotpot_train_v1.1.json}"

if [ "$DATASET" = "hotpotqa" ] && [ "$DATA_PATH" = "data/hotpotqa/hotpot_train_v1.1.json" ]; then
    if [ ! -f "$DATA_PATH" ]; then
        echo "Error: $DATA_PATH not found."
        echo "Run 'bash scripts/download_data.sh' first."
        exit 1
    fi
fi

echo "Dataset: $DATASET"
echo "Data path: $DATA_PATH"
echo "Output: indexes/"
echo ""

python -c "
from src.retrieval.indexing import build_indexes
result = build_indexes(dataset_name='${DATASET}', data_path='${DATA_PATH}')
print('Done:', result)
"
