#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="data"

echo "=== PARAG Data Download ==="

mkdir -p "$DATA_DIR/hotpotqa"
mkdir -p "$DATA_DIR/2wikimultihop"

dl() {
    local url="$1"
    local dest="$2"
    local name="$3"
    if [ -f "$dest" ]; then
        echo "$name already exists, skipping."
        return
    fi
    echo "Downloading $name..."
    if command -v wget &>/dev/null; then
        wget -nc "$url" -O "$dest" || { echo "  Failed. Download manually: $url"; }
    else
        curl -L -o "$dest" "$url" || { echo "  Failed. Download manually: $url"; }
    fi
}

dl "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_train_v1.1.json" \
   "$DATA_DIR/hotpotqa/hotpot_train_v1.1.json" \
   "HotpotQA train"

dl "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json" \
   "$DATA_DIR/hotpotqa/hotpot_dev_distractor_v1.json" \
   "HotpotQA dev (distractor)"

dl "https://github.com/Alab-NII/2wikimultihop/raw/main/data/train.json" \
   "$DATA_DIR/2wikimultihop/train.json" \
   "2WikiMultihopQA train"

dl "https://github.com/Alab-NII/2wikimultihop/raw/main/data/dev.json" \
   "$DATA_DIR/2wikimultihop/dev.json" \
   "2WikiMultihopQA dev"

echo "Data download complete. Check $DATA_DIR/"
