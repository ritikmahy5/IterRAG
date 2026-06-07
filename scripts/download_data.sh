#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="data"

echo "=== PARAG Data Download ==="

mkdir -p "$DATA_DIR/hotpotqa"
mkdir -p "$DATA_DIR/2wikimultihop"

if [ ! -f "$DATA_DIR/hotpotqa/hotpot_train_v1.1.json" ]; then
    echo "Downloading HotpotQA train..."
    wget -nc http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_train_v1.1.json \
        -P "$DATA_DIR/hotpotqa/" || {
        echo "wget failed. Download manually from https://hotpotqa.github.io"
    }
fi

if [ ! -f "$DATA_DIR/hotpotqa/hotpot_dev_distractor_v1.json" ]; then
    echo "Downloading HotpotQA dev (distractor)..."
    wget -nc http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json \
        -P "$DATA_DIR/hotpotqa/" || {
        echo "wget failed. Download manually from https://hotpotqa.github.io"
    }
fi

if [ ! -f "$DATA_DIR/2wikimultihop/train.json" ]; then
    echo "Downloading 2WikiMultihopQA train..."
    wget -nc https://github.com/Alab-NII/2wikimultihop/raw/main/data/train.json \
        -P "$DATA_DIR/2wikimultihop/" || {
        echo "wget failed. Download manually from https://github.com/Alab-NII/2wikimultihop"
    }
fi

if [ ! -f "$DATA_DIR/2wikimultihop/dev.json" ]; then
    echo "Downloading 2WikiMultihopQA dev..."
    wget -nc https://github.com/Alab-NII/2wikimultihop/raw/main/data/dev.json \
        -P "$DATA_DIR/2wikimultihop/" || {
        echo "wget failed. Download manually from https://github.com/Alab-NII/2wikimultihop"
    }
fi

echo "Data download complete. Check $DATA_DIR/"
