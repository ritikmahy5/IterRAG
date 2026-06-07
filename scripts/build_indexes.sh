#!/usr/bin/env bash
set -euo pipefail

echo "=== PARAG Index Builder ==="
echo ""
echo "This script will:"
echo "  1. Chunk the corpus (256-token chunks, 64-token overlap)"
echo "  2. Embed chunks with all-MiniLM-L6-v2"
echo "  3. Build FAISS IVFFlat index"
echo "  4. Build Pyserini BM25 index"
echo ""
echo "Ensure scripts/download_data.sh has been run first."
echo ""

python -c "
from src.retrieval.indexing import build_indexes
build_indexes()
" 2>/dev/null || {
    echo "Index building not yet implemented."
    echo "Expected module: src/retrieval/indexing.py"
    echo "Run manually once implemented."
}
