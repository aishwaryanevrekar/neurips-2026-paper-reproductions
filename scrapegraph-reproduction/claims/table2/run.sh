#!/usr/bin/env bash
# Entrypoint for claim 2602.15189/c1 (Table 2): schema compliance + key F1,
# fine-tuned vs untuned Qwen3-1.7B on the test split.
# Runs fully OFFLINE: dataset + both checkpoints are staged under
# claims/table2/data/ by data/fetch.sh at build time.
# Greedy decoding (temperature=0) makes each arm deterministic.
set -euo pipefail
cd "$(dirname "$0")"
python src/main.py
