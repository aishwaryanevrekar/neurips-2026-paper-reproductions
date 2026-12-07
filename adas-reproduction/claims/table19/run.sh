#!/usr/bin/env bash
# Entrypoint for claim 2606.10829/c1 (Table 19, LLaDA-8B-Base, k=8, matched NFE).
# Runs fully OFFLINE: the model and all four datasets are staged under
# claims/table19/data/ by data/fetch.sh at build time. Greedy decoding
# (temperature=0) makes each arm deterministic, so one run per arm.
set -euo pipefail
cd "$(dirname "$0")"
python src/main.py
