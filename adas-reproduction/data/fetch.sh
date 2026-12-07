#!/usr/bin/env bash
# Build-time fetch (network ON here; run.sh itself runs with egress off).
# Stages every input the claim needs under claims/table19/data/ so the
# claim stays self-contained (no '..' paths, no other claim's files).
set -euo pipefail
cd "$(dirname "$0")/.."

DEST=claims/table19/data
export HF_HOME="$PWD/$DEST/hf_home"
mkdir -p "$HF_HOME"

# LLaDA-8B-Base weights (pinned revision from the official claim card)
hf download GSAI-ML/LLaDA-8B-Base \
  --revision 0f2787f2d87eac5eed8a087d5ecd24277e6255b2

# Benchmark datasets at pinned revisions (resolved from the same HF_HOME
# cache by lm-eval with HF_HUB_OFFLINE=1 / HF_DATASETS_OFFLINE=1 at run time)
hf download openai/gsm8k --repo-type dataset \
  --revision 740312add88f781978c0658806c59bc2815b9866
hf download HuggingFaceH4/MATH-500 --repo-type dataset \
  --revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be
hf download google-research-datasets/mbpp --repo-type dataset \
  --revision 4bb6404fdc6cacfda99d4ac4205087b89d32030c
hf download openai/openai_humaneval --repo-type dataset \
  --revision 7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544
