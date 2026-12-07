#!/usr/bin/env bash
# Build-time fetch (network ON here; run.sh itself runs with egress off).
# Stages every input the claim needs under claims/table2/data/ so the
# claim stays self-contained (no '..' paths, no other claim's files).
set -euo pipefail
cd "$(dirname "$0")/.."

DEST=claims/table2/data
mkdir -p "$DEST/models"

# Both model checkpoints at pinned revisions (official claim card)
hf download Qwen/Qwen3-1.7B \
  --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --local-dir "$DEST/models/base"
hf download scrapegraphai/sgai-qwen3-1.7b \
  --revision fadf46f3e11cf650f281019fa39211acf058681c \
  --local-dir "$DEST/models/ft"

# Test split at pinned revision, converted to a datasets-format dir so
# run.sh reads it with load_from_disk (offline, no Hub call)
python - <<'PY'
from datasets import load_dataset
ds = load_dataset(
    "scrapegraphai/scrapegraph-100k-finetuning",
    revision="6d2e63dfa6e28cf575fbf096e0def71a544141ee",
    split="test",
)
ds.save_to_disk("claims/table2/data/test")
PY
