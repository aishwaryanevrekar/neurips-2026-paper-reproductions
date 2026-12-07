# Reproduction: ScrapeGraphAI-100k (arXiv 2602.15189)

**Verdict: ✅ VERIFIED — full-scale reproduction**

Reproduced claim: fine-tuning Qwen3-1.7B on ScrapeGraph-100k lifts schema
compliance from ~0.795 to ~0.917 and key-extraction F1 from ~0.734 to ~0.887
on the held-out context-filtered test split, using the authors' own released
checkpoint `scrapegraphai/sgai-qwen3-1.7b` and their own Modal eval harness.

## Results: paper vs reproduced

| Metric | Paper base | Our base | Paper fine-tuned | Our fine-tuned | Paper gain | Our gain |
|---|---|---|---|---|---|---|
| Schema compliance | 0.7954 | **0.7903** | 0.9167 | **0.9145** | +12.13pp | **+12.42pp** |
| Key F1 | 0.7343 | **0.7269** | 0.8866 | **0.8834** | +15.23pp | **+15.65pp** |
| Key precision | — | 0.7261 | — | 0.8952 | — | +16.91pp |
| Key recall | — | 0.7396 | — | 0.8837 | — | +14.41pp |
| Valid-JSON rate | — | 0.9482 | — | 0.9540 | — | +0.58pp |
| Missing keys (avg) | — | 1.9717 | — | 1.0391 | — | -0.93 keys |
| Extra keys (avg) | — | 2.6125 | — | 0.3531 | — | -2.26 keys |

Per-example flip analysis: fine-tuned
fixed **478** base failures and broke **135** base successes (net +343
compliant = +12.42pp).

## Scope and deviations (documented honestly)

- **N = 2,761 vs paper's 2,714.** The authors' own harness keeps test rows
  whose chat-templated prompt is ≤ 8,192 tokens; run as-is at the pinned
  dataset revision that yields 2,761 kept / 47 skipped. No tested tokenizer
  revision reproduces the paper's exact 2,714; our set is a superset and the
  claim is about per-example deltas, which are N-insensitive.
- **Python 3.12** (paper used 3.10-era deps; all compatible).
- **`transformers==4.57.1`** pinned — vLLM 0.11 crashes on transformers 5.x
  (`all_special_tokens_extended` removed).
- **Eval-only reproduction** — we did not retrain; the claim is about the
  released checkpoint's evaluation.

## Exact reproduction recipe

```bash
pip install modal
modal run --detach modal_eval.py \
  --model-name Qwen/Qwen3-1.7B --run-label full-base
modal run --detach modal_eval.py \
  --model-name scrapegraphai/sgai-qwen3-1.7b --run-label full-ft
# ~69 min/model on L4; results land on the attached Modal volume.
```

Environment: Modal image `python:3.12-slim`, `vllm==0.11.0`,
`transformers==4.57.1`, `datasets`, `pydantic`, `jsonschema`, `sacrebleu`.
Dataset pinned at `scrapegraphai/scrapegraph-100k-finetuning@6d2e63df`.
Decoding: greedy, temp 0, max_new_tokens 4096. Scorer: authors'
`is_schema_compliant` + `key_f1`.

## Artifacts in this Space

- `modal_eval.py` — end-to-end eval script (adapted from authors' Modal app;
  wandb stripped, results written to a Modal volume).
- `artifacts/{base,ft}-summary.json` — full metric summaries per arm.
- `logs/full-{base,ft}-modal.log` — complete run logs including vLLM output.
- Full per-example generations (2,761 rows/model, ~45 MB each) live on Modal
  volume `aishwarya-repro-results/scrapegraph/{full-base,full-ft}`; a curated
  100-example paired sample powers the companion workflow app.

## Companion build entry

Interactive Gradio workflow app (side-by-side base vs fine-tuned extraction,
field-level compliance matrix, failure taxonomy, live extraction sandbox):
see sibling Space `scrapegraph-workflow`.

## Agent trace

This reproduction was executed end-to-end by the Devin agent
(read-papers → select → clone → adapt harness → smoke → full runs →
verdict → app). The public session trace is published as the dataset
`aishwaryanevrekar/sgai-adas-agent-trace`.

## Cost & runtime disclosure

| Item | GPU | Wall time | Est. cost |
|---|---|---|---|
| Smoke runs (2× 100 ex) | L4 | ~9 min | ~$0.25 |
| Full base (2,761 ex) | L4 | ~85 min | ~$1.15 |
| Full fine-tuned (2,761 ex) | L4 | ~67 min | ~$0.90 |
| Failed/env-debug runs | L4 | ~15 min | ~$0.20 |
| **Total** | | ~3 h | **~$2.50** |

Author: Aishwarya Nevrekar · NeurIPS 2026 × ML Intern Reproduction Hackathon
