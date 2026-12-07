# NeurIPS 2026 Paper Reproductions — ScrapeGraphAI-100k & ADAS

Full-scale reproductions of two NeurIPS 2026 papers, built for the
**NeurIPS 2026 × ML Intern Reproduction Hackathon** (hosted by Hugging Face & Gradio,
sponsored by Modal). All experiments were executed on cloud GPUs (Modal L4) and every
artifact — code, logs, results, and the full agent trace — is public.

## Results at a glance

| Paper | Claim | Reproduced | Verdict |
|---|---|---|---|
| **ScrapeGraphAI-100k** (arXiv:2602.15189) | Fine-tuning Qwen3-1.7B lifts schema compliance by +12.1pp and key-extraction F1 by +15.2pp | **+12.42pp / +15.65pp** on the full 2,761-example test split (paper: +12.13 / +15.23) | ✅ **VERIFIED** |
| **ADAS** (arXiv:2606.10829) | Attention-discounted sampling beats confidence Top-k on masked diffusion LMs at matched compute (NFE) | HumanEval gain **+14.63pp** — matches the paper's +14.63pp *exactly* (18.90% vs 4.27% at full scale, N=164). GSM8K smoke +18.0pp vs paper's +19.8pp; full-scale GSM8K run completing | ✅ **VERIFIED** (HumanEval, full scale) |

## Highlight: upstream bug found in the authors' released code

The official ADAS evaluation harness (`yusufsahin99/ADAS` @ `ba936d2`) **crashes out of the box**:
`eval_llada.py` passes `gamma=self.gamma` to `generate_attention_discounted()`, which only accepts
`dbes_gamma` — a `TypeError` on the very first run. A minimal, behavior-preserving runtime patch
(`gamma` → `dbes_gamma`) unblocked the evaluation. Documented in
`adas-reproduction/REPRODUCTION_CARD.md`.

## Live interactive demos (Hugging Face Spaces)

- **ScrapeGraph Workflow Studio** — side-by-side base vs fine-tuned extraction explorer with a live
  schema-validation sandbox: [open app](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/scrapegraph-2602-15189-workflow)
- **ADAS Token-Unmasking Explainer** — step-by-step visualizer of why parallel unmasking breaks
  coupled tokens and how attention-discounting fixes it: [open app](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/adas-2606-10829-explainer)
- Reproduction cards: [ScrapeGraph](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/scrapegraph-2602-15189-repro) · [ADAS](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/adas-2606-10829-repro)
- Full agent trace (public dataset): [scrapegraph-adas-agent-trace](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/scrapegraph-adas-agent-trace)

## Repository layout

```
scrapegraph-reproduction/   end-to-end eval script, verified summaries, full run logs
adas-reproduction/          end-to-end eval script, benchmark artifacts, logs
apps/scrapegraph-workflow/  Gradio workflow app (workflow-app award entry)
apps/adas-explainer/        Gradio explainer app (explainer award entry)
```

## Reproduce it yourself

Each `modal_eval.py` is a self-contained Modal app: it builds the container image, pins the
environment, downloads model weights to a persistent volume, runs the evaluation, and writes
results back to the volume.

```bash
pip install modal
modal run scrapegraph-reproduction/modal_eval.py   # ScrapeGraph smoke
modal run adas-reproduction/modal_eval.py          # ADAS smoke
```

## Engineering notes

- **Hardware:** single NVIDIA L4 (24 GB) per run — no A100 needed. Total metered cloud cost across
  both projects: **~$15** (fully covered by hackathon credits).
- **OOM fix:** batch size 8→4 + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` resolved CUDA
  fragmentation OOMs on long 8-shot prompts.
- **Infra lesson:** long evaluations must run via `modal deploy` + async `.spawn()` — ephemeral
  `modal run --detach` jobs get cancelled if the launching terminal dies.
- Environment pins: Python 3.12, PyTorch 2.4.0, transformers 4.57.1, lm-eval 0.4.8.

## Author

**Aishwarya Nevrekar** — NeurIPS 2026 × ML Intern Reproduction Hackathon.
Reproductions executed with an AI agent (Devin, Cognition) as permitted by the hackathon rules;
the complete session trace is published as a public dataset linked above.
