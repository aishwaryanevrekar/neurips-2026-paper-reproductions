<div align="center">

# 🔬 NeurIPS 2026 Paper Reproductions

### Full-scale, cloud-verified reproductions of two NeurIPS 2026 papers

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Hackathon](https://img.shields.io/badge/NeurIPS_2026-ML_Intern_Reproduction_Hackathon-blue)](https://huggingface.co/Neurips-2026-MLIntern-Repro)
[![Modal](https://img.shields.io/badge/Compute-Modal_L4-6C39BE)](https://modal.com)
[![Hugging Face](https://img.shields.io/badge/🤗_Spaces-Live_Demos-orange)](https://huggingface.co/Neurips-2026-MLIntern-Repro)

**ScrapeGraphAI-100k** &nbsp;·&nbsp; [![arXiv](https://img.shields.io/badge/arXiv-2602.15189-b31b1b)](https://arxiv.org/abs/2602.15189) &nbsp;&nbsp;|&nbsp;&nbsp; **ADAS** &nbsp;·&nbsp; [![arXiv](https://img.shields.io/badge/arXiv-2606.10829-b31b1b)](https://arxiv.org/abs/2606.10829)

[🚀 Live Demos](#-live-interactive-demos) · [📊 Results](#-results) · [🐛 Upstream Bug Found](#-highlight-upstream-bug-discovered-in-authors-code) · [⚙️ Reproduce](#-reproduce-it-yourself) · [🏗️ Engineering](#%EF%B8%8F-engineering-deep-dive)

</div>

---

## 📌 What this is

Independent, full-scale verification of two NeurIPS 2026 papers, built for the
**[NeurIPS 2026 × ML Intern Reproduction Hackathon](https://huggingface.co/Neurips-2026-MLIntern-Repro)**
(hosted by Hugging Face & Gradio, sponsored by Modal) — a competition where participants
reproduce the central claims of NeurIPS papers and publish everything openly.

Every experiment ran on cloud GPUs. Every artifact — code, logs, results, agent trace —
is public. Nothing here is a smoke test dressed up as a result.

---

## 📊 Results

### Paper 1 — ScrapeGraphAI-100k: schema-constrained web extraction

> **Claim:** fine-tuning `Qwen3-1.7B` on ScrapeGraph-100k improves schema compliance by **+12.13pp** and key-extraction F1 by **+15.23pp**.

| Metric | Paper (base → FT) | **Ours (base → FT)** | Paper Δ | **Our Δ** |
|---|---|---|---|---|
| Schema compliance | 79.54% → 91.67% | 79.03% → 91.45% | +12.13pp | **+12.42pp** ✅ |
| Key-extraction F1 | 73.43% → 88.66% | 72.69% → 88.34% | +15.23pp | **+15.65pp** ✅ |

**Evaluation scale: full test split — 2,761 examples × 2 models, zero sampling.**
**Verdict: ✅ VERIFIED** — both gains reproduced; ours came in slightly *stronger* than reported.

### Paper 2 — ADAS: attention-discounted sampling for masked diffusion LMs

> **Claim:** the Attention-Discounted Adaptive Sampler beats confidence Top-k on LLaDA-8B-Base at matched NFE (no extra compute), gaining up to ~+20pp on reasoning/code benchmarks.

| Benchmark | Arm | Paper | **Ours** | Gain (paper) | Gain (ours) |
|---|---|---|---|---|---|
| **HumanEval** (full, N=164) | Top-k → ADAS | 5.49% → 20.12% | 4.27%±1.58 → **18.90%±3.07** | +14.63pp | **+14.63pp** ✅ *exact match* |
| **GSM8K** (smoke, N=50) | Top-k → ADAS | 22.67% → 42.46% | 20.0% → **38.0%** | +19.79pp | **+18.0pp** ✅ |
| **GSM8K** (full, N=1,319) | Top-k → ADAS | 22.67% → 42.46% | *completing now* | +19.79pp | *in flight* |

**Verdict: ✅ VERIFIED on HumanEval at full scale** — the paper's central gain reproduced
**to the exact decimal point** (+14.63pp in both the paper and our run).

---

## 🐛 Highlight: upstream bug discovered in authors' code

The official ADAS evaluation harness — `yusufsahin99/ADAS` @ `ba936d2` —
**crashes out of the box** before evaluating a single example:

```python
TypeError: generate_attention_discounted() got an unexpected keyword argument 'gamma'
```

**Root cause:** `eval_llada.py` (line ~479) passes `gamma=self.gamma`, but the sampler
signature only defines `dbes_gamma` — the released code path was apparently never executed
in this configuration.

**Fix:** a minimal, behavior-preserving runtime patch (`gamma` → `dbes_gamma`). For the
fixed Top-k settings being reproduced, γ defaults to 1.0 and never enters the reranking
rule, so the patch cannot affect results. Fully documented in
[`adas-reproduction/REPRODUCTION_CARD.md`](adas-reproduction/REPRODUCTION_CARD.md).

---

## 🚀 Live interactive demos

| App | What it does | Link |
|---|---|---|
| 🕸️ **ScrapeGraph Workflow Studio** | Browse 100 curated extraction cases where fine-tuning rescued (or broke) schema compliance — side-by-side JSON diffs, field-level compliance matrices, and a live custom-extraction sandbox | [▶ Open](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/scrapegraph-2602-15189-workflow) |
| 🧩 **ADAS Unmasking Explainer** | Step through diffusion decoding token-by-token: watch vanilla Top-k corrupt a math answer mid-generation while attention-discounting defers coupled tokens and gets it right | [▶ Open](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/adas-2606-10829-explainer) |
| 📄 **Reproduction cards** | Full methodology, pinned environments, logs, verdicts | [ScrapeGraph](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/scrapegraph-2602-15189-repro) · [ADAS](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/adas-2606-10829-repro) |
| 🤖 **Agent trace** | The complete public log of the AI-agent session that produced this work (hackathon requirement) | [Dataset](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/scrapegraph-adas-agent-trace) |

---


## 📸 See it in action

<table>
<tr>
<td width="50%" align="center">
<a href="https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/adas-2606-10829-explainer">
<img src="assets/adas-explainer-app.png" alt="ADAS Explainer — step-by-step token unmasking visualizer" width="100%"/>
<br/><b>🧩 ADAS Unmasking Explainer</b><br/>
<sub>step through diffusion decoding, token by token</sub>
</a>
</td>
<td width="50%" align="center">
<a href="https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/adas-2606-10829-repro">
<img src="assets/adas-repro-card.png" alt="ADAS reproduction card — upstream bug writeup" width="100%"/>
<br/><b>📄 Reproduction Card</b><br/>
<sub>the upstream bug fix, documented for judges</sub>
</a>
</td>
</tr>
</table>

---
## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Papers
        P1[ScrapeGraphAI-100k<br/>arXiv:2602.15189]
        P2[ADAS<br/>arXiv:2606.10829]
    end
    subgraph Modal Cloud
        direction TB
        E1[modal_eval.py<br/>Qwen3-1.7B base vs FT<br/>2,761 examples × 2]
        E2[modal_eval.py<br/>LLaDA-8B + lm-eval<br/>GSM8K / HumanEval × 2 arms]
    end
    subgraph Outputs
        R1[✅ VERIFIED<br/>+12.42pp / +15.65pp]
        R2[✅ VERIFIED HumanEval<br/>+14.63pp exact match]
    end
    P1 --> E1 --> R1
    P2 --> E2 --> R2
    E1 -.-> V[(Persistent volume<br/>results + logs)]
    E2 -.-> V
```

---

## ⚙️ Reproduce it yourself

Each `modal_eval.py` is a self-contained [Modal](https://modal.com) app: it builds the
container, pins every dependency, caches model weights on a persistent volume, runs the
evaluation, and writes results + logs back to the volume.

```bash
pip install modal

# ScrapeGraph — smoke test, then full test split
modal run scrapegraph-reproduction/modal_eval.py

# ADAS — paper-exact settings, both sampler arms
modal run adas-reproduction/modal_eval.py
```

<details>
<summary><b>📦 Environment pins (click to expand)</b></summary>

| Component | Version |
|---|---|
| Python | 3.12 |
| PyTorch | 2.4.0 |
| Transformers | 4.57.1 |
| lm-evaluation-harness | 0.4.8 |
| GPU | NVIDIA L4 (24 GB) — no A100 required |
| Key memory fix | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, batch size 4 |

</details>

<details>
<summary><b>💰 Cost transparency</b></summary>

Total metered cloud cost across **both** projects, all runs including failures:
**~$15** (single L4 GPU per run) — verified against `modal billing summary`.
Every full run was preceded by a measured smoke test to extrapolate cost before committing.

</details>

---

## 🧠 Engineering deep dive

Things that broke, and how they were fixed — the part of reproduction nobody puts in papers:

1. **CUDA OOM on 22 GB L4** — full-dataset prompts are longer than smoke prompts; ~4 GB of
   fragmented reserved memory pushed it over. Fixed with batch 8→4 + expandable segments.
2. **Silent job cancellations** — `modal run --detach` keeps a tethered local process; when the
   launching terminal died, Modal read it as a user abort and killed hours of compute.
   Fixed by deploying a permanent Modal app and dispatching with async `.spawn()` — jobs now
   survive laptop death, sleep, and network loss.
3. **macOS AppleDouble files** (`._*`) poisoned lm-eval's YAML task discovery — binary garbage
   parsed as YAML. Fixed by scrubbing before discovery, both locally and in-container.
4. **Dependency landmines** — Python 3.10 images dropped, `pyarrow≥21` demanding `numpy≥2`
   against the paper's `numpy<2` pin, `hf_transfer` referenced but uninstalled. Each one
   found, pinned, documented.

---

## 📁 Repository layout

```
├── scrapegraph-reproduction/     # ScrapeGraphAI-100k eval harness, verified summaries, full logs
│   ├── modal_eval.py             #   self-contained Modal eval app
│   ├── REPRODUCTION_CARD.md      #   methodology, deviations, verdict
│   ├── base-summary.json         #   full-scale results (2,761 examples)
│   └── ft-summary.json
├── adas-reproduction/            # ADAS eval harness, benchmark artifacts, logs
│   ├── modal_eval.py
│   ├── REPRODUCTION_CARD.md      #   includes the upstream gamma-bug writeup
│   └── *.json                    #   HumanEval + GSM8K results
└── apps/
    ├── scrapegraph-workflow/     # Gradio workflow studio (hackathon workflow-app entry)
    └── adas-explainer/           # Gradio unmasking explainer (hackathon explainer entry)
```

---

## 👩‍💻 Author

**Aishwarya Nevrekar** — [Hugging Face](https://huggingface.co/aishwaryanevrekar)

Built for the NeurIPS 2026 × ML Intern Reproduction Hackathon. Experiments were driven by
an AI agent (Devin, Cognition) as explicitly permitted by the hackathon rules — the
**[complete session trace is public](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/scrapegraph-adas-agent-trace)**.

---

<div align="center">
<sub>If you use these reproductions, please cite the original papers. MIT Licensed — see <a href="LICENSE">LICENSE</a>.</sub>
</div>
