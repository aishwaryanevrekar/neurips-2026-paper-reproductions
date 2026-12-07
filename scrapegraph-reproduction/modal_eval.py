"""ScrapeGraphAI-100k reproduction eval — adapted from the authors'
modelling/evaluation.py (pinned repo commit 4a9af34).

Changes vs. author version:
- wandb removed; per-sample metrics + aggregates written to a Modal Volume as JSONL/JSON.
- HF dataset pinned to revision 6d2e63d (official claim card).
- Token-length filter made robust to transformers>=5 (apply_chat_template
  returns BatchEncoding there; len() would wrongly yield 2 and keep all rows).
- GPU configurable; default L4 (1.7B model does not need A100-80GB).
- n_limit for smoke runs.

Run (from repo root):
    modal run repro/scrapegraph/modal_eval.py --model Qwen/Qwen3-1.7B --n-limit 100
    modal run repro/scrapegraph/modal_eval.py --model scrapegraphai/sgai-qwen3-1.7b
"""

import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass

import modal

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "scrapegraph-100k-paper")

DATASET_REVISION = "6d2e63dfa6e28cf575fbf096e0def71a544141ee"


@dataclass
class EvalConfig:
    model_name: str = "Qwen/Qwen3-1.7B"
    lora_path: str | None = None
    dataset_name: str = "scrapegraphai/scrapegraph-100k-finetuning"
    dataset_revision: str = DATASET_REVISION
    max_seq_length: int = 8192
    max_new_tokens: int = 2048 * 2
    temperature: float = 0.0
    n_limit: int | None = None  # None = full eval; 100 = smoke
    run_label: str = "run"


app = modal.App("sgai100k-repro")

eval_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(
        "datasets==3.6.0",
        "hf-transfer",
        "huggingface_hub",
        "jsonschema_rs",
        "orjson",
        "sacrebleu",
        "transformers==4.57.1",
        "vllm==0.11.0",
    )
    .env({"HF_HOME": "/model_cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_dir(os.path.abspath(os.path.join(REPO_ROOT, "modelling")), remote_path="/root/modelling")
)

with eval_image.imports():
    from datasets import Dataset, load_dataset
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from modelling import metrics as M
    from modelling import prompts
    from modelling.utils import extract_json

model_cache_volume = modal.Volume.from_name("aishwarya-sg-model-cache", create_if_missing=True)
results_volume = modal.Volume.from_name("aishwarya-repro-results", create_if_missing=True)

GPU_TYPE = "L4"


def _prompt_token_len(tokenizer, msgs) -> int:
    out = tokenizer.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    if hasattr(out, "keys"):  # transformers>=5 returns BatchEncoding
        ids = out["input_ids"]
        return len(ids[0]) if ids and isinstance(ids[0], list) else len(ids)
    return len(out)


@app.function(
    image=eval_image,
    gpu=GPU_TYPE,
    volumes={"/model_cache": model_cache_volume, "/results": results_volume},
    timeout=8 * 60 * 60,
)
def run_eval(config: EvalConfig):
    llm = LLM(
        model=config.model_name,
        max_model_len=config.max_seq_length + config.max_new_tokens,
        gpu_memory_utilization=0.9,
        tensor_parallel_size=1,
        enable_lora=config.lora_path is not None,
    )

    lora_request = (
        LoRARequest("adapter", 1, config.lora_path) if config.lora_path else None
    )

    ds = load_dataset(config.dataset_name, revision=config.dataset_revision, split="test")
    assert isinstance(ds, Dataset)
    if config.n_limit:
        ds = ds.select(range(min(config.n_limit, len(ds))))

    all_messages, valid_indices = [], []
    tokenizer = llm.get_tokenizer()
    for i, row in enumerate(ds):
        msgs = [{"role": "user", "content": prompts.build(row["schema"], row["content"])}]
        if _prompt_token_len(tokenizer, msgs) <= config.max_seq_length:
            all_messages.append(msgs)
            valid_indices.append(i)

    print(f"Kept {len(valid_indices)}/{len(ds)} samples "
          f"(skipped {len(ds) - len(valid_indices)} too long)", flush=True)

    sampling_params = SamplingParams(
        temperature=config.temperature,
        max_tokens=config.max_new_tokens,
        stop=[tokenizer.eos_token],
        repetition_penalty=1.1,
    )

    outputs = llm.chat(
        all_messages,
        sampling_params,
        chat_template_kwargs={"enable_thinking": False},
        lora_request=lora_request,
    )

    all_metrics = defaultdict(list)
    out_dir = f"/results/scrapegraph/{config.run_label}"
    os.makedirs(out_dir, exist_ok=True)
    jsonl_path = f"{out_dir}/generations.jsonl"
    open(jsonl_path, "w").close()

    for idx, output in zip(valid_indices, outputs, strict=True):
        row = ds[idx]
        response = output.outputs[0].text
        schema_obj = json.loads(row["schema"])
        ground_truth = json.loads(row["response"])
        clean_response = extract_json(response)
        sample_metrics = M.run_all(clean_response, schema_obj, ground_truth)
        for k, v in sample_metrics.items():
            all_metrics[k].append(float(v))
        record = {
            "idx": idx,
            "schema": row["schema"],
            "content": row["content"],
            "ground_truth": row["response"],
            "model_response": response,
            "clean_response": clean_response,
            **{k: float(v) for k, v in sample_metrics.items()},
        }
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    total = len(all_metrics["is_valid_json"])
    avg_metrics = {k: sum(v) / len(v) for k, v in all_metrics.items()}
    avg_metrics["total"] = total
    avg_metrics["skipped"] = len(ds) - len(valid_indices)
    summary = {
        "config": asdict(config),
        "model_name": config.model_name,
        "metrics": avg_metrics,
    }
    with open(f"{out_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    results_volume.commit()

    print(f"\n{'='*60}\nResults ({total} samples):")
    for k, v in avg_metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print("=" * 60, flush=True)
    return avg_metrics


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen3-1.7B",
    lora: str | None = None,
    n_limit: int = 0,
    run_label: str = "run",
):
    config = EvalConfig(
        model_name=model,
        lora_path=lora or None,
        n_limit=n_limit or None,
        run_label=run_label,
    )
    print(f"Evaluating {config.model_name} n_limit={config.n_limit} on {GPU_TYPE}")
    metrics = run_eval.remote(config)
    print(json.dumps(metrics, indent=2))
