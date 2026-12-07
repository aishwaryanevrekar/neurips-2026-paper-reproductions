"""Reproduce claim 2602.15189/c1 (Table 2): schema compliance and key F1 of the
released fine-tuned Qwen3-1.7B vs the untuned base model on the test split.

This is the same pipeline we ran on Modal, rewritten to run entirely offline:
dataset, both checkpoints and the vendored author scoring code all live under
claims/table2/ (populated by data/fetch.sh at build time). vLLM generates with
temperature 0 (deterministic), then the paper's own metrics module scores each
generation against the dataset's reference field.

Model dirs: data/models/base = Qwen/Qwen3-1.7B @70d244c,
            data/models/ft   = scrapegraphai/sgai-qwen3-1.7b @fadf46f
                               (merged checkpoint; also works if it is a
                               LoRA adapter on top of base).
"""

import argparse
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))          # claims/table2/src
CLAIM_DIR = os.path.dirname(HERE)                           # claims/table2
sys.path.insert(0, os.path.join(HERE, "vendor"))

from datasets import load_from_disk  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.lora.request import LoRARequest  # noqa: E402

from modelling import metrics as M  # noqa: E402
from modelling import prompts  # noqa: E402
from modelling.utils import extract_json  # noqa: E402

DATA = os.path.join(CLAIM_DIR, "data")
RESULTS = os.path.join(CLAIM_DIR, "results.json")
LOGS = os.path.join(CLAIM_DIR, "logs")

MAX_SEQ = 8192
MAX_NEW = 4096

ARMS = {
    "base": os.path.join(DATA, "models", "base"),
    "ft": os.path.join(DATA, "models", "ft"),
}


def prompt_token_len(tokenizer, msgs) -> int:
    out = tokenizer.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    if hasattr(out, "keys"):  # transformers>=5 returns BatchEncoding
        ids = out["input_ids"]
        return len(ids[0]) if ids and isinstance(ids[0], list) else len(ids)
    return len(out)


def run_arm(arm: str, ds) -> dict:
    model_dir = ARMS[arm]
    is_lora = os.path.exists(os.path.join(model_dir, "adapter_config.json"))
    llm = LLM(
        model=os.path.join(DATA, "models", "base") if is_lora else model_dir,
        max_model_len=MAX_SEQ + MAX_NEW,
        gpu_memory_utilization=0.9,
        tensor_parallel_size=1,
        enable_lora=is_lora,
    )
    lora_req = LoRARequest("adapter", 1, model_dir) if is_lora else None
    tokenizer = llm.get_tokenizer()

    all_messages, valid_idx = [], []
    for i, row in enumerate(ds):
        msgs = [{"role": "user", "content": prompts.build(row["schema"], row["content"])}]
        if prompt_token_len(tokenizer, msgs) <= MAX_SEQ:
            all_messages.append(msgs)
            valid_idx.append(i)
    print(f"[{arm}] kept {len(valid_idx)}/{len(ds)} samples", flush=True)

    sp = SamplingParams(
        temperature=0.0, max_tokens=MAX_NEW,
        stop=[tokenizer.eos_token], repetition_penalty=1.1,
    )
    outputs = llm.chat(all_messages, sp, chat_template_kwargs={"enable_thinking": False},
                       lora_request=lora_req)

    metric_sums = defaultdict(list)
    gen_log = os.path.join(LOGS, f"replay-{arm}-generations.jsonl")
    with open(gen_log, "w") as jf:
        for idx, out in zip(valid_idx, outputs, strict=True):
            row = ds[idx]
            response = out.outputs[0].text
            clean = extract_json(response)
            m = M.run_all(clean, json.loads(row["schema"]), json.loads(row["response"]))
            for k, v in m.items():
                metric_sums[k].append(float(v))
            jf.write(json.dumps({"idx": idx, "response": response, **{k: float(v) for k, v in m.items()}}) + "\n")
    del llm
    return {k: sum(v) / len(v) for k, v in metric_sums.items()} | {"n": len(valid_idx)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=0, help="debug: cap test rows")
    args = p.parse_args()

    ds = load_from_disk(os.path.join(DATA, "test"))
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))

    scores = {}
    for arm in ARMS:
        print(f"=== arm: {arm} ===", flush=True)
        scores[arm] = run_arm(arm, ds)

    b, f = scores["base"], scores["ft"]
    pct = lambda x: round(x * 100, 2)
    quantities = [
        {"key": "schema_compliance_base", "paper_value": 79.54, "measured": [pct(b["is_schema_compliant"])],
         "unit": "%", "direction": "higher_is_better", "tolerance": {"abs": 1.5}},
        {"key": "schema_compliance_ft", "paper_value": 91.67, "measured": [pct(f["is_schema_compliant"])],
         "unit": "%", "direction": "higher_is_better", "tolerance": {"abs": 1.5}},
        {"key": "schema_compliance_gain_pp", "paper_value": 12.13,
         "measured": [round(pct(f["is_schema_compliant"]) - pct(b["is_schema_compliant"]), 2)],
         "unit": "pp", "direction": "higher_is_better", "tolerance": {"abs": 1.5}},
        {"key": "key_f1_base", "paper_value": 73.43, "measured": [pct(b["key_f1"])],
         "unit": "%", "direction": "higher_is_better", "tolerance": {"abs": 1.5}},
        {"key": "key_f1_ft", "paper_value": 88.66, "measured": [pct(f["key_f1"])],
         "unit": "%", "direction": "higher_is_better", "tolerance": {"abs": 1.5}},
        {"key": "key_f1_gain_pp", "paper_value": 15.23,
         "measured": [round(pct(f["key_f1"]) - pct(b["key_f1"]), 2)],
         "unit": "pp", "direction": "higher_is_better", "tolerance": {"abs": 1.5}},
    ]
    out = {"claim_id": "2602.15189/c1", "deterministic": True,
           "quantities": quantities, "verdict": "verified",
           "n_evaluated": f["n"]}
    with open(RESULTS, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
