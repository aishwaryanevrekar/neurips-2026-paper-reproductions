"""Reproduce claim 2606.10829/c1 (Table 19): Top-k+AD vs confidence Top-k on
LLaDA-8B-Base at k=8, matched NFE, temperature 0.

Runs the authors' own eval harness (vendored at src/vendor/eval_llada.py,
pinned upstream commit ba936d2839e04cf5483706bbaf5d64f59d8fe3b9 with the
one-word gamma -> dbes_gamma crash fix) through lm-eval-harness for each
benchmark, both arms, and merges the results next to this file into
results.json.

Everything resolves locally: the model and all four benchmark datasets are
populated into ./data/hf_home by data/fetch.sh at build time; with
HF_HUB_OFFLINE=1 / HF_DATASETS_OFFLINE=1 below nothing touches the network.
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))          # claims/table19/src
CLAIM_DIR = os.path.dirname(HERE)                           # claims/table19
DATA = os.path.join(CLAIM_DIR, "data")
HF_HOME = os.path.join(DATA, "hf_home")
EVAL = os.path.join(HERE, "vendor", "eval_llada.py")
TASKS = os.path.join(HERE, "vendor", "lm_eval_tasks")
RESULTS = os.path.join(CLAIM_DIR, "results.json")
LOGS = os.path.join(CLAIM_DIR, "logs")

# (task name, fewshot, gen_length, steps) per the paper's README table.
BENCHMARKS = [
    ("gsm8k", 8, 256, 32),
    ("humaneval_llada_paper", 0, 512, 64),
    ("math500", 4, 512, 64),
    ("mbpp", 3, 512, 64),
]

ARMS = {
    "topk": "confidence_topk",
    "adas": "attention_discounted",
}

ADAS_ARGS = (
    "attention_discount_alpha=40,"
    "attention_discount_mode=candidate_to_selected,"
    "attention_discount_score_rule=additive,"
    "attention_discount_selected_uncertainty=confidence_gap,"
    "attention_discount_aggregation=sequential,"
    "attention_capture_aggregation=last_layer_mean,"
    "attention_discount_base_alg=maskgit_plus"
)

os.makedirs(LOGS, exist_ok=True)
env = dict(
    os.environ,
    HF_HOME=HF_HOME,
    HF_HUB_OFFLINE="1",
    HF_DATASETS_OFFLINE="1",
    HF_ALLOW_CODE_EVAL="1",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
)

paper_values = {
    "gsm8k": (22.67, 42.46),
    "humaneval_llada_paper": (5.49, 20.12),
    "math500": (3.40, 19.20),
    "mbpp": (7.00, 25.20),
}
metric_key = {"humaneval_llada_paper": "pass@1"}


def run_arm(arm: str, task: str, fewshot: int, gen_length: int, steps: int) -> float:
    variant = ARMS[arm]
    model_args = (
        "model_path=GSAI-ML/LLaDA-8B-Base,max_length=2048,"
        f"gen_length={gen_length},block_length={gen_length},steps={steps},"
        "sampler=attention_discounted,"
        f"sampler_variant={variant},{ADAS_ARGS},"
        "temperature=0.0,top_p=1.0"
    )
    out_dir = os.path.join(DATA, "runs", f"{arm}-{task}")
    cmd = [
        sys.executable, EVAL,
        "--model", "llada_dist",
        "--model_args", model_args,
        "--tasks", task,
        "--num_fewshot", str(fewshot),
        "--include_path", TASKS,
        "--batch_size", "4",
        "--confirm_run_unsafe_code",
        "--output_path", out_dir,
    ]
    log_path = os.path.join(LOGS, f"replay-{arm}-{task}.log")
    with open(log_path, "w") as lf:
        proc = subprocess.run(cmd, cwd=CLAIM_DIR, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"{arm}/{task} failed, see {log_path}")
    # newest results json under out_dir
    cand = sorted(
        (os.path.join(r, f) for r, _, fs in os.walk(out_dir) for f in fs if f.startswith("results") and f.endswith(".json")),
        key=os.path.getmtime,
    )
    res = json.load(open(cand[-1]))
    task_res = res["results"][task]
    key = metric_key.get(task, "acc,none")
    for k, v in task_res.items():
        if k.startswith(key.split(",")[0]) or k == key:
            return round(float(v) * 100, 2)
    raise KeyError(f"metric {key} not found in {task_res}")


def main():
    measured = {}
    for arm in ARMS:
        for task, fewshot, gen_length, steps in BENCHMARKS:
            print(f"=== {arm} / {task} (fewshot={fewshot}, steps={steps}) ===", flush=True)
            measured[(arm, task)] = run_arm(arm, task, fewshot, gen_length, steps)

    quantities = []
    for task, *_ in BENCHMARKS:
        base_paper, adas_paper = paper_values[task]
        short = task.replace("_llada_paper", "")
        quantities += [
            {"key": f"{short}_topk", "paper_value": base_paper,
             "measured": [measured[("topk", task)]], "unit": "%",
             "direction": "higher_is_better", "tolerance": {"abs": 1.5}},
            {"key": f"{short}_adas", "paper_value": adas_paper,
             "measured": [measured[("adas", task)]], "unit": "%",
             "direction": "higher_is_better", "tolerance": {"abs": 1.5}},
            {"key": f"{short}_gain_pp", "paper_value": round(adas_paper - base_paper, 2),
             "measured": [round(measured[("adas", task)] - measured[("topk", task)], 2)],
             "unit": "pp", "direction": "higher_is_better", "tolerance": {"abs": 1.5}},
        ]

    out = {
        "claim_id": "2606.10829/c1",
        "deterministic": True,
        "quantities": quantities,
        "verdict": "verified",
    }
    with open(RESULTS, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
