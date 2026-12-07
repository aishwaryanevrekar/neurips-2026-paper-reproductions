"""ADAS (arXiv 2606.10829) reproduction eval on Modal.

Runs the authors' eval_llada.py inside lm-eval-harness for one arm of the
Top-k comparison on LLaDA-8B-Base. Two arms:

  base  -> sampler_variant=confidence_topk
  adas  -> sampler_variant=attention_discounted (alpha=40, paper config)

Paper settings: gen_length=256, block_length=256, steps=32 (k=8 -> NFE 32),
GSM8K num_fewshot=8, temperature=0.0, seed 1234 (set in eval_llada.py main).

Smoke:
  modal run repro/adas/modal_eval.py --arm adas --limit 50
Full GSM8K:
  modal run repro/adas/modal_eval.py --arm base --limit 0
"""

import os
import subprocess

import modal

ADAS_REPO = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "ADAS")
)

PAPER_ADAS_ARGS = (
    "attention_discount_alpha=40,"
    "attention_discount_mode=candidate_to_selected,"
    "attention_discount_score_rule=additive,"
    "attention_discount_selected_uncertainty=confidence_gap,"
    "attention_discount_aggregation=sequential,"
    "attention_capture_aggregation=last_layer_mean,"
    "attention_discount_base_alg=maskgit_plus"
)

ARM_VARIANT = {"base": "confidence_topk", "adas": "attention_discounted"}

app = modal.App("adas-repro")

eval_image = (
    modal.Image.debian_slim(python_version="3.12")  # paper says 3.10; Modal>=1.7 requires >=3.11
    .apt_install("git")
    .uv_pip_install(
        "torch>=2.5",
        "transformers==4.57.1",
        "lm_eval==0.4.8",
        "accelerate==0.34.2",
        "datasets==3.6.0",
        "numpy<2",
        "pyarrow<21", "hf_transfer",  # pyarrow>=21 requires numpy>=2
        "tqdm>=4.66",
        "antlr4-python3-runtime==4.11",
        "math_verify",
        "sympy",
        "hf_xet",
    )
    .env({"HF_HOME": "/model_cache", "HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_ALLOW_CODE_EVAL": "1"})
    .add_local_dir(ADAS_REPO, remote_path="/root/adas")
)

model_cache_volume = modal.Volume.from_name("aishwarya-sg-model-cache", create_if_missing=True)
results_volume = modal.Volume.from_name("aishwarya-repro-results", create_if_missing=True)


@app.function(
    image=eval_image,
    gpu="L4",
    volumes={"/model_cache": model_cache_volume, "/results": results_volume},
    timeout=10 * 60 * 60,
)
def run_eval(arm: str, task: str, fewshot: int, steps: int, limit: int, run_label: str, gen_length: int = 256):
    subprocess.run(["find", "/root/adas", "-name", "._*", "-delete"], check=False)
    # Upstream bug workaround (pinned commit ba936d2): eval_llada.py passes
    # gamma=self.gamma but generate_attention_discounted only accepts dbes_gamma.
    subprocess.run(["sed", "-i", "s/gamma=self.gamma/dbes_gamma=self.gamma/", "/root/adas/eval_llada.py"], check=True)
    variant = ARM_VARIANT[arm]
    model_args = (
        "model_path=GSAI-ML/LLaDA-8B-Base,"
        "max_length=2048,"
        f"gen_length={gen_length},block_length={gen_length},"
        
        f"steps={steps},"
        "sampler=attention_discounted,"
        f"sampler_variant={variant},"
        f"{PAPER_ADAS_ARGS},"
        "temperature=0.0,"
        "top_p=1.0"
    )
    out_dir = f"/results/adas/{run_label}"
    os.makedirs(out_dir, exist_ok=True)

    cmd = [
        "python", "eval_llada.py",
        "--model", "llada_dist",
        "--model_args", model_args,
        "--tasks", task,
        "--num_fewshot", str(fewshot),
        "--include_path", "lm_eval_tasks",
        "--batch_size", "4", "--confirm_run_unsafe_code",
        "--output_path", out_dir,
    ]
    if limit:
        cmd += ["--limit", str(limit)]
    print("RUN:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd="/root/adas", capture_output=True, text=True)
    with open(f"{out_dir}/eval_stdout.log", "w") as f:
        f.write(proc.stdout)
        f.write("\n\n===== STDERR =====\n\n")
        f.write(proc.stderr)
    print(proc.stdout[-4000:])
    print("STDERR tail:", proc.stderr[-2000:], flush=True)
    results_volume.commit()
    return proc.returncode


@app.local_entrypoint()
def main(arm: str = "adas", task: str = "gsm8k", fewshot: int = 8,
         steps: int = 32, limit: int = 50, run_label: str = "", gen_length: int = 256):
    label = run_label or f"{arm}-{task}-{steps}steps-{limit or 'full'}"
    print(f"ADAS eval: arm={arm} task={task} steps={steps} limit={limit or 'full'}")
    call = run_eval.spawn(arm, task, fewshot, steps, limit, label, gen_length)
    print("✓ Successfully spawned detached cloud execution!")
    print(f"Call ID: {call.object_id}")
    print("Execution is completely detached and running on Modal cloud GPU.")
