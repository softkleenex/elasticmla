"""Upload the review code dataset and push one Kaggle kernel per rerun job.

    uv run python code/kaggle_review_reruns/push.py --work <scratch dir> [--jobs ...] [--skip-dataset]

The code dataset carries code/, experiments/*.py and the small benchmark inputs
(policy + contextual-oracle summary per scale). Checkpoints come from the existing
datasets listed in DATASETS. Nothing here starts work outside Kaggle's own quota;
check `uv run kaggle kernels status softkleenex/<slug>` afterwards.
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
USER = "softkleenex"
CODE_DATASET = f"{USER}/elasticmla-review-reruns-code"
DATASETS = [CODE_DATASET, f"{USER}/elasticmla-basis-ablation-inputs",
            f"{USER}/elasticmla-250m-checkpoint"]
BENCHMARK_INPUTS = {
    "30m": "experiments/contextual_router_30m/joint_lambda_0p4.pt",
    "122m": "experiments/contextual_router_122m/fine_lambda_0p8.pt",
}
JOBS = ("spectrum250", "basis250", "benchmark", "publickv",
        "publicmla_smoke", "publicmla_a", "publicmla_b", "null250", "quant250", "metric250", "publicmla_null", "lowrank250",
        "perpos250")
# R11 (perpos250): router policies, oracle, split source, stored fresh/heuristic results, R4 result.
PERPOS_250M_INPUTS = [
    "experiments/contextual_router_250m/" + name for name in (
        "joint_lambda_0p4.pt", "fine_lambda_0p8.pt", "router_max.pt",
        "fresh_confirmation.json", "fresh_confirmation_audit.json",
        "fresh_confirmation_fine.json", "fresh_confirmation_fine_audit.json",
        "causal_heuristic_controls_router_bytes.json", "causal_heuristic_controls_router_bytes_fine.json",
        "contextual_oracle_v1/contextual_oracle_v1_summary.json",
        "contextual_oracle_v1/contextual_oracle_v1_records.json")
] + ["experiments/latent_quantization/quant_250m.json"]
# The published 250M v5 run: channel orders, windows and per-probe r* for the R2 null.
REFERENCE_250M = "kaggle_output/review_reruns/spectrum250/spectrum250_v5"


def kaggle(*args):
    cmd = ["uv", "run", "kaggle", *args]
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def build_dataset(work):
    stage = work / "dataset"
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(ROOT / "code" / "elastic_mla", stage / "code" / "elastic_mla",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (stage / "experiments").mkdir(parents=True)
    for script in (ROOT / "experiments").glob("*.py"):
        shutil.copy(script, stage / "experiments" / script.name)
    shutil.copy(ROOT / "experiments" / "fresh_confirmation_manifest.json", stage / "experiments")
    for scale, policy in BENCHMARK_INPUTS.items():
        target = stage / "inputs" / scale
        target.mkdir(parents=True)
        shutil.copy(ROOT / policy, target / Path(policy).name)
        shutil.copy(ROOT / f"experiments/contextual_router_{scale}/contextual_oracle_v1/"
                    "contextual_oracle_v1_summary.json", target)
    target = stage / "inputs" / "publicmla_a_reference"
    target.mkdir(parents=True)
    for name in ("publicmla_a.raw.npz", "publicmla_a.json"):
        shutil.copy(ROOT / "kaggle_output/review_reruns/publicmla_a" / name, target / name)
    target = stage / "inputs" / "250m_reference"
    target.mkdir(parents=True)
    for name in ("risk_capacity_v5_summary.json", "risk_capacity_v5_records.json"):
        shutil.copy(ROOT / REFERENCE_250M / name, target / name)
    target = stage / "inputs" / "250m_router"
    for rel in PERPOS_250M_INPUTS:
        dest = target / Path(rel).relative_to("experiments/contextual_router_250m") \
            if rel.startswith("experiments/contextual_router_250m/") else target / Path(rel).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, dest)
    (stage / "dataset-metadata.json").write_text(json.dumps({
        "title": "ElasticMLA Review Reruns Code", "id": CODE_DATASET,
        "licenses": [{"name": "CC0-1.0"}],
    }, indent=2))
    return stage


def push_kernel(work, job):
    folder = work / "kernels" / job
    folder.mkdir(parents=True, exist_ok=True)
    template = (Path(__file__).parent / "runner_template.py").read_text()
    script = template.replace('JOB = "__JOB__"', f'JOB = "{job}"')
    (folder / "runner.py").write_text(script)
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/elasticmla-review-{job.replace('_', '-')}",
        "title": f"ElasticMLA Review {job}",
        "code_file": "runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        # The public-MLA jobs download their model from the Hub and need only the code.
        "dataset_sources": [CODE_DATASET] if job.startswith("publicmla") else DATASETS,
        "machine_shape": "NvidiaTeslaT4",
    }, indent=2))
    kaggle("kernels", "push", "-p", str(folder))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--jobs", nargs="*", choices=JOBS, default=list(JOBS),
                   help="pass no names to upload the dataset only")
    p.add_argument("--skip-dataset", action="store_true")
    p.add_argument("--new-dataset", action="store_true", help="create instead of version")
    p.add_argument("--message", default="review reruns")
    args = p.parse_args()
    if not args.skip_dataset:
        stage = build_dataset(args.work)
        if args.new_dataset:
            kaggle("datasets", "create", "-p", str(stage), "--dir-mode", "zip")
        else:
            kaggle("datasets", "version", "-p", str(stage), "-m", args.message, "--dir-mode", "zip")
    for job in args.jobs:
        push_kernel(args.work, job)


if __name__ == "__main__":
    main()
