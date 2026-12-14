"""Kaggle runner for the reruns forced by the October 2026 pre-submission code review.

One template, one kernel per JOB (push.py substitutes the JOB line):
  spectrum250  analyze_risk_capacity_spectrum.py at 250M on the gap-free rank grid:
               the published v5 run (H=32), the h=128 extension (A) and the
               position-matched H=32 control (B), same seeds as the published runs
  basis250     analyze_basis_dependence.py at 250M on the gap-free rank grid
  benchmark    benchmark_cache_memory_latency.py at 30M and 122M with the harness fix
               (every path drops its prefill logits), 3 repeats, published settings
  publickv     analyze_public_kv_basis.py on gpt2 and gpt2-medium with provenance hashes
  publicmla_smoke / publicmla_a / publicmla_b
               analyze_public_mla_spectrum.py on DeepSeek-V2-Lite (float16, two T4s plus
               CPU offload): a small smoke run, then the four bases split across two
               kernels (coord+pca, grad+model_metric) so they run concurrently
  null250      analyze_perturbation_null.py at 250M (pre-registered R2), against the
               published v5 run's orders, windows and records
  quant250     analyze_latent_quantization.py at 250M (pre-registered R4 and R5)
  metric250    analyze_metric_and_bitwidth.py at 250M (pre-registered R6 and R7)
  lowrank250   analyze_low_rank_and_matched_joint.py at 250M (pre-registered R10b)
  perpos250    analyze_per_position_exceedance.py at 250M, coarse and fine router
               (pre-registered R11)

Inputs are attached datasets: the review code dataset (code/, experiments/, inputs/),
the 30M/122M inputs dataset and the 250M checkpoint dataset. Each result JSON is also
printed between RESULT markers so it survives in the kernel log.
"""
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

JOB = "__JOB__"

WORK = Path("/kaggle/working")
STAGE = WORK / "inputs"
ROOT = WORK / "repo"
INPUT = Path("/kaggle/input")


def sh(cmd):
    """Run, streaming stdout line by line so progress and timings reach the kernel log."""
    print("$ " + " ".join(map(str, cmd)), flush=True)
    with subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True) as process:
        for line in process.stdout:
            print(line if len(line) < 2000 else line[:2000] + " ...[truncated]\n", end="", flush=True)
        stderr = process.stderr.read()
    if process.returncode != 0:
        print("FAILED\n" + stderr[-6000:], flush=True)
    return process.returncode == 0


def pin_torch_for_p100():
    """The account is sometimes given a P100 (sm_60) that the preinstalled torch lacks."""
    probe = subprocess.run(
        [sys.executable, "-c",
         "import torch;print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"],
        capture_output=True, text=True,
    )
    print("gpu probe:", probe.stdout.strip(), probe.stderr.strip()[-300:], flush=True)
    if "(6, 0)" in probe.stdout or "no kernel image" in probe.stderr:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch==2.4.1",
                        "--index-url", "https://download.pytorch.org/whl/cu118"], check=True)


def find_dir_containing(*names):
    """Mount points vary; locate a directory by what it holds, extracting zips."""
    for candidate in [INPUT] + sorted(p for p in INPUT.rglob("*") if p.is_dir()):
        present = {p.name for p in candidate.iterdir()}
        if all(n in present or n + ".zip" in present for n in names):
            return candidate
    raise SystemExit(f"no attached dataset holds {names}")


def stage(src, name):
    target = STAGE / name
    if (src / name).is_dir():
        shutil.copytree(src / name, target, dirs_exist_ok=True)
    else:
        with zipfile.ZipFile(src / (name + ".zip")) as zf:
            zf.extractall(target)
    return target


def setup_repo():
    STAGE.mkdir(parents=True, exist_ok=True)
    src = find_dir_containing("code", "experiments", "inputs")
    for name in ("code", "experiments", "inputs"):
        stage(src, name)
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in ("code", "experiments"):
        shutil.copytree(STAGE / name, ROOT / name, dirs_exist_ok=True)


def scale_dir(folder):
    """exp0_30m / exp1_122m live in the inputs dataset; the 250M dataset is flattened."""
    for candidate in [INPUT] + sorted(p for p in INPUT.rglob("*") if p.is_dir()):
        if (candidate / folder / "ckpt" / "latest.pt").is_file():
            return candidate / folder
    if folder == "exp2_250m":
        for candidate in sorted(p for p in INPUT.rglob("*") if p.is_dir()):
            if (candidate / "ckpt" / "latest.pt").is_file() and "250m" in str(candidate).lower():
                return candidate
    raise SystemExit(f"checkpoint for {folder} not attached")


def emit(tag, path):
    print(f"RESULT_{tag}_BEGIN", flush=True)
    print(json.dumps(json.loads(Path(path).read_text())), flush=True)
    print(f"RESULT_{tag}_END", flush=True)


def spectrum250():
    d = scale_dir("exp2_250m")
    script = ROOT / "experiments" / "analyze_risk_capacity_spectrum.py"
    common = ["--checkpoint", d / "ckpt" / "latest.pt", "--data", d / "data" / "val.bin",
              "--device", "cuda"]
    runs = {
        "v5": ["--bootstrap-draws", "10000"],
        "A_extended": ["--future-horizon", "128", "--bootstrap-draws", "2000"],
        "B_position_matched": ["--future-horizon", "32", "--position-horizon", "128",
                               "--bootstrap-draws", "2000"],
    }
    for tag, extra in runs.items():
        out = WORK / f"spectrum250_{tag}"
        if sh([sys.executable, "-B", script, *common, *extra, "--output-dir", out]):
            emit(f"spectrum250_{tag}", out / "risk_capacity_v5_summary.json")


def basis250():
    d = scale_dir("exp2_250m")
    out = WORK / "basis_250m.json"
    if sh([sys.executable, "-B", ROOT / "experiments" / "analyze_basis_dependence.py",
           "--checkpoint", d / "ckpt" / "latest.pt", "--data", d / "data" / "val.bin",
           "--output", out, "--device", "cuda"]):
        emit("basis250", out)


def benchmark():
    settings = {
        "30m": ("exp0_30m", "192"),
        "122m": ("exp1_122m", "256"),
    }
    for scale, (folder, prefill) in settings.items():
        d = scale_dir(folder)
        inputs = STAGE / "inputs" / scale
        policy = next(inputs.glob("*.pt"))
        for repeat in range(1, 4):
            out = WORK / f"benchmark_{scale}_rep{repeat}.json"
            if sh([sys.executable, "-B", ROOT / "experiments" / "benchmark_cache_memory_latency.py",
                   "--checkpoint", d / "ckpt" / "latest.pt", "--data", d / "data" / "val.bin",
                   "--policy", policy,
                   "--contextual-summary", inputs / "contextual_oracle_v1_summary.json",
                   "--output", out, "--device", "cuda", "--batch-size", "8",
                   "--prefill-length", prefill, "--decode-steps", "128"]):
                emit(f"benchmark_{scale}_rep{repeat}", out)


def publickv():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=False)
    for model in ("gpt2", "gpt2-medium"):
        out = WORK / f"public_kv_basis_{model.replace('-', '_')}.json"
        if sh([sys.executable, "-B", ROOT / "experiments" / "analyze_public_kv_basis.py",
               "--model", model, "--output", out, "--device", "cuda"]):
            emit(f"publickv_{model}", out)


def null250():
    d = scale_dir("exp2_250m")
    ref = next(p.parent for p in STAGE.rglob("risk_capacity_v5_records.json"))
    out = WORK / "null_250m.json"
    if sh([sys.executable, "-B", ROOT / "experiments" / "analyze_perturbation_null.py",
           "--checkpoint", d / "ckpt" / "latest.pt", "--data", d / "data" / "val.bin",
           "--reference-summary", ref / "risk_capacity_v5_summary.json",
           "--reference-records", ref / "risk_capacity_v5_records.json",
           "--device", "cuda", "--bootstrap-draws", "10000", "--covariance-null", "--output", out]):
        emit("null250", out)


def quant250():
    d = scale_dir("exp2_250m")
    ref = next(p.parent for p in STAGE.rglob("risk_capacity_v5_records.json"))
    out = WORK / "quant_250m.json"
    if sh([sys.executable, "-B", ROOT / "experiments" / "analyze_latent_quantization.py",
           "--checkpoint", d / "ckpt" / "latest.pt", "--data", d / "data" / "val.bin",
           "--reference-summary", ref / "risk_capacity_v5_summary.json",
           "--reference-records", ref / "risk_capacity_v5_records.json",
           "--device", "cuda", "--output", out]):
        emit("quant250", out)


def metric250():
    d = scale_dir("exp2_250m")
    ref = next(p.parent for p in STAGE.rglob("risk_capacity_v5_records.json"))
    out = WORK / "metric_bitwidth_250m.json"
    if sh([sys.executable, "-B", ROOT / "experiments" / "analyze_metric_and_bitwidth.py",
           "--checkpoint", d / "ckpt" / "latest.pt", "--data", d / "data" / "val.bin",
           "--reference-summary", ref / "risk_capacity_v5_summary.json",
           "--reference-records", ref / "risk_capacity_v5_records.json",
           "--device", "cuda", "--output", out]):
        emit("metric250", out)


def lowrank250():
    d = scale_dir("exp2_250m")
    ref = next(p.parent for p in STAGE.rglob("risk_capacity_v5_records.json"))
    out = WORK / "low_rank_250m.json"
    if sh([sys.executable, "-B", ROOT / "experiments" / "analyze_low_rank_and_matched_joint.py",
           "--checkpoint", d / "ckpt" / "latest.pt", "--data", d / "data" / "val.bin",
           "--reference-summary", ref / "risk_capacity_v5_summary.json",
           "--reference-records", ref / "risk_capacity_v5_records.json",
           "--device", "cuda", "--output", out]):
        emit("lowrank250", out)


def perpos250():
    d = scale_dir("exp2_250m")
    ref = next(p.parent for p in STAGE.rglob("risk_capacity_v5_records.json"))
    router = next(p.parent for p in STAGE.rglob("causal_heuristic_controls_router_bytes_fine.json"))
    out = WORK / "per_position_250m.json"
    ok = sh([sys.executable, "-B", ROOT / "experiments" / "analyze_per_position_exceedance.py",
             "--checkpoint", d / "ckpt" / "latest.pt", "--data", d / "data" / "val.bin",
             "--reference-summary", ref / "risk_capacity_v5_summary.json",
             "--reference-records", ref / "risk_capacity_v5_records.json",
             "--quant-reference", router / "quant_250m.json",
             "--router-dir", router, "--configs", "250m", "250m_fine",
             "--protocol-manifest", ROOT / "experiments" / "fresh_confirmation_manifest.json",
             "--device", "cuda", "--output", out])
    if ok:
        emit("perpos250", out)


# transformers/datasets match uv.lock; accelerate is only needed for device_map here.
PUBLIC_MLA_PINS = ["transformers==5.17.0", "datasets==5.0.1", "accelerate"]
PUBLIC_MLA_RUNS = {
    "publicmla_smoke": ["--n-calib-sequences", "2", "--n-eval-sequences", "2",
                        "--positions-per-sequence", "8", "--rank-grid", "64", "256", "512",
                        "--bases", "coord", "pca", "--bootstrap-draws", "1000"],
    "publicmla_a": ["--bases", "coord", "pca"],
    "publicmla_b": ["--bases", "grad", "model_metric"],
}


def publicmla():
    os.environ["HF_HOME"] = "/tmp/hf"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    subprocess.run(["df", "-h", "/tmp", "/kaggle/working"], check=False)
    subprocess.run(["free", "-g"], check=False)
    subprocess.run(["nvidia-smi"], check=False)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PUBLIC_MLA_PINS], check=True)
    out = WORK / f"{JOB}.json"
    if sh([sys.executable, "-B", ROOT / "experiments" / "analyze_public_mla_spectrum.py",
           "--output", out, *PUBLIC_MLA_RUNS[JOB]]):
        emit(JOB, out)


def publicmla_null():
    os.environ["HF_HOME"] = "/tmp/hf"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PUBLIC_MLA_PINS], check=True)
    ref = next(p.parent for p in STAGE.rglob("publicmla_a.raw.npz"))
    out = WORK / "public_mla_null.json"
    if sh([sys.executable, "-B", ROOT / "experiments" / "analyze_public_mla_null.py",
           "--reference-npz", ref / "publicmla_a.raw.npz", "--reference-summary", ref / "publicmla_a.json",
           "--model-revision", "604d5664dddd88a0433dbae533b7fe9472482de0",
           "--device", "cuda", "--bootstrap-draws", "10000", "--output", out]):
        emit("publicmla_null", out)


if __name__ == "__main__":
    pin_torch_for_p100()
    setup_repo()
    {"spectrum250": spectrum250, "basis250": basis250,
     "benchmark": benchmark, "publickv": publickv, "null250": null250, "quant250": quant250, "metric250": metric250, "lowrank250": lowrank250, "perpos250": perpos250, "publicmla_null": publicmla_null,
     **{job: publicmla for job in PUBLIC_MLA_RUNS}}[JOB]()
    print("ALL DONE", flush=True)
