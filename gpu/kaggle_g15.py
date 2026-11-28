"""G15 (after Phase 7): does looking at each photo larger, or mirrored, find more crowded cattle?

Inference only, on a free Kaggle GPU; no model is trained. Existing models predict every
cross-validation photo out of fold, three extra ways (scripts/run_baseline.py --scale/--flip):
  f     mirrored left to right, normal size (combined with the stored normal pass at home base);
  x15   enlarged 1.5 times, so each animal covers more pixels and touching animals sit further
        apart;
  x125  enlarged 1.25 times.
HS_SETS picks the model sets (space-separated):
  cv       the reference models of the official cross-validation (herdsight-rp-g2-3, ref_fold*);
  lofo     the leave-one-farm-out reference models, seed 0 (herdsight-rp-g6ref-3);
  lofo_s1  the same with seed 1 (herdsight-rp-g6ref-s1-1).
Predictions go to /kaggle/working/out/predictions/, named so scripts/phase2_compare.py and
scripts/phase2_lofo.py read them unchanged. Scoring stays at home base
(docs/plans/g15-crowded-cattle.md). The test farms are never fetched or read. Public data; not
a field result.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/tmp") if Path("/kaggle/tmp").exists() else Path("/tmp/hs")
OUT = Path("/kaggle/working/out")
STORAGE = WORK / "hs_storage"
SETS = os.environ.get("HS_SETS", "cv").split()
PASSES = [("f", 1.0, True), ("x15", 1.5, False), ("x125", 1.25, False)]
FARMS = ("Derval", "Jalogny", "Mauron")
MAX_HOURS = 11.3
T0 = time.time()
MODEL_SETS = {
    "cv": ("herdsight-rp-g2-3", [f"ref_fold{k}" for k in range(3)]),
    "lofo": ("herdsight-rp-g6ref-3", [f"g6ref_{f}" for f in FARMS]),
    "lofo_s1": ("herdsight-rp-g6ref-s1-1", [f"g6ref_s1_{f}" for f in FARMS]),
}


def sh(*cmd: object, env: dict | None = None, cwd: Path | None = None) -> None:
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, env=env, cwd=cwd)


def code_root() -> Path:
    dest = WORK / "HerdSight"
    if dest.exists():
        return dest
    for p in INPUT.rglob("run_baseline.py"):
        if p.parent.name == "scripts" and (p.parent.parent / "gpu" / "kaggle_photos.py").exists():
            shutil.copytree(p.parent.parent, dest)
            return dest
    zipfile.ZipFile(next(INPUT.rglob("code_*.zip"))).extractall(dest)
    return dest


def model_path(name: str) -> Path:
    onnx = next(INPUT.rglob(f"{name}/last.onnx"))
    want = json.loads((onnx.parent / "run.json").read_text())["onnx_sha256"]
    if hashlib.sha256(onnx.read_bytes()).hexdigest() != want:
        raise SystemExit(f"model hash differs: {name}")
    return onnx


def gpu_env() -> dict:
    """ONNX Runtime 1.22 needs CUDA 12 and cuDNN 9 libraries, which Kaggle's image does not put
    on the loader path (the G13 run fell back to the CPU). Install them and point the loader at
    them."""
    sh(sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu==1.22.0",
       "nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12", "nvidia-cufft-cu12",
       "nvidia-curand-cu12", "nvidia-cuda-nvrtc-cu12", "nvidia-cudnn-cu12==9.*",
       "stream-unzip")  # fmt: skip
    import site

    dirs = set()  # every lib folder of the pip NVIDIA packages (site-packages/nvidia/*/lib)
    for root in site.getsitepackages():
        for d in Path(root).glob("nvidia/*/lib"):
            if any(f.name.endswith(".so") or ".so." in f.name for f in d.iterdir()):
                dirs.add(str(d))
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(sorted(dirs) + [env.get("LD_LIBRARY_PATH", "")])
    return env


def check_gpu(env: dict, onnx: Path, n_gpus: int) -> None:
    code = (
        "import sys, numpy as np, onnxruntime as ort\n"
        "s = ort.InferenceSession(sys.argv[1], providers=['CUDAExecutionProvider'])\n"
        "assert s.get_providers()[0] == 'CUDAExecutionProvider', s.get_providers()\n"
        "s.run(None, {'images': np.zeros((1, 3, 640, 640), np.float32),"
        " 'orig_target_sizes': np.array([[640, 640]], np.int64)})\n"
        "print('ONNX Runtime on the GPU:', s.get_providers()[0])\n"
    )
    for g in range(n_gpus):
        sh(sys.executable, "-c", code, onnx, env={**env, "CUDA_VISIBLE_DEVICES": str(g)})


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    (OUT / "predictions").mkdir(parents=True, exist_ok=True)
    repo = code_root()
    env = gpu_env()
    env["PYTHONPATH"] = str(repo / "python")
    env["HERDSIGHT_STORAGE"] = str(STORAGE)
    out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    print(out, flush=True)
    n_gpus = max(1, out.count("GPU "))
    models = {name: model_path(name) for s in SETS for name in MODEL_SETS[s][1]}
    check_gpu(env, next(iter(models.values())), n_gpus)  # fail fast, before the 16.6 GB download
    free = shutil.disk_usage(WORK).free / 1e9
    print(f"free disk at {WORK}: {free:.0f} GB", flush=True)
    if free < 20:
        raise SystemExit("not enough disk for the photos")
    sh(sys.executable, repo / "gpu" / "kaggle_photos.py", "--dest", STORAGE, env=env)

    tasks = []  # (label, run_baseline arguments, run name)
    for tag, scale, flip in PASSES:
        for s in SETS:
            for name in MODEL_SETS[s][1]:
                extra = ["--scale", scale] + (["--flip"] if flip else [])
                if s == "cv":
                    fold = name.removeprefix("ref_")
                    run = f"dfine_ref_{tag}"
                    args = ["--fold", fold]
                else:
                    farm = name.rsplit("_", 1)[1]
                    prefix = "dfine_g6ref_s1" if s == "lofo_s1" else "dfine_g6ref"
                    run = f"{prefix}_{tag}_{farm}"
                    args = ["--fold", "all", "--farm", farm]
                tasks.append((f"{name}/{tag}", args + extra, run, models[name]))
    status: dict[str, str] = {}

    def run_task(i: int, task: tuple) -> None:
        label, args, run, onnx = task
        used = (time.time() - T0) / 3600
        if used > MAX_HOURS - 0.3:
            status[label] = "not started (time budget)"
            return
        left = int((MAX_HOURS - used) * 3600)
        e = {**env, "CUDA_VISIBLE_DEVICES": str(i % n_gpus)}
        script = str(repo / "scripts" / "run_baseline.py")
        cmd = ["timeout", str(left), sys.executable, script, "--detector", "dfine",
               "--onnx", str(onnx), "--name", run, "--gpu", *map(str, args)]  # fmt: skip
        t = time.time()
        r = subprocess.run(cmd, env=e)
        status[label] = f"exit {r.returncode} after {(time.time() - t) / 60:.0f} min"
        print(label, status[label], flush=True)
        src = STORAGE / "runs" / "baselines" / run
        if src.exists():
            shutil.copytree(src, OUT / "predictions" / run, dirs_exist_ok=True)
        for f in (repo / "results" / "baselines").glob(f"{run}_*_run.json"):
            shutil.copy2(f, OUT / "predictions" / f.name)

    # one worker per GPU; tasks in pass order, so a short session still finishes whole passes
    with ThreadPoolExecutor(max_workers=n_gpus) as pool:
        list(pool.map(run_task, range(len(tasks)), tasks))
    summary = {"job": "g15", "sets": SETS, "passes": [p[0] for p in PASSES], "gpus": n_gpus,
               "status": status, "session_hours": round((time.time() - T0) / 3600, 2)}  # fmt: skip
    (OUT / "session.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
