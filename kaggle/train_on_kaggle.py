"""Run a plan of training runs on a Kaggle machine with two T4 GPUs.

Plans
  main   the four runs of the main comparison (3 epochs, seed 0):
           real / real+broken  x  query only / query plus output
         results in <out>/outputs/bird_dev/trained/
  seeds  the two query-plus-output settings again, 5 epochs, seeds 0, 1, 2,
         to see how much results move from one training run to the next
         results in <out>/outputs/bird_dev/trained_seeds/

Runs wait in one queue; whichever GPU is free takes the next one, so two
run at a time. Each run's log goes to <out>/logs/<run>.log and a progress
line is printed every few minutes. Each results folder holds one folder
per run (predictions and summary.json) and mlflow.db.

Usage, from a Kaggle notebook cell, after copying the project bundle:
  !python kaggle/train_on_kaggle.py --project /kaggle/working/project --out /kaggle/working --plan seeds
Extra arguments after -- go to every run, e.g. -- --limit 16 (quick test)
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PLANS = {
    # The first run used one queue per GPU: real/query-only then real+broken/query-only
    # on GPU 0, the two with-output runs on GPU 1. A shared queue in this order
    # starts the same pairs.
    "main": ("outputs/bird_dev/trained", [
        ["--data", "real"],
        ["--data", "real", "--with-output"],
        ["--data", "real+broken"],
        ["--data", "real+broken", "--with-output"],
    ]),
    # Longest runs first, so the two GPUs finish at about the same time.
    "seeds": ("outputs/bird_dev/trained_seeds", [
        ["--data", data, "--with-output", "--epochs", "5", "--seed", str(seed)]
        for data in ("real+broken", "real") for seed in (0, 1, 2)
    ]),
}
# 2 x 3,072-token texts per step keeps the longest batches well inside a T4's
# 16 GB; 8 steps per update gives an effective batch of 16.
COMMON = ["--max-length", "3072", "--batch-size", "2", "--grad-accum", "8", "--eval-batch-size", "8"]


def run_name(args: list[str]) -> str:
    data = args[args.index("--data") + 1]
    seed = args[args.index("--seed") + 1] if "--seed" in args else "0"
    return f"{data}-{'with' if '--with-output' in args else 'without'}_output-seed{seed}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", choices=sorted(PLANS), default="main")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    parser.add_argument("extra", nargs="*", help="passed to every run (put after --)")
    args = parser.parse_args()

    results_dir, queue = PLANS[args.plan]
    out_dir = args.out / results_dir
    logs = args.out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    script = args.project / "scripts/train_checker.py"
    queue = list(queue)
    print(f"plan {args.plan}: {len(queue)} runs on GPUs {args.gpus}, results in {out_dir}", flush=True)

    running: dict[int, tuple[subprocess.Popen, str, object]] = {}
    failed, start = [], time.time()

    def launch(gpu: int) -> None:
        if not queue:
            return
        run_args = queue.pop(0)
        name = run_name(run_args)
        log_file = (logs / f"{name}.log").open("w")
        cmd = [sys.executable, str(script), *run_args, *COMMON, "--out-dir", str(out_dir), *args.extra]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"}
        print(f"GPU {gpu}: starting {name}", flush=True)
        running[gpu] = (subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env, cwd=args.project), name, log_file)

    # Create the shared MLflow database once, so runs starting together do
    # not race to create its tables.
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow  # imported here: only needed for this step
    mlflow.set_tracking_uri(f"sqlite:///{(out_dir / 'mlflow.db').resolve()}")
    mlflow.set_experiment("sql-checker")

    for gpu in args.gpus:
        launch(gpu)
    last_report = 0.0
    while running:
        time.sleep(15)
        for gpu, (proc, name, log_file) in list(running.items()):
            if proc.poll() is None:
                continue
            log_file.close()
            status = "finished" if proc.returncode == 0 else f"FAILED (exit code {proc.returncode})"
            print(f"GPU {gpu}: {name} {status} after {(time.time() - start) / 60:.0f} min", flush=True)
            tail = (logs / f"{name}.log").read_text().splitlines()[-3 if proc.returncode == 0 else -25:]
            print("\n".join("    " + line for line in tail), flush=True)
            if proc.returncode != 0:
                failed.append(name)
            del running[gpu]
            launch(gpu)
        if time.time() - last_report > 300 and running:
            last_report = time.time()
            for gpu, (_, name, _) in running.items():
                lines = [l for l in (logs / f"{name}.log").read_text().splitlines() if l.startswith("[")]
                print(f"{(time.time() - start) / 60:5.0f} min  GPU {gpu}  {lines[-1] if lines else name + ': loading'}", flush=True)

    print(f"\nall runs done in {(time.time() - start) / 60:.0f} min" + (f"; FAILED: {failed}" if failed else ""), flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
