"""Build the Kaggle notebooks that run the models on Kaggle's GPUs.

Two notebooks:
- kaggle/sql_checker_writers.ipynb   the models write SQL (stage 1, done)
- kaggle/sql_checker_checkers.ipynb  the models judge the test queries (stage 2)

Each notebook carries a copy of the project code (and, for the checkers,
the queries to judge), so it is generated from the repo rather than edited
by hand. After changing the code, rebuild:

  uv run python scripts/build_kaggle_notebook.py

Then import the notebook into Kaggle
(Create > New Notebook, then File > Import Notebook).
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WRITERS_OUT = ROOT / "kaggle/sql_checker_writers.ipynb"
CHECKERS_OUT = ROOT / "kaggle/sql_checker_checkers.ipynb"

# Project files copied into the writer notebook, in this order.
WRITER_FILES = [
    "sqlcheck/__init__.py",
    "sqlcheck/harness.py",
    "sqlcheck/llm.py",
    "sqlcheck/prompts.py",
    "sqlcheck/questions.py",
    "scripts/run_writer.py",
    "models.toml",
    "splits/split.json",
]

# Files copied into the checker notebook. The queries to judge are rebuilt
# on Kaggle from the writer run's saved outputs and checked against these
# two files made on the Mac.
CHECKER_FILES = [
    "sqlcheck/__init__.py",
    "sqlcheck/harness.py",
    "sqlcheck/llm.py",
    "sqlcheck/prompts.py",
    "sqlcheck/questions.py",
    "scripts/make_checker_items.py",
    "scripts/run_checker.py",
    "models.toml",
    "splits/split.json",
]
CHECKER_ITEMS = ["outputs/bird_dev/checker/items.jsonl", "outputs/bird_dev/checker/schemas.json"]

# On Kaggle, code, data and the reply cache live here (not saved).
PROJECT = "/tmp/sql-checker"

SETTINGS = '''\
# Settings
OLLAMA_VERSION = "0.40.16"  # the same Ollama version as on the Mac
PARALLEL = 4                # questions each model answers at the same time
PROJECT = "{project}"   # code, data and reply cache (thrown away at the end)
OUT = "/kaggle/working"     # everything here is saved when the notebook finishes
MODEL_STORE = "/tmp/ollama-models"

# name in models.toml: (Ollama model, GPU number, port, fingerprint of the
# model file on the Mac). The fingerprint check proves Kaggle runs exactly
# the same model file as the Mac did.
MODELS = {{
    "qwen_coder_14b": ("qwen2.5-coder:14b", 0, 11434,
                       "sha256:ac9bc7a69dab38da1c790838955f1293420b55ab555ef6b4615efa1c1507b1ed"),
    "gemma3_12b": ("gemma3:12b", 1, 11435,
                   "sha256:13576eb6dd8d9d04b4da04d015ff343968628d3c2984195569d9d3585651d4f1"),
}}
'''.format(project=PROJECT)

CHECKS = '''\
# Check the two GPUs and the internet are switched on.
import subprocess, sys, urllib.request

assert sys.version_info >= (3, 11), "the project code needs Python 3.11 or newer"

try:
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip().splitlines()
except FileNotFoundError:
    gpus = []
print("GPUs:", gpus)
assert len(gpus) == 2, "Turn on Settings > Accelerator > GPU T4 x2, then run again."

try:
    urllib.request.urlopen("https://ollama.com", timeout=15)
except OSError as exc:
    raise SystemExit("Turn on Settings > Internet (needs a verified phone number).") from exc
print("Internet: on")
'''

DATA = '''\
# Download the full BIRD dev set (1,534 questions, 11 databases) from BIRD's own server and check it.
# Written one statement per line so it can be typed into Kaggle's editor without auto-indent damage.
import glob, hashlib, json, os, subprocess, zipfile
DEV_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"
DEV_MD5 = "04b4af221c9186361f09b16abfd917ec"  # fingerprint (ETag) that BIRD's server publishes for this file
zip_path = f"{PROJECT}/data/raw/dev.zip"
os.makedirs(os.path.dirname(zip_path), exist_ok=True)
subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", zip_path, DEV_URL], check=True)
data = open(zip_path, "rb").read()
assert hashlib.md5(data).hexdigest() == DEV_MD5, "dev.zip is not the expected file"
print("dev.zip ok, sha256:", hashlib.sha256(data).hexdigest())
zipfile.ZipFile(zip_path).extractall(f"{PROJECT}/data/bird_dev")
DEV_DIR = f"{PROJECT}/data/bird_dev/dev_20240627"
zipfile.ZipFile(f"{DEV_DIR}/dev_databases.zip").extractall(DEV_DIR)
DEV_QUESTIONS = f"{DEV_DIR}/dev.json"
found = sorted({os.path.dirname(os.path.dirname(p)) for p in glob.glob(f"{DEV_DIR}/**/*.sqlite", recursive=True) if "__MACOSX" not in p})
assert len(found) == 1, found
DEV_DATABASES = found[0]
questions = json.load(open(DEV_QUESTIONS))
missing = sorted({q["db_id"] for q in questions if not os.path.exists(f"{DEV_DATABASES}/{q['db_id']}/{q['db_id']}.sqlite")})
print(len(questions), "questions; databases in", DEV_DATABASES, "; missing:", missing or "none")
assert len(questions) == 1534 and not missing
'''

INSTALL = '''\
# Install Ollama, the program that runs the models (same version as the Mac).
!apt-get update -qq > /dev/null && apt-get install -y -qq zstd > /dev/null
!curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION={OLLAMA_VERSION} sh
!ollama --version
'''

SERVERS = '''\
# Start one Ollama per GPU, download each model, and check it fits on its GPU.
import json, os, subprocess, time, urllib.request

os.makedirs(f"{OUT}/logs", exist_ok=True)

def ollama_env(port, gpu=None):
    env = {**os.environ, "OLLAMA_HOST": f"127.0.0.1:{port}", "OLLAMA_MODELS": MODEL_STORE}
    if gpu is not None:
        env.update({
            "CUDA_VISIBLE_DEVICES": str(gpu),   # this server sees only its own GPU
            "OLLAMA_CONTEXT_LENGTH": "8192",    # same reading limit as the Mac
            "OLLAMA_FLASH_ATTENTION": "1",
            "OLLAMA_KV_CACHE_TYPE": "q8_0",
            "OLLAMA_NUM_PARALLEL": str(PARALLEL),
            "OLLAMA_KEEP_ALIVE": "-1",          # keep the model loaded
        })
    return env

servers = {}
for name, (tag, gpu, port, _) in MODELS.items():
    log = open(f"{OUT}/logs/ollama_{name}.log", "w")
    servers[name] = subprocess.Popen(["ollama", "serve"], env=ollama_env(port, gpu),
                                     stdout=log, stderr=subprocess.STDOUT)

def wait_until_up(port):
    for _ in range(60):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/version", timeout=2)
            return
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"Ollama on port {port} did not start; see {OUT}/logs")

pulls = []
for name, (tag, gpu, port, _) in MODELS.items():
    wait_until_up(port)
    pulls.append(subprocess.Popen(["ollama", "pull", tag], env=ollama_env(port),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT))
assert all(p.wait() == 0 for p in pulls), "a model download failed"

for name, (tag, gpu, port, fingerprint) in MODELS.items():
    repo, size = tag.split(":")
    manifest = json.load(open(f"{MODEL_STORE}/manifests/registry.ollama.ai/library/{repo}/{size}"))
    model_file = next(layer["digest"] for layer in manifest["layers"]
                      if layer["mediaType"] == "application/vnd.ollama.image.model")
    assert model_file == fingerprint, f"{name}: not the same model file as on the Mac"

    body = json.dumps({"model": tag, "prompt": "Say OK.", "stream": False,
                       "options": {"num_predict": 5}}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/api/generate", body,
                                     {"Content-Type": "application/json"})
    urllib.request.urlopen(request, timeout=900).read()
    placement = subprocess.run(["ollama", "ps"], env=ollama_env(port),
                               capture_output=True, text=True).stdout
    print(placement)
    assert "100% GPU" in placement, f"{name} does not fit on its GPU: set PARALLEL = 2 and run again"
    print(f"{name}: same model file as the Mac, fully on GPU {gpu}\\n")
'''

RUNNER = '''\
# Run both models at the same time, one per GPU, printing progress each minute.
import os, subprocess, sys, time

def count_lines(path):
    return sum(1 for _ in open(path)) if os.path.exists(path) else 0

def run_both(label, out_dir, extra_args=(), script="scripts/run_writer.py"):
    procs = {}
    for name, (tag, gpu, port, _) in MODELS.items():
        log_path = f"{OUT}/logs/{label}_{name}.log"
        cmd = [sys.executable, script, name,
               "--out-dir", out_dir, "--cache-dir", f"{PROJECT}/cache",
               "--base-url", f"http://127.0.0.1:{port}/v1",
               "--workers", str(PARALLEL), *extra_args]
        procs[name] = (subprocess.Popen(cmd, cwd=PROJECT, stdout=open(log_path, "w"),
                                        stderr=subprocess.STDOUT), log_path)
    start = time.time()
    while any(p.poll() is None for p, _ in procs.values()):
        time.sleep(60)
        done = {name: count_lines(f"{out_dir}/{name}.jsonl") for name in MODELS}
        print(f"{(time.time() - start) / 60:5.1f} min  lines written so far: {done}", flush=True)
    for name, (p, log_path) in procs.items():
        print(f"\\n== {name} (exit code {p.returncode}) ==")
        print("\\n".join(open(log_path).read().splitlines()[-9:]))
    print(f"\\ntook {(time.time() - start) / 60:.1f} min")
    assert all(p.returncode == 0 for p, _ in procs.values()), f"a run failed; see {OUT}/logs"
'''

PILOT = '''\
# The 2024 pilot (Kaggle vs Mac check) ran in version 2: Qwen 48.5%, Gemma 44.4%, matching the Mac.
'''

FULL = '''\
run_both("bird_dev", f"{OUT}/outputs/bird_dev/generations", ["--questions", DEV_QUESTIONS, "--databases", DEV_DATABASES])
'''

def checker_items_cell() -> str:
    digests = {Path(rel).name: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in CHECKER_ITEMS}
    return f'''\
# Build the 702 queries to judge from the writer run's saved outputs (attached as an input), then check the file is byte-for-byte the one made on the Mac.
import glob, hashlib, os, subprocess, sys
found = glob.glob("/kaggle/input/**/generations/qwen_coder_14b.jsonl", recursive=True)
assert len(found) == 1, f"attach the writer notebook's output (Add Input > Your Work); found {{found}}"
GENERATIONS = os.path.dirname(found[0])
ITEMS_DIR = f"{{PROJECT}}/outputs/bird_dev/checker"
r = subprocess.run([sys.executable, "scripts/make_checker_items.py", "--labels-dir", GENERATIONS, "--questions", DEV_QUESTIONS, "--databases", DEV_DATABASES, "--out-dir", ITEMS_DIR], cwd=PROJECT, capture_output=True, text=True)
print(r.stdout, r.stderr)
assert r.returncode == 0
EXPECTED_ITEMS = {json.dumps(digests)}
for name, digest in EXPECTED_ITEMS.items(): assert hashlib.sha256(open(f"{{ITEMS_DIR}}/{{name}}", "rb").read()).hexdigest() == digest, f"{{name}} differs from the Mac's"
print("queries to judge: identical to the Mac's")
'''


CHECKER_RUN = '''\
# Each model judges all 702 test queries twice (without and with the query's output): 1,404 checks per model.
run_both("checker", f"{OUT}/outputs/bird_dev/checker/checks", ["--items-dir", ITEMS_DIR], script="scripts/run_checker.py")
'''

FINISH = '''\
# Stop the model servers. The results are in the Output tab:
#   outputs/bird_dev/...                one file per model
#   logs/                               everything printed along the way
for p in servers.values():
    p.terminate()
for root, _, files in os.walk(f"{OUT}/outputs"):
    for f in files:
        print(os.path.join(root, f), count_lines(os.path.join(root, f)), "lines")
'''


def markdown(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(True),
    }


def code_file_cells(files: list[str]) -> list[dict]:
    dirs = sorted({str(Path(PROJECT, f).parent) for f in files})
    cells = [code("import os\n" + "".join(f"os.makedirs({d!r}, exist_ok=True)\n" for d in dirs))]
    for rel in files:
        text = (ROOT / rel).read_text(encoding="utf-8")
        if not text.strip():
            # %%writefile refuses an empty cell, so empty files are made in Python.
            cells.append(code(f"open({f'{PROJECT}/{rel}'!r}, 'w').close()  # empty file: {rel}\n"))
            continue
        if not text.endswith("\n"):
            text += "\n"
        cells.append(code(f"%%writefile {PROJECT}/{rel}\n{text}"))
    return cells


def fingerprint_cell(files: list[str]) -> dict:
    """A cell proving the copies on Kaggle are byte-for-byte the repo's files."""
    expected = {f"{PROJECT}/{rel}": hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in files}
    return code(
        "# Check every copied file is exactly the repo's version (sha256 worked out on the Mac).\n"
        "import hashlib\n"
        f"EXPECTED = {json.dumps(expected, indent=1)}\n"
        "for path, digest in EXPECTED.items():\n"
        "    assert hashlib.sha256(open(path, 'rb').read()).hexdigest() == digest, f'{path} differs from the repo'\n"
        "print(len(EXPECTED), 'files match the repo')\n"
    )


def build_writers() -> dict:
    cells = [
        markdown("""
# SQL checker: query writers on Kaggle

Two free models, Qwen2.5-Coder 14B and Gemma 3 12B, each write one SQLite
query for every question in the BIRD dev set (1,534). Each query is then run against the
database and labelled *correct* or *wrong* by comparing its result with the
reference query's result.

The models run through Ollama, one per GPU, using exactly the same model
files as on the Mac (the notebook checks their fingerprints).

**Before running:** in the right-hand panel, set *Accelerator* to **GPU T4 x2**
and switch **Internet** on. Then use **Save Version > Save & Run All** so it
runs to the end without the browser open (about 4–5 hours).

This notebook is generated by `scripts/build_kaggle_notebook.py` in the
repo. Change the code there and rebuild rather than editing it here.
"""),
        code(SETTINGS),
        code(CHECKS),
        markdown("""
## Project code

Copied from the repo so the notebook needs nothing else.
"""),
        *code_file_cells(WRITER_FILES),
        markdown("## Data and models"),
        code(DATA),
        code(INSTALL),
        code(SERVERS),
        markdown("""
## Runs

All 1,534 BIRD dev questions, both models at once. Labels made here are
provisional: they are redone on the Mac, where reference queries never hit
the time limit and BIRD's extra tie-break answers are taken into account.
"""),
        code(RUNNER),
        code(PILOT),
        code(FULL),
        code(FINISH),
    ]
    return notebook(cells)


def build_checkers() -> dict:
    cells = [
        markdown("""
# SQL checker: large checkers on Kaggle

The same two free models, Qwen2.5-Coder 14B and Gemma 3 12B, now act as
*checkers*. Each judges all 702 queries the two models wrote for the 3 test
databases (its own and the other's), twice:

- **without output:** it sees the schema, question, hint and query;
- **with output:** it also sees what the query returned when run.

For each, it gives a verdict (CORRECT / WRONG) and a probability that the
query is correct. The queries come from the writer notebook's saved output
(attach it with *Add Input > Your Work*) and are checked to be identical to
the Mac's. The right answers are not in this notebook; scoring happens on
the Mac.

**Before running:** in the right-hand panel, set *Accelerator* to **GPU T4 x2**
and switch **Internet** on (needed for BIRD, Ollama and the models). Then
use **Save Version > Save & Run All**.

This notebook is generated by `scripts/build_kaggle_notebook.py` in the
repo. Change the code there and rebuild rather than editing it here.
"""),
        code(SETTINGS),
        code(CHECKS),
        markdown("""
## Project code

Copied from the repo, then checked against the repo's fingerprints.
"""),
        *code_file_cells(CHECKER_FILES),
        fingerprint_cell(CHECKER_FILES),
        markdown("## The queries to judge"),
        code(DATA),
        code(checker_items_cell()),
        markdown("## Models"),
        code(INSTALL),
        code(SERVERS),
        markdown("## Runs"),
        code(RUNNER),
        code(CHECKER_RUN),
        code(FINISH),
    ]
    return notebook(cells)


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True,
                       "isInternetEnabled": True, "language": "python", "sourceType": "notebook"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    for path, build in ((WRITERS_OUT, build_writers), (CHECKERS_OUT, build_checkers)):
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
