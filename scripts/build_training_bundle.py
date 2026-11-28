"""Package the training code and data for Kaggle, plus the notebooks that run it.

Writes:
  kaggle/training_bundle.zip                 upload this once as a Kaggle Dataset
                                             (only made if missing, or with --rebuild)
  kaggle/sql_checker_training.ipynb          check and copy the bundle, run the
                                             four main trainings, show the results
  kaggle/sql_checker_training_seeds.ipynb    the same check, then type in any
                                             file changed since the upload, run
                                             the seeds plan, show mean and spread

The notebooks hold the sha256 fingerprint of every file in the uploaded
zip, so they refuse to train if what Kaggle has differs from it.

Usage (from the project folder):
  uv run python scripts/build_training_bundle.py
  uv run python scripts/build_training_bundle.py --rebuild   (new zip; upload it again)
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "kaggle/training_bundle.zip"
NOTEBOOK = ROOT / "kaggle/sql_checker_training.ipynb"
SEEDS_NOTEBOOK = ROOT / "kaggle/sql_checker_training_seeds.ipynb"
FILES = [
    "sqlcheck/__init__.py",
    "sqlcheck/scoring.py",
    "sqlcheck/training.py",
    "sqlcheck/training_data.py",
    "scripts/train_checker.py",
    "kaggle/train_on_kaggle.py",
    "outputs/bird_dev/training/train.jsonl",
    "outputs/bird_dev/training/validation.jsonl",
    "outputs/bird_dev/training/test.jsonl",
    "outputs/bird_dev/training/schemas.json",
]

SETUP = '''\
# 1. Find the uploaded bundle, check every file matches the Mac, copy it.
import glob, hashlib, shutil, subprocess, sys
from pathlib import Path

EXPECTED = {expected}

found = glob.glob("/kaggle/input/**/scripts/train_checker.py", recursive=True)
assert len(found) == 1, f"expected the bundle once under /kaggle/input, found {{found}}"
source = Path(found[0]).parent.parent
PROJECT = Path("/kaggle/working/project")
bad = []
for rel, sha in EXPECTED.items():
    data = (source / rel).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        bad.append(rel)
    (PROJECT / rel).parent.mkdir(parents=True, exist_ok=True)
    (PROJECT / rel).write_bytes(data)
assert not bad, f"these files differ from the Mac: {{bad}}"
print(f"{{len(EXPECTED)}} files match the Mac, copied to {{PROJECT}}")

try:
    import mlflow
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mlflow"], check=True)
import torch, transformers, mlflow
print("torch", torch.__version__, "| transformers", transformers.__version__, "| mlflow", mlflow.__version__)
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
assert torch.cuda.device_count() >= 1, "no GPU: set Accelerator to GPU T4 x2"
'''

RUN = '''\
# 2. The four training runs, two at a time (one per GPU). About 1.5-2.5 hours.
gpus = " ".join(str(i) for i in range(min(2, torch.cuda.device_count())))
!cd /kaggle/working/project && python kaggle/train_on_kaggle.py --project /kaggle/working/project --out /kaggle/working --gpus {gpus}
'''

RESULTS = '''\
# 3. Test results of each run (model chosen on validation; cut-off set on validation).
import json
rows = []
for f in sorted(Path("/kaggle/working/outputs/bird_dev/trained").glob("*/summary.json")):
    s = json.loads(f.read_text())
    t = s["results"]["test"]
    rows.append(f"{s['run']:34s} best epoch {s['best_epoch']}  AUROC {t['auroc']:.3f}  hard AUROC {t['hard_auroc']:.3f}  "
                f"catch {t['cut_off_catch']:.1%}  pass {t['cut_off_pass']:.1%}  hard catch {t['hard_cut_off_catch']:.1%}  "
                f"({s['minutes']} min)")
print("\\n".join(rows) or "no results")
'''


RUN_SEEDS = '''\
# 2. Six runs: real and real+broken, query plus output, 5 epochs, seeds 0, 1, 2. About 2.5 hours.
gpus = " ".join(str(i) for i in range(min(2, torch.cuda.device_count())))
!cd /kaggle/working/project && python kaggle/train_on_kaggle.py --project /kaggle/working/project --out /kaggle/working --plan seeds --gpus {gpus}
'''

RESULTS_SEEDS = '''\
# 3. Test results per run, then the mean and spread over seeds.
import json, statistics
by_setting = {}
for f in sorted(Path("/kaggle/working/outputs/bird_dev/trained_seeds").glob("*/summary.json")):
    s = json.loads(f.read_text())
    t = s["results"]["test"]
    by_setting.setdefault(s["run"].rsplit("-seed", 1)[0], []).append(t)
    print(f"{s['run']:34s} best epoch {s['best_epoch']}  AUROC {t['auroc']:.3f}  hard AUROC {t['hard_auroc']:.3f}  ({s['minutes']} min)")
for setting, ts in by_setting.items():
    for m in ("auroc", "hard_auroc"):
        v = [t[m] for t in ts]
        print(f"{setting:28s} {m:10s} mean {statistics.mean(v):.3f}  sd {statistics.stdev(v) if len(v) > 1 else 0:.3f}  over {len(v)} seeds")
'''


def cell(source: str) -> dict:
    lines = source.splitlines(keepends=True)
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines}


def save_notebook(path: Path, cells: list[str]) -> None:
    notebook = {
        "cells": [cell(c) for c in cells],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(notebook, indent=1) + "\n")
    print(f"{path.relative_to(ROOT)}: {len(cells)} cells")


def patch_cells(rel: str, data: bytes) -> list[str]:
    """Two cells that replace one bundle file on Kaggle and prove the result.

    Used for files changed since the bundle was uploaded, so a small code
    change does not need a new upload: the first cell writes the file
    (typed into Kaggle), the second checks its fingerprint.
    """
    text = data.decode("utf-8")
    target = f"/kaggle/working/project/{rel}"
    write = f"%%writefile {target}\n{text}"
    check = (
        f"# Check the file just written is exactly the one on the Mac.\n"
        f"p = Path({target!r})\n"
        f"p.write_text(p.read_text().rstrip(\"\\n\") + \"\\n\")  # one final newline, as on the Mac\n"
        f"assert hashlib.sha256(p.read_bytes()).hexdigest() == {hashlib.sha256(data).hexdigest()!r}, \"{rel} differs from the Mac\"\n"
        f"print(\"{rel} matches the Mac\")\n"
    )
    return [write, check]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true",
                        help="remake the zip from the current files (it must then be uploaded again)")
    args = parser.parse_args()

    if args.rebuild or not BUNDLE.exists():
        with zipfile.ZipFile(BUNDLE, "w", zipfile.ZIP_DEFLATED) as z:
            for rel in FILES:
                z.writestr(rel, (ROOT / rel).read_bytes())
        print(f"{BUNDLE.relative_to(ROOT)}: rebuilt, {len(FILES)} files, {BUNDLE.stat().st_size / 1e6:.1f} MB")
    # The notebooks check against what is in the zip, i.e. what was uploaded.
    with zipfile.ZipFile(BUNDLE) as z:
        uploaded = {rel: z.read(rel) for rel in FILES}
    expected = {rel: hashlib.sha256(data).hexdigest() for rel, data in uploaded.items()}
    expected_text = "{\n" + "".join(f"    {rel!r}: {sha!r},\n" for rel, sha in expected.items()) + "}"
    setup = SETUP.format(expected=expected_text)

    save_notebook(NOTEBOOK, [setup, RUN, RESULTS])

    changed = [rel for rel in FILES if (ROOT / rel).read_bytes() != uploaded[rel]]
    if changed:
        print("changed since upload (typed in by the seeds notebook):", ", ".join(changed))
    patches = [c for rel in changed for c in patch_cells(rel, (ROOT / rel).read_bytes())]
    save_notebook(SEEDS_NOTEBOOK, [setup, *patches, RUN_SEEDS, RESULTS_SEEDS])


if __name__ == "__main__":
    main()
