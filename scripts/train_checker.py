"""Fine-tune ModernBERT to tell correct SQL queries from wrong ones.

One run = one choice of training data and input (the four planned runs):
  --data real          writer queries only
  --data real+broken   plus deliberately broken queries and their references
  --with-output        the input text includes what the query returned

What happens
1. Load the examples (sqlcheck/training_data.py) and turn each text into
   tokens, cutting anything past --max-length.
2. Start from the pretrained ModernBERT with a new two-way output layer
   (correct / wrong), and train it for --epochs passes over the data.
3. After each epoch, score the validation set. The epoch with the best
   validation AUROC is kept: validation decides, never the test set.
4. With that model, predict the validation and test sets once, set the
   "90% of correct queries pass" cut-off on validation, and apply it to
   test. Everything goes to MLflow and to <out-dir>/<run name>/.

Vocabulary
- "loss": a number saying how wrong the model's probabilities are on a
  batch; training changes the model's weights to make it smaller.
- "learning rate": how big each change is. It rises over the first
  --warmup share of steps ("warm-up"), then falls to zero.
- "gradient accumulation": adding up the changes from several small
  batches before applying them, which acts like one bigger batch but
  needs only a small batch's memory.
- "mixed precision" (fp16): doing most arithmetic in 16-bit numbers on
  an NVIDIA GPU, about twice as fast and half the memory.
- "epoch": one pass over all the training examples.

Usage (from the project folder):
  uv run --group train python scripts/train_checker.py --data real
  uv run --group train python scripts/train_checker.py --data real+broken --with-output
  uv run --group train python scripts/train_checker.py --limit 32 --max-length 512 --epochs 1   (quick test)
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mlflow  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup  # noqa: E402

from sqlcheck.training import class_weights, evaluate, length_grouped_batches, pass_cut_off  # noqa: E402
from sqlcheck.training_data import DATA_CHOICES, TRAINING_DIR, load_examples  # noqa: E402

MODEL = "answerdotai/ModernBERT-base"
OUT_DIR = ROOT / "outputs/bird_dev/trained"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", choices=sorted(DATA_CHOICES), default="real")
    p.add_argument("--with-output", action="store_true")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--data-dir", type=Path, default=TRAINING_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--max-length", type=int, default=3072)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4, help="batches per weight update (effective batch = batch-size x this)")
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10, help="weight updates between training-loss lines")
    p.add_argument("--limit", type=int, help="use only this many examples per split (quick test)")
    p.add_argument("--gradient-checkpointing", action="store_true", help="less memory, about 30%% slower")
    p.add_argument("--save-model", action="store_true", help="also save the best model's weights (about 600 MB)")
    p.add_argument("--device", default="auto", help="cuda, mps, cpu or auto")
    p.add_argument("--mlflow-uri", help="default: sqlite:///<out-dir>/mlflow.db")
    return p.parse_args()


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def subsample(examples: list[dict], n: int | None, seed: int) -> list[dict]:
    """A random n examples, with both labels kept if possible (for quick tests)."""
    if not n or n >= len(examples):
        return examples
    rng = random.Random(seed)
    wrong = [e for e in examples if e["label"] == 1]
    right = [e for e in examples if e["label"] == 0]
    k = max(1, min(len(wrong), round(n * len(wrong) / len(examples))))
    return rng.sample(wrong, k) + rng.sample(right, min(len(right), n - k))


def pad(batch_ids: list[list[int]], pad_id: int, device) -> dict:
    """Pad token lists to the longest in the batch; attention_mask marks the real tokens."""
    longest = max(len(ids) for ids in batch_ids)
    input_ids = torch.full((len(batch_ids), longest), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch_ids), longest), dtype=torch.long)
    for row, ids in enumerate(batch_ids):
        input_ids[row, : len(ids)] = torch.tensor(ids)
        mask[row, : len(ids)] = 1
    return {"input_ids": input_ids.to(device), "attention_mask": mask.to(device)}


def mlflow_uri(out_dir: Path) -> str:
    return f"sqlite:///{(out_dir / 'mlflow.db').resolve()}"


def setup_mlflow(uri: str, experiment: str = "sql-checker") -> None:
    """Point MLflow at its database and experiment, creating them if needed.

    Two runs starting together can both try to create the database's
    tables; the loser gets an error, so retry a few times before giving up.
    (The Kaggle driver also creates it once before starting any run.)
    """
    mlflow.set_tracking_uri(uri)
    for attempt in range(5):
        try:
            mlflow.set_experiment(experiment)
            return
        except Exception:  # noqa: BLE001
            if attempt == 4:
                raise
            time.sleep(3 * (attempt + 1))


def safe_log(fn, *args, **kwargs) -> None:
    """Log to MLflow, retrying briefly; never let logging crash a long run.

    Two runs on one Kaggle machine share the MLflow database file, and
    SQLite lets only one write at a time, so a write can briefly fail.
    Everything that matters is also written to <run dir>/summary.json.
    """
    for attempt in range(3):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                print(f"warning: MLflow logging failed, continuing: {exc}", flush=True)
            time.sleep(2 * (attempt + 1))


@torch.no_grad()
def predict(model, token_ids, pad_id, batch_size, device, use_fp16) -> list[float]:
    """p_wrong for every example, in the original order."""
    model.eval()
    order = sorted(range(len(token_ids)), key=lambda i: len(token_ids[i]))  # similar lengths together
    p_wrong = [0.0] * len(token_ids)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
            logits = model(**pad([token_ids[i] for i in idx], pad_id, device)).logits
        probs = torch.softmax(logits.float(), dim=-1)[:, 1].tolist()
        for i, p in zip(idx, probs):
            p_wrong[i] = p
    model.train()
    return p_wrong


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    use_fp16 = device.type == "cuda"  # T4s have no bf16; MPS and CPU stay in 32-bit
    run_name = f"{args.data}-{'with' if args.with_output else 'without'}_output-seed{args.seed}"
    if args.limit:
        run_name += f"-limit{args.limit}"
    run_dir = args.out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = lambda *a: print(f"[{run_name}]", *a, flush=True)

    # 1. Data
    splits = {
        split: subsample(load_examples(split, args.data, args.with_output, args.data_dir), args.limit, args.seed)
        for split in ("train", "validation", "test")
    }
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokens = {
        split: tokenizer([e["text"] for e in ex], truncation=True, max_length=args.max_length)["input_ids"]
        for split, ex in splits.items()
    }
    train_labels = [e["label"] for e in splits["train"]]
    weights = class_weights(train_labels)
    cut = {s: sum(len(t) >= args.max_length for t in ids) for s, ids in tokens.items()}
    log(f"device {device}, fp16 {use_fp16}")
    for s, ex in splits.items():
        log(f"{s}: {len(ex)} examples, {sum(e['label'] for e in ex)} wrong, {cut[s]} cut at {args.max_length} tokens")

    # 2. Model, optimiser, learning-rate schedule
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2, attn_implementation="sdpa")
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device)
    no_decay = ("bias", "norm")  # weight decay is not applied to these, as is standard
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n.lower() for k in no_decay)], "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n.lower() for k in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=args.lr)
    batches_per_epoch = math.ceil(len(train_labels) / args.batch_size)
    total_updates = math.ceil(batches_per_epoch / args.grad_accum) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * total_updates), total_updates)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    setup_mlflow(args.mlflow_uri or mlflow_uri(args.out_dir))
    with mlflow.start_run(run_name=run_name):
        safe_log(mlflow.log_params, {**{k: str(v) for k, v in vars(args).items()}, "device": str(device), "fp16": use_fp16,
                           "class_weight_correct": round(weights[0], 4), "class_weight_wrong": round(weights[1], 4),
                           **{f"n_{s}": len(ex) for s, ex in splits.items()}})

        # 3. Train, scoring validation after each epoch
        rng = random.Random(args.seed)
        lengths = [len(t) for t in tokens["train"]]
        best = {"auroc": -1.0, "epoch": None, "state": None}
        update, start = 0, time.time()
        model.train()
        for epoch in range(1, args.epochs + 1):
            running, seen = 0.0, 0
            batches = length_grouped_batches(lengths, args.batch_size, rng)
            for b, idx in enumerate(batches, 1):
                inputs = pad([tokens["train"][i] for i in idx], tokenizer.pad_token_id, device)
                labels = torch.tensor([train_labels[i] for i in idx], device=device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                    logits = model(**inputs).logits
                loss = loss_fn(logits.float(), labels)
                scaler.scale(loss / args.grad_accum).backward()
                running, seen = running + loss.item() * len(idx), seen + len(idx)
                if b % args.grad_accum == 0 or b == len(batches):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # stops one bad batch making a huge change
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    update += 1
                    if update % args.log_every == 0:
                        safe_log(mlflow.log_metrics, {"train_loss": running / seen, "lr": scheduler.get_last_lr()[0]}, step=update)
                        log(f"epoch {epoch} update {update}/{total_updates} loss {running / seen:.4f} "
                            f"({(time.time() - start) / 60:.1f} min)")
                        running, seen = 0.0, 0

            p_val = predict(model, tokens["validation"], tokenizer.pad_token_id, args.eval_batch_size, device, use_fp16)
            val = evaluate(p_val, splits["validation"])
            safe_log(mlflow.log_metrics, {f"val_{k}": v for k, v in val.items() if v == v}, step=update)
            log(f"epoch {epoch} validation: AUROC {val['auroc']:.3f}, hard AUROC {val['hard_auroc']:.3f}, "
                f"catch {val['verdict_catch']:.1%}, pass {val['verdict_pass']:.1%}")
            if val["auroc"] > best["auroc"]:
                best = {"auroc": val["auroc"], "epoch": epoch,
                        "state": {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}}

        # 4. Best epoch: final predictions, cut-off from validation, test scores
        model.load_state_dict(best["state"])
        preds = {s: predict(model, tokens[s], tokenizer.pad_token_id, args.eval_batch_size, device, use_fp16)
                 for s in ("validation", "test")}
        cut_off = pass_cut_off(preds["validation"], [e["label"] for e in splits["validation"]], 0.9)
        results = {s: evaluate(preds[s], splits[s], cut_off) for s in preds}
        safe_log(mlflow.log_metric, "best_epoch", best["epoch"])
        for s, r in results.items():
            safe_log(mlflow.log_metrics, {f"final_{s}_{k}": v for k, v in r.items() if v == v})

        for s in preds:
            with (run_dir / f"predictions_{s}.jsonl").open("w") as f:
                for e, p in zip(splits[s], preds[s]):
                    f.write(json.dumps({"example_id": e["example_id"], "label": e["label"], "p_wrong": p}) + "\n")
        summary = {"run": run_name, "best_epoch": best["epoch"], "minutes": round((time.time() - start) / 60, 1),
                   "args": {k: str(v) for k, v in vars(args).items()}, "results": results}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if args.save_model:
            model.save_pretrained(run_dir / "model")
            tokenizer.save_pretrained(run_dir / "model")

    t = results["test"]
    log(f"done in {summary['minutes']} min, best epoch {best['epoch']}")
    log(f"test: AUROC {t['auroc']:.3f}, hard AUROC {t['hard_auroc']:.3f}, "
        f"with the validation cut-off: catch {t['cut_off_catch']:.1%}, pass {t['cut_off_pass']:.1%}, "
        f"hard catch {t['hard_cut_off_catch']:.1%}")


if __name__ == "__main__":
    main()
