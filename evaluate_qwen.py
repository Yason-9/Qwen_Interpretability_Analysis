"""Evaluate a saved comorbidity adapter on the original seeded post split."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from peft import PeftConfig, PeftModel
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             balanced_accuracy_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import train_test_split
from transformers import AutoConfig, AutoTokenizer, Qwen3_5TextForSequenceClassification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/mnt/4tb/jason"))
    parser.add_argument("--adapter", type=Path, help="Override with a specific saved adapter or checkpoint")
    args = parser.parse_args()
    run = args.root / "qwen-comorbidity"
    checkpoints = sorted((run / "checkpoints").glob("checkpoint-[0-9]*"),
                         key=lambda p: int(p.name.split("-")[-1]), reverse=True)
    candidates = [args.adapter] if args.adapter else [run / "adapter", *checkpoints]
    adapter = next((p for p in candidates if (p / "adapter_config.json").is_file()
                    and any((p / n).is_file() for n in ("adapter_model.safetensors", "adapter_model.bin"))), None)
    if adapter is None:
        raise FileNotFoundError(f"No saved adapter weights in {candidates}")
    print(f"Evaluating {adapter}", flush=True)
    df = pd.read_csv(args.root / "anxiety_adhd.csv").dropna(subset=["post", "comorbid"])
    df = df[df.post.str.strip().ne("")].copy()
    df["comorbid"] = pd.to_numeric(df.comorbid, errors="raise")
    if set(df.comorbid.unique()) != {0, 1}:
        raise ValueError("Expected binary labels 0 and 1")
    pos, neg = df[df.comorbid == 1], df[df.comorbid == 0]
    if len(pos) < len(neg):
        df = pd.concat([pos, neg.sample(10 * len(pos), random_state=42)])
    train, test = train_test_split(df, train_size=0.67, random_state=42, stratify=df.comorbid)
    cfg = PeftConfig.from_pretrained(str(adapter))
    if "score" not in (cfg.modules_to_save or []):
        raise ValueError("Adapter does not declare the saved score head expected from train.py")
    base = cfg.base_model_name_or_path
    tok = AutoTokenizer.from_pretrained(str(adapter) if (adapter / "tokenizer_config.json").exists() else base)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    config = AutoConfig.from_pretrained(base).get_text_config()
    config.num_labels, config.pad_token_id, config.use_cache = 2, tok.pad_token_id, False
    model = Qwen3_5TextForSequenceClassification.from_pretrained(base, config=config, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, str(adapter)).to("cuda").eval()
    logits = []
    with torch.inference_mode():
        for i, post in enumerate(test.post, 1):
            batch = tok(post, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            logits.append(model(**batch).logits.float().cpu())
            if i % 500 == 0:
                print(f"{i}/{len(test)}", flush=True)
    logits = torch.cat(logits)
    y = test.comorbid.to_numpy(dtype=int)
    prob = logits.softmax(-1)[:, 1].numpy()
    pred = logits.argmax(-1).numpy()
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    metrics = dict(adapter=str(adapter), posts=len(y), positives=int(y.sum()), prevalence=float(y.mean()),
                   accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                   precision=p, recall=r, f1=f, average_precision=average_precision_score(y, prob),
                   roc_auc=roc_auc_score(y, prob),
                   eval_loss=torch.nn.functional.cross_entropy(logits, torch.from_numpy(y).long()).item())
    if "author" in df:
        metrics["authors_in_both_splits"] = len(set(train.author.dropna()) & set(test.author.dropna()))
    out = run / "evaluations" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(dict(source_row=test.index, label=y, prediction=pred, p_positive=prob)).to_csv(out / "predictions.csv", index=False)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=["Negative", "Positive"], cmap="Blues", colorbar=False, ax=ax)
    ax.set_title("Held-out post counts")
    precision, recall, _ = precision_recall_curve(y, prob)
    bx.step(recall, precision, where="post", label=f"AP = {metrics['average_precision']:.3f}")
    bx.axhline(y.mean(), ls="--", color="gray", label=f"Prevalence = {y.mean():.3f}")
    bx.set(xlabel="Recall", ylabel="Precision", title="Positive-class precision–recall", ylim=(0, 1.03))
    bx.legend()
    fig.savefig(out / "classification.png", dpi=180)
    plt.close(fig)
    state = next((p / "trainer_state.json" for p in ([adapter] if args.adapter else [adapter, *checkpoints])
                  if (p / "trainer_state.json").is_file()), None)
    history_csv = run / "checkpoints" / "metrics_history.csv"
    history = pd.DataFrame()
    if state:
        history = pd.DataFrame(json.loads(state.read_text())["log_history"])
    elif history_csv.exists() and not args.adapter:
        history = pd.read_csv(history_csv)
    if "epoch" in history and "loss" in history:
        history.to_csv(out / "history.csv", index=False)
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
        for field, name in [("loss", "Training"), ("eval_loss", "Evaluation")]:
            if field in history:
                v = history[["epoch", field]].apply(pd.to_numeric, errors="coerce").dropna()
                ax.plot(v.epoch, v[field], marker=".", label=name)
        ax.set(xlabel="Epoch", ylabel="Loss", title="Recorded loss during training")
        ax.legend()
        fig.savefig(out / "loss_by_epoch.png", dpi=180)
        plt.close(fig)
    print(json.dumps(metrics, indent=2))
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
