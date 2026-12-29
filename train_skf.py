"""
Current Pipeline For Qwen3_5TextForSequenceClassification Model (approx 3.7 GiB unquantized) with LoRA fine tuning for comorbidity classification

1. Pass in the dataset
- Includes all the comorbidity parameters in the original excel file 
- Filter to just include the post and comorbidity status, could do some future work with regards to the author 
- change label of comorbidity to dataset 
- train/test split

2. Initialize Qwen tokenizer
- with EOS padding on right side of text 
- pass each train/test set through tokenizer, initializing max length and truncation

3. Eval metrics
- Includes: accuracy, precision, recall, F1 (0.5 cutoff), ROC AUC, average precision (no cutoff)

4. Model configuration 
- Retrieving configurations from Qwen3.5
- Using LoRA for fine tuning and classification head (need to do some research to investigate optimal model parameters)
- Define learning process hyperparameters and gradient descent optimizers 
"""

from pathlib import Path
from datetime import datetime

import gc
import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoConfig, 
    AutoTokenizer, 
    DataCollatorWithPadding,
    Qwen3_5TextForSequenceClassification, 
    Trainer, 
    TrainingArguments, 
    set_seed
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, average_precision_score, precision_recall_fscore_support, roc_auc_score


set_seed(42)

ROOT = Path("/mnt/4tb/jason")
MODEL = "Qwen/Qwen3.5-2B-Base"
CSV = ROOT / "anxiety_adhd_18mo.csv"  # from build_windowed_csv.py
POSITIVE_WEIGHT = 10.0  # matches the 10:1 negative sampling in dataset_construction
RUN = ROOT / "qwen-comorbidity" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")

tokenizer = AutoTokenizer.from_pretrained(MODEL)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

####### DATASET CONSTRUCTION #######
def dataset_construction():
    """
    Construct the dataset for training and testing.
    """
    df = pd.read_csv(CSV)
    df = df.dropna(subset=["post", "comorbid", "author"]).copy()

    #ensuring that all posts are non-empty with a valid author
    df["author"] = df.author.str.strip().str.lower()
    df = df[
        df["post"].str.strip().ne("")
        & ~df["author"].isin(["", "[deleted]", "[removed]"])
    ].copy()

    #ensuring int values of comorbid + changing column name to labels
    df["comorbid"] = pd.to_numeric(df["comorbid"], errors="raise")
    assert df["comorbid"].isin([0, 1]).all()
    df["comorbid"] = df["comorbid"].astype(int)

    positive = df[df["comorbid"] == 1]
    negative = df[df["comorbid"] == 0]

    negative_sample = negative.sample(n=(len(positive) * 10))
    df = pd.concat([negative_sample, positive])

    df = df.rename(columns={"comorbid": "labels"})
    print(len(df))

    #for cross-validation

    #print(f"Total number of comorbid samples: {len(df[df['comorbid'] == 1])}")
    #print(f"Total number of non-comorbid samples: {len(df[df['comorbid'] == 0])}")
#
    #comorbid = len(df[df["comorbid"] == 1])
    #non_comorbid = len(df[df["comorbid"] == 0])

    #fig, ax = plt.subplots(figsize=(8, 6))

    #num_c = ax.bar("Number of Comorbid", len(df[df["comorbid"] == 1]), label="Comorbid", color="blue")
    #num_nc = ax.bar("Number of Non-Comorbid", len(df[df["comorbid"] == 0]), label="Non-Comorbid", color="orange")
    #ax.bar_label(num_c, label="Comorbid", color="black")
    #ax.bar_label(num_nc, label="Non-Comorbid", color="black")
    #ax.set_xlabel("Category")
    #ax.set_ylabel("Count")
    #ax.set_title("Distribution of Comorbid and Non-Comorbid Samples")
    #ax.legend()
    #plot_path = ROOT / "comorbidity_distribution.png"
    #fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    #print(f"Plot saved to {plot_path}", flush=True)

    return Dataset.from_pandas(df[["post","labels","author"]], preserve_index=False)

####### TOKENIZATION #######
def tokenize(batch):
    return tokenizer(
        batch["post"],
        truncation=True,
        max_length=512,
    )

def dataset_tokenization(dataset):
    """
    Tokenize the dataset for training and testing.
    """
    return dataset.map(tokenize, batched=True, remove_columns=["post"])

####### CROSS-VALIDATION #######
def cross_validation(dataset, n_splits=5):
    """
    Perform cross-validation on the dataset.
    Grouped by author (no author in both train and test), stratified by label.
    """
    labels = np.asarray(dataset["labels"])
    authors = np.asarray(dataset["author"])
    dataset = dataset.remove_columns("author")
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    splits = list(sgkf.split(np.zeros(len(labels)), labels, groups=authors))

    results = []

    for split_num, (train_idx, test_idx) in enumerate(splits):
        assert not set(authors[train_idx]) & set(authors[test_idx]), "author leakage"
        train_dataset = dataset.select(train_idx)
        test_dataset = dataset.select(test_idx)

        metrics = model_and_training_setup(train_dataset, test_dataset, fold_num=split_num)
    
        results.append({"fold": split_num, **metrics})

        pd.DataFrame(results).to_csv(RUN / f"cross_validation_results_{split_num}.csv", index=False)


####### METRICS #######
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]

    predictions = np.argmax(logits, axis=-1)
    scores = logits[:, 1] - logits[:, 0]  # ranks posts by P(comorbid), no cutoff needed

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="binary",
        zero_division=0,
    )

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc_score(labels, scores),
        "average_precision": average_precision_score(labels, scores),  # chance = share of positives
    }

####### LOSS #######
def weighted_loss(outputs, labels, num_items_in_batch=None):
    """
    Cross-entropy where a missed comorbid post costs POSITIVE_WEIGHT times more.
    Summed, then divided by the number of posts in the whole accumulated batch:
    the default weighted mean would cancel the weight at batch size 1.
    """
    logits = outputs.logits.float()
    weight = torch.tensor([1.0, POSITIVE_WEIGHT], device=logits.device)
    loss = torch.nn.functional.cross_entropy(
        logits, labels.view(-1), weight=weight, reduction="sum"
    )
    return loss / (num_items_in_batch if num_items_in_batch is not None else labels.numel())

####### MODEL AND TRAINING SETUP #######
def model_and_training_setup(train_dataset, test_dataset, fold_num=None):
    # Load an unquantized BF16 model with a binary classification head.
    config = AutoConfig.from_pretrained(MODEL).get_text_config()
    config.num_labels = 2
    config.pad_token_id = tokenizer.pad_token_id
    config.use_cache = False

    model = Qwen3_5TextForSequenceClassification.from_pretrained(
        MODEL,
        config=config,
        dtype=torch.bfloat16,
    ).to("cuda")

    # Train LoRA adapters and the classification head.
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="SEQ_CLS",
            r=4,
            lora_alpha=8,
            lora_dropout=0.05,
            target_modules="all-linear",
            modules_to_save=["score"],
            bias="none",
        ),
    )

    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=str(RUN / "checkpoints") if fold_num is None else str(RUN / "checkpoints" / f"fold_{fold_num}"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        num_train_epochs=1,
        learning_rate=2e-4,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch",
        save_strategy="epoch",
        save_steps=100,
        save_total_limit=2,
        logging_steps=20,
        report_to="none",
        label_names=["labels"],
        eval_strategy="epoch",
        per_device_eval_batch_size=1,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
        compute_loss_func=weighted_loss,
        data_collator=DataCollatorWithPadding(tokenizer),
    )

    print(train_dataset.column_names)

    trainer.train()

    save_path = RUN / "adapter" / f"fold_{fold_num}" if fold_num is not None else RUN / "adapter"
    trainer.save_model(str(save_path))
    tokenizer.save_pretrained(str(save_path))

    # Includes training loss every 20 steps and validation metrics each epoch.
    history = pd.DataFrame(trainer.state.log_history)
    history.to_csv(save_path / "metrics_history.csv", index=False)

    train_loss = history[["epoch", "loss"]].apply(pd.to_numeric, errors='coerce').dropna()    
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_loss["epoch"], train_loss["loss"], marker=".", label="Training loss")
    ax.set(xlabel="Epoch", ylabel="Loss", title="Qwen training loss")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path / f"loss_by_epoch_fold_{fold_num}.png", dpi=150)
    plt.close(fig)

    # With eval_strategy="epoch", the last epoch already evaluated this fold.
    metrics = next(
        entry.copy()
        for entry in reversed(trainer.state.log_history)
        if "eval_loss" in entry
    )
    
    print(f"Fold {fold_num} validation metrics: {metrics}")
    return metrics

def main():
    dataset = dataset_construction()
    tokenized_dataset = dataset_tokenization(dataset)
    cross_validation(tokenized_dataset, n_splits=5)

if __name__ == "__main__":
    main()