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
- Includes: accuracy, precision, recall, F1 

4. Model configuration 
- Retrieving configurations from Qwen3.5
- Using LoRA for fine tuning and classification head (need to do some research to investigate optimal model parameters)
- Define learning process hyperparameters and gradient descent optimizers 
"""

from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoConfig,
    AutoTokenizer,
    DataCollatorWithPadding,
    Qwen3_5TextForSequenceClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

import matplotlib.pyplot as plt

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)

set_seed(42)

ROOT = Path("/mnt/4tb/jason")
MODEL = "Qwen/Qwen3.5-2B-Base"
CSV = ROOT / "anxiety_adhd.csv"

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
    df = df.dropna(subset=["post", "comorbid"]).copy()
    df = df[df["post"].str.strip().ne("")].copy()

    df["comorbid"] = pd.to_numeric(df["comorbid"], errors="raise")
    assert df["comorbid"].isin([0, 1]).all()
    df["comorbid"] = df["comorbid"].astype(int)

    print(f"Total number of comorbid samples: {len(df[df['comorbid'] == 1])}")
    print(f"Total number of non-comorbid samples: {len(df[df['comorbid'] == 0])}")

    comorbid = len(df[df["comorbid"] == 1])
    non_comorbid = len(df[df["comorbid"] == 0])

    print(df[df["comorbid"] == 1][["post"]].head())

    if comorbid < non_comorbid:
        df = pd.concat(
            [
                df[df["comorbid"] == 1],
                df[df["comorbid"] == 0].sample(comorbid * 10, random_state=42),
            ]
        )

    fig, ax = plt.subplots(figsize=(8, 6))

    num_c = ax.bar("Number of Comorbid", len(df[df["comorbid"] == 1]), label="Comorbid", color="blue")
    num_nc = ax.bar("Number of Non-Comorbid", len(df[df["comorbid"] == 0]), label="Non-Comorbid", color="orange")
    ax.bar_label(num_c, label="Comorbid", color="black")
    ax.bar_label(num_nc, label="Non-Comorbid", color="black")
    ax.set_xlabel("Category")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Comorbid and Non-Comorbid Samples")
    ax.legend()
    plot_path = ROOT / "comorbidity_distribution.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {plot_path}", flush=True)

    train_dataset, test_dataset = train_test_split(
        df, train_size=0.67, random_state=42, stratify=df["comorbid"]
    )

    train_dataset = Dataset.from_pandas(
        train_dataset[["post", "comorbid"]].rename(
            columns={"comorbid": "labels"}
        ),
        preserve_index=False,
    )

    test_dataset = Dataset.from_pandas(
        test_dataset[["post", "comorbid"]].rename(
            columns={"comorbid": "labels"}
        ),
        preserve_index=False,
    )
    
    return train_dataset, test_dataset

####### TOKENIZATION #######
def tokenize(batch):
    return tokenizer(
        batch["post"],
        truncation=True,
        max_length=512,
    )

def dataset_tokenization(train_dataset, test_dataset):
    """
    Tokenize the dataset for training and testing.
    """
    train_dataset = train_dataset.map(
        tokenize,
        batched=True,
        remove_columns=["post"],
    )

    test_dataset = test_dataset.map(
        tokenize,
        batched=True,
        remove_columns=["post"],
    )

    return train_dataset, test_dataset

####### METRICS #######
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]

    predictions = np.argmax(logits, axis=-1)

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
    }

####### MODEL AND TRAINING SETUP #######
def model_and_training_setup(train_dataset, test_dataset):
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
        output_dir=str(ROOT / "qwen-comorbidity/checkpoints"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        num_train_epochs=3,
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
        data_collator=DataCollatorWithPadding(tokenizer),
    )

    print(train_dataset.column_names)

    trainer.train()

    save_path = ROOT / "qwen-comorbidity/adapter"
    trainer.save_model(str(save_path))
    tokenizer.save_pretrained(save_path)

    history = pd.DataFrame(trainer.state.log_history)
    output_dir = Path(args.output_dir)
    history.to_csv(output_dir / "metrics_history.csv", index=False)
    
    train_loss = history[["epoch", "loss"]].apply(pd.to_numeric, errors='coerce').dropna()    
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_loss["epoch"], train_loss["loss"], marker=".", label="Training loss")
    ax.set(xlabel="Epoch", ylabel="Loss", title="Qwen training loss")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "loss_by_epoch.png", dpi=150)
    plt.close(fig)

    print(trainer.evaluate(eval_dataset=test_dataset))

def main():
    train_dataset, test_dataset = dataset_construction()
    train_dataset, test_dataset = dataset_tokenization(train_dataset, test_dataset)
    model_and_training_setup(train_dataset, test_dataset)

if __name__ == "__main__":
    main()