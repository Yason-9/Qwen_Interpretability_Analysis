# Interpreting a comorbidity classifier for anxiety and ADHD

Can a language model tell, from a post in r/Anxiety, that its author will later post in r/ADHD? And if it can, what is it picking up on?

This project fine-tunes Qwen3.5-2B on that prediction task, then uses sparse autoencoder (SAE) features to look at what drives its decisions. The interpretability is the point; the classifier is the thing being interpreted.

**Status: work in progress.** The first model barely detects comorbid posts (see [Results so far](#results-so-far)). The dataset and validation have since been redesigned, and results from the new setup are not in this repo yet. Neither are any SAE results.

## What "comorbid" means here

The label describes posting behaviour, not a diagnosis.

- **Comorbid (1):** the author posted in r/Anxiety, and first posted in r/ADHD at least six months later. Only their r/Anxiety posts from before that six-month gap are kept.
- **Not comorbid (0):** the author posted in r/Anxiety and never appears in our r/ADHD data. They may still have ADHD, or have posted elsewhere.
- **Excluded:** authors whose first r/ADHD post came before, or at the same time as, their first r/Anxiety post.

Posts run from 16 February 2020 to 28 November 2022 (UTC). Every example is an r/Anxiety post; r/ADHD posts are used only for labelling.

## Pipeline

```
data_setup/   build the labelled dataset
training/     fine-tune the classifier
evaluation/   score, plot and interpret trained models
```

Data files and the `qwen-comorbidity/` outputs stay in the project folder, not in these folders.

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `data_setup/build_anxiety_adhd_csv.py` | Builds the labelled dataset from Reddit JSONL exports |
| 2 | `data_setup/build_windowed_csv.py` | Gives every post the same follow-up window (18 months by default) |
| 3 | `training/train_skf.py` | **Current training script.** 5-fold cross-validation on the windowed data, with no author in both train and test |
| 4 | `evaluation/qwen_scope_interpret.py` | Attributes the classifier's decisions to SAE features, then tests them by ablation |

Scripts from the first version, kept so its results can be reproduced:

| Script | What it does |
| --- | --- |
| `training/train_no_skf.py` | Trains on one random 67/33 split of the unwindowed data |
| `evaluation/evaluate_qwen.py` | Scores that model on its held-out posts |
| `evaluation/plot_old_model.py` | Draws the three figures in `qwen-comorbidity/plots_old_model/` |

**Step 4 still targets the first model.** By default, `qwen_scope_interpret.py` loads the `train_no_skf.py` adapter and rebuilds that script's split. Passing a fold from `train_skf.py` with `--adapter` is not enough: the held-out posts would come from the wrong dataset and could include posts that fold trained on. `evaluate_qwen.py` has the same limitation.

## Model

- **Base:** `Qwen/Qwen3.5-2B-Base` with a two-class classification head
- **Fine-tuning:** LoRA on all linear layers (rank 4, alpha 8, dropout 0.05)
- **Input:** post title and body, cut to 512 tokens
- **Class balance:** 10 non-comorbid posts sampled for each comorbid post

## How the interpretability works

`qwen_scope_interpret.py` uses the Qwen-Scope SAE for the base model (`Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100`), at layer 11 by default.

1. Take held-out posts whose authors were not in training, and split them by author into a discovery half and a confirmation half.
2. Check that the SAE, which was trained on the base model, still reconstructs the fine-tuned model's activations.
3. On the discovery half, find the features that push decisions most strongly toward or away from "comorbid".
4. On the confirmation half, remove those features and compare the effect with removing random features that are about as common.
5. Save the passages where each feature fires, to be read by a person.

## Results so far

These are for the first model only (`train_no_skf.py`).

![Accuracy by class for the first model](qwen-comorbidity/plots_old_model/2_accuracy_by_class.png)

It caught 12 of 735 comorbid posts (1.6%). Its overall accuracy of 90.5% is slightly worse than always answering "not comorbid", which scores 90.9%.

Two problems in that setup led to the current one:

- **Uneven follow-up.** Authors who posted late in the period had less time to appear in r/ADHD, so some were labelled "not comorbid" only because the data ended. `build_windowed_csv.py` fixes this.
- **Author overlap.** Splitting by post let the same author appear in both train and test. `train_skf.py` splits by author instead.

![Comorbid authors by month](qwen-comorbidity/plots_old_model/3_comorbid_authors_by_month.png)

The original dataset has 2,227 comorbid posts from 1,065 authors.

## Running it

You need Python 3.10+, an NVIDIA GPU, and your own r/Anxiety and r/ADHD submission exports in JSONL format.

```bash
pip install -r requirements.txt
```

Every script except `build_anxiety_adhd_csv.py` has the project folder set to `/mnt/4tb/jason`. Change `ROOT` at the top of each one (for `evaluate_qwen.py`, pass `--root`). Then, from the top of the repo:

```bash
# 1. Build the dataset (write the output to your ROOT folder)
python data_setup/build_anxiety_adhd_csv.py --anxiety r_Anxiety_posts.jsonl --adhd r_ADHD_posts.jsonl --output /mnt/4tb/jason/anxiety_adhd.csv

# 2. Apply the 18-month follow-up window
python data_setup/build_windowed_csv.py

# 3. Cross-validate
python training/train_skf.py

# 4. Interpret the first model (needs its adapter: run train_no_skf.py first)
python training/train_no_skf.py
python evaluation/qwen_scope_interpret.py --layer 11
```

At layer 11, the interpretability script also looks up feature descriptions on Neuronpedia. It sends feature IDs only, never post text.

## Data and privacy

Reddit posts, usernames, per-post predictions and model weights are not published here. `.gitignore` blocks everything by default and allows only code, documentation and summary plots, so any new kind of file has to be allowed explicitly.

This is research code. It is not a screening or diagnostic tool and should not be used to make inferences about individuals.
