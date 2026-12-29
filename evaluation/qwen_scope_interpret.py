"""Explain the comorbidity classifier with Qwen-Scope SAE features.

  1. rebuild the held-out split used by evaluate_qwen.py, split it by AUTHOR into
     discovery / confirm halves
  2. check the base-model SAE still reconstructs the LoRA-tuned residual stream
  3. discovery: attribute the margin (logit_comorbid - logit_not) to SAE features
  4. confirm: ablate the chosen features and compare with random features
  5. write the posts/tokens where each chosen feature fires, for you to read

python evaluation/qwen_scope_interpret.py --layer 11
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from transformers import AutoConfig, AutoTokenizer, Qwen3_5TextForSequenceClassification

ROOT = Path("/mnt/4tb/jason")
BASE = "Qwen/Qwen3.5-2B-Base"
SAE_REPO = "Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100"  # the variant Neuronpedia labels; L0_50 has different features
K = 100
SKIP = 1  # first token has an abnormal, huge activation: never encode or edit it


def held_out_posts():
    """Same rows as evaluate_qwen.py (which matches train_no_skf.py)."""
    df = pd.read_csv(ROOT / "anxiety_adhd.csv", low_memory=False).dropna(subset=["post", "comorbid"])
    df = df[df.post.str.strip().ne("")].copy()
    df["comorbid"] = df.comorbid.astype(int)
    pos, neg = df[df.comorbid == 1], df[df.comorbid == 0]
    df = pd.concat([pos, neg.sample(10 * len(pos), random_state=42)])
    train, test = train_test_split(df, train_size=0.67, random_state=42, stratify=df.comorbid)
    # Authors seen in training could be recognised rather than understood.
    return test[~test.author.isin(set(train.author))]


def load_model(adapter):
    tok = AutoTokenizer.from_pretrained(str(adapter))
    config = AutoConfig.from_pretrained(BASE).get_text_config()
    config.num_labels, config.pad_token_id, config.use_cache = 2, tok.pad_token_id, False
    # float32: ablation effects are smaller than bfloat16 rounding error
    model = Qwen3_5TextForSequenceClassification.from_pretrained(BASE, config=config, dtype=torch.float32)
    model = PeftModel.from_pretrained(model, str(adapter)).to("cuda").eval()
    model.requires_grad_(False)
    return tok, model


class SAE:
    def __init__(self, layer):
        path = hf_hub_download(SAE_REPO, f"layer{layer}.sae.pt")
        w = torch.load(path, map_location="cuda", weights_only=True)
        self.W_enc, self.b_enc = w["W_enc"].float(), w["b_enc"].float()
        self.W_dec, self.b_dec = w["W_dec"].float(), w["b_dec"].float()  # W_dec: (d_model, d_sae)

    def encode(self, x):
        """(tokens, d_model) -> top-k values and feature ids, each (tokens, K)"""
        return torch.relu(x @ self.W_enc.T + self.b_enc).topk(K, dim=-1)

    def decode(self, vals, idx):
        return torch.einsum("tk,dtk->td", vals, self.W_dec[:, idx]) + self.b_dec

    def part(self, vals, idx, feats):
        """The piece of the residual stream written by `feats`."""
        keep = torch.isin(idx, torch.as_tensor(feats, device=idx.device))
        return self.decode(vals * keep, idx) - self.b_dec


def run(model, layer_module, ids, edit):
    """Forward pass with `edit(residual) -> residual` applied after one layer."""
    def hook(_, __, out):
        return (edit(out[0]), *out[1:]) if isinstance(out, tuple) else edit(out)
    handle = layer_module.register_forward_hook(hook)
    try:
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
    finally:
        handle.remove()
    return logits[:, 1] - logits[:, 0]


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def neuronpedia_label(layer, feature):
    """Auto-generated description. Only layer 11 is hosted. Sends the feature id, never post text."""
    if layer != 11:
        return ""
    url = f"https://www.neuronpedia.org/api/feature/qwen3.5-2b-pt/11-qwenscope-res-32k/{feature}"
    try:
        with urlopen(Request(url, headers={"User-Agent": "python"}), timeout=20) as r:
            return "; ".join(e["description"] for e in json.load(r).get("explanations") or [])
    except Exception as exc:
        return f"(lookup failed: {exc})"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter", type=Path, default=ROOT / "qwen-comorbidity/adapter")
    p.add_argument("--layer", type=int, default=11, help="0-23; Neuronpedia hosts layer 11")
    p.add_argument("--per-class", type=int, default=400, help="posts per class")
    p.add_argument("--top", type=int, default=10, help="features to keep in each direction")
    p.add_argument("--random-draws", type=int, default=5)
    a = p.parse_args()
    out = ROOT / "qwen-comorbidity/interpretability" / f"layer{a.layer}"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    df = held_out_posts()
    df = pd.concat([g.sample(min(a.per_class, len(g)), random_state=42) for _, g in df.groupby("comorbid")])
    authors = rng.permutation(df.author.unique())
    df["confirm"] = df.author.isin(set(authors[: len(authors) // 2]))
    df = df.reset_index(names="source_row")
    print(df.groupby(["confirm", "comorbid"]).size().to_string(), flush=True)

    tok, model = load_model(a.adapter)
    layer = model.base_model.model.model.layers[a.layer]
    sae = SAE(a.layer)
    ids = [tok(t, truncation=True, max_length=512, return_tensors="pt").input_ids.cuda() for t in df.post]

    # ---- pass 1: features, attribution, SAE fidelity ----
    n, d_sae = len(df), sae.W_enc.shape[0]
    max_act = np.zeros((n, d_sae), np.float32)   # strongest activation in each post
    attr = np.zeros((n, d_sae), np.float32)      # contribution to the margin, summed over tokens
    margin, sparse, resid_err = np.zeros(n), [], {"tuned": [], "base": []}

    def fvu(x, vals, idx):
        return ((x - sae.decode(vals, idx)).pow(2).sum() / (x - x.mean(0)).pow(2).sum()).item()

    for i, x_ids in enumerate(ids):
        box = {}
        def leaf(h):
            box["h"] = h.detach().requires_grad_(True)
            return box["h"]
        m = run(model, layer, x_ids, leaf)
        grad = torch.autograd.grad(m.sum(), box["h"])[0][0, SKIP:]
        margin[i] = m.item()
        x = box["h"].detach()[0, SKIP:]
        vals, idx = sae.encode(x)
        # d(margin)/d(activation) * activation
        contrib = vals * torch.einsum("td,dtk->tk", grad, sae.W_dec[:, idx])
        flat = idx.flatten()
        attr[i] = torch.zeros(d_sae, device="cuda").index_add_(0, flat, contrib.flatten()).cpu().numpy()
        max_act[i] = torch.zeros(d_sae, device="cuda").scatter_reduce_(
            0, flat, vals.flatten(), "amax").cpu().numpy()
        sparse.append((vals.cpu().numpy(), idx.cpu().numpy()))
        if len(x) > 10:
            resid_err["tuned"].append(fvu(x, vals, idx))
            if i % 10 == 0:
                with torch.no_grad(), model.disable_adapter():
                    def grab(h):
                        box["b"] = h
                        return h
                    run(model, layer, x_ids, grab)
                xb = box["b"][0, SKIP:]
                resid_err["base"].append(fvu(xb, *sae.encode(xb)))
        if (i + 1) % 100 == 0:
            print(f"attribution {i + 1}/{n}", flush=True)

    y, confirm = df.comorbid.to_numpy(), df.confirm.to_numpy()
    disc = ~confirm

    # ---- choose features on the discovery half only ----
    freq = (max_act[disc] > 0).mean(0)
    mean_attr = attr[disc].mean(0)
    mean_attr[freq < 0.05] = 0  # ignore features seen in under 5% of posts
    order = np.argsort(mean_attr)
    toward, away = order[::-1][: a.top].copy(), order[: a.top]
    chosen = np.concatenate([toward, away])
    # Controls: random features that are about equally common.
    pool = np.setdiff1d(np.where(freq >= 0.05)[0], chosen)
    def matched():
        return np.array([rng.choice(pool[np.argsort(np.abs(freq[pool] - freq[f]))[:30]]) for f in toward])
    sets = [[f] for f in chosen] + [toward, away] + [matched() for _ in range(a.random_draws)]

    # ---- pass 2: ablation on the confirm half ----
    where = np.where(confirm)[0]
    res = np.zeros((len(where), len(sets) + 2))  # clean, SAE-reconstruction, then one column per set
    for j, i in enumerate(where):
        def edit(h):
            h = h.clone()
            x = h[0, SKIP:].clone()
            vals, idx = sae.encode(x)
            h[1, SKIP:] = sae.decode(vals, idx)
            for r, feats in enumerate(sets):
                h[r + 2, SKIP:] = x - sae.part(vals, idx, feats)
            return h
        with torch.no_grad():
            res[j] = run(model, layer, ids[i].expand(len(sets) + 2, -1), edit).cpu().numpy()
        if (j + 1) % 100 == 0:
            print(f"ablation {j + 1}/{len(where)}", flush=True)
    delta = res[:, 2:] - res[:, :1]
    yc, c = y[where], len(chosen)

    rows = []
    for r, f in enumerate(chosen):
        on = max_act[where, f] > 0
        rows.append(dict(
            feature=int(f), direction="toward_comorbid" if r < a.top else "away_from_comorbid",
            mean_attribution=float(mean_attr[f]), post_frequency=float(freq[f]),
            ablation_change_when_active=float(delta[on, r].mean()) if on.any() else np.nan,
            confirm_posts_active=int(on.sum()),
            # does the feature track the true LABEL, regardless of what the model does?
            label_auc=auc(yc, max_act[where, f])))
    with ThreadPoolExecutor(5) as pool_:
        for row, label in zip(rows, pool_.map(lambda f: neuronpedia_label(a.layer, int(f)), chosen)):
            row["neuronpedia_label"] = label
    table = pd.DataFrame(rows)
    table.to_csv(out / "features.csv", index=False)

    summary = dict(
        layer=a.layer, posts=n, confirm_posts=len(where),
        model_auc_confirm=auc(yc, res[:, 0]),
        sae_unexplained_variance={k: float(np.median(v)) for k, v in resid_err.items()},
        sae_reconstruction_margin_spearman=float(spearmanr(res[:, 0], res[:, 1])[0]),
        sae_reconstruction_auc=auc(yc, res[:, 1]),
        margin_change=dict(
            ablate_toward=float(delta[:, c].mean()), ablate_away=float(delta[:, c + 1].mean()),
            ablate_random=[float(v) for v in delta[:, c + 2:].mean(0)]),
        auc_after=dict(ablate_toward=auc(yc, res[:, c + 2]), ablate_away=auc(yc, res[:, c + 3])),
        margin_std=float(res[:, 0].std()))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---- reading material: where does each feature fire? ----
    with (out / "contexts.md").open("w") as fh:
        for row in rows:
            f = row["feature"]
            fh.write(f"\n## Feature {f} ({row['direction']}, attribution {row['mean_attribution']:+.3f})\n\n"
                     f"Neuronpedia: {row['neuronpedia_label']}\n\n")
            for i in np.argsort(-max_act[:, f])[:12]:
                if max_act[i, f] <= 0:
                    break
                vals, idx = sparse[i]
                t = int((vals * (idx == f)).max(1).argmax()) + SKIP
                seq = ids[i][0]
                text = (tok.decode(seq[max(0, t - 25):t]) + " **[" + tok.decode(seq[t:t + 1]) + "]** "
                        + tok.decode(seq[t + 1:t + 12])).replace("\n", " ")
                fh.write(f"- act {max_act[i, f]:.1f}, label {y[i]}, margin {margin[i]:+.2f}: {text}\n")

    # ---- per-post explanations ----
    top = np.argsort(-attr, axis=1)[:, :5]
    df.assign(margin=margin, top_features=[
        "; ".join(f"{f}:{attr[i, f]:+.3f}" for f in top[i]) for i in range(n)
    ])[["source_row", "comorbid", "confirm", "margin", "top_features"]].to_csv(out / "posts.csv", index=False)

    print(json.dumps(summary, indent=2))
    print(table.round(3).to_string(index=False))
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
