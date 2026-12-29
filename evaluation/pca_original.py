"""PCA of the ORIGINAL dataset (anxiety_adhd.csv): do comorbid posts separate?

  tfidf: word features, every post
  qwen:  mean-pooled last-layer embeddings from the base model (not fine-tuned),
         every comorbid post plus --neg-per-pos random others

python evaluation/pca_original.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, Qwen3_5TextForSequenceClassification, AutoConfig

ROOT = Path("/mnt/4tb/jason")
MODEL = "Qwen/Qwen3.5-2B-Base"
OUT = ROOT / "qwen-comorbidity/pca"
BLUE, ORANGE, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"


def embed(posts, batch_size=16):
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "right"
    config = AutoConfig.from_pretrained(MODEL).get_text_config()
    config.use_cache = False
    model = Qwen3_5TextForSequenceClassification.from_pretrained(
        MODEL, config=config, dtype=torch.bfloat16).model.to("cuda").eval()
    ids = [tok(p, truncation=True, max_length=512).input_ids for p in posts]
    order = np.argsort([len(i) for i in ids])  # similar lengths together: little padding
    out = np.zeros((len(ids), config.hidden_size), np.float32)
    with torch.inference_mode():
        for k in range(0, len(order), batch_size):
            rows = order[k:k + batch_size]
            batch = tok.pad({"input_ids": [ids[i] for i in rows]}, return_tensors="pt").to("cuda")
            h = model(**batch).last_hidden_state.float()
            m = batch["attention_mask"].float()
            m[:, 0] = 0  # the first token has an abnormally large activation
            out[rows] = ((h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
            if k // batch_size % 100 == 0:
                print(f"embedded {k}/{len(ids)}", flush=True)
    return out


def analyse(name, scores, ratio, df):
    y = df.comorbid.to_numpy()
    length, date = df.post.str.len().rank(), df.created_utc.rank()
    pcs = pd.DataFrame([dict(
        pc=i + 1, explained_variance=ratio[i], auc=roc_auc_score(y, scores[:, i]),
        corr_length=np.corrcoef(pd.Series(scores[:, i]).rank(), length)[0, 1],
        corr_date=np.corrcoef(pd.Series(scores[:, i]).rank(), date)[0, 1]) for i in range(scores.shape[1])])
    pcs.to_csv(OUT / f"{name}_components.csv", index=False)
    print(f"\n{name}: {len(df)} posts, {y.sum()} comorbid\n{pcs.head(5).round(3).to_string(index=False)}")
    result = {"explained_2": float(ratio[:2].sum()), "explained_all": float(ratio.sum())}
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(y, y, df.author))
    for k in (2, 10, scores.shape[1]):
        clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        aucs = [roc_auc_score(y[b], clf.fit(scores[a, :k], y[a]).predict_proba(scores[b, :k])[:, 1]) for a, b in splits]
        result[f"cv_auc_{k}pcs"] = [float(np.mean(aucs)), float(np.std(aucs))]
    print(json.dumps(result, indent=2), flush=True)
    return result


def panel(ax, scores, ratio, y, title):
    rng = np.random.default_rng(42)
    pos = np.where(y == 1)[0]
    neg = rng.choice(np.where(y == 0)[0], len(pos), replace=False)  # equal numbers, so neither hides the other
    show = rng.permutation(np.r_[pos, neg])
    ax.scatter(scores[show, 0], scores[show, 1], s=9, alpha=.35, lw=0, c=np.where(y[show] == 1, ORANGE, BLUE))
    for label, color, marker in ((0, BLUE, "s"), (1, ORANGE, "o")):
        ax.scatter(*scores[y == label, :2].mean(0), s=110, c=color, marker=marker, ec=SURFACE, lw=2, zorder=3)
    for axis, i in ((ax.set_xlim, 0), (ax.set_ylim, 1)):
        lo, hi = np.percentile(scores[show, i], [.5, 99.5])
        axis(lo - .08 * (hi - lo), hi + .08 * (hi - lo))
    ax.set(xlabel=f"PC1 ({ratio[0]:.1%} of variance)", ylabel=f"PC2 ({ratio[1]:.1%} of variance)")
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.spines[:].set_visible(False); ax.tick_params(length=0, colors=MUTED)
    ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--components", type=int, default=50)
    p.add_argument("--neg-per-pos", type=int, default=3, help="for the Qwen embeddings")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "anxiety_adhd.csv", low_memory=False).dropna(subset=["post", "comorbid"])
    df = df[df.post.str.strip().ne("")].reset_index(drop=True)

    pos = df[df.comorbid == 1]
    sub = pd.concat([pos, df[df.comorbid == 0].sample(a.neg_per_pos * len(pos), random_state=42)])
    x = StandardScaler().fit_transform(embed(sub.post.tolist()))
    q = PCA(a.components, random_state=42)
    qs = q.fit_transform(x)

    vec = TfidfVectorizer(min_df=20, max_features=20000, sublinear_tf=True, stop_words="english", dtype=np.float32)
    t = PCA(a.components, svd_solver="arpack", random_state=42)
    ts = t.fit_transform(vec.fit_transform(df.post))
    words = vec.get_feature_names_out()
    for i in range(2):
        o = np.argsort(t.components_[i])
        print(f"tfidf PC{i + 1}: low = {', '.join(words[o[:10]])} | high = {', '.join(words[o[::-1][:10]])}")

    results = {"tfidf": analyse("tfidf", ts, t.explained_variance_ratio_, df),
               "qwen": analyse("qwen", qs, q.explained_variance_ratio_, sub)}
    (OUT / "summary.json").write_text(json.dumps(results, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), facecolor=SURFACE)
    for ax in axes:
        ax.set_facecolor(SURFACE)
    panel(axes[0], ts, t.explained_variance_ratio_, df.comorbid.to_numpy(), "Word features (TF-IDF)")
    panel(axes[1], qs, q.explained_variance_ratio_, sub.comorbid.to_numpy(), "Base Qwen embeddings")
    handles = [plt.Line2D([], [], ls="", marker=m, ms=9, mfc=c, mec=SURFACE, label=l)
               for m, c, l in (("o", ORANGE, "Comorbid"), ("s", BLUE, "Not comorbid"))]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(.985, .985))
    fig.suptitle("PCA of r/Anxiety posts, original dataset", x=.012, y=.975, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(.012, .015, f"Small dots: {len(pos):,} posts per class. Large markers: class means over all posts analysed. "
             "Axes trimmed to the central 99% of posts.", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .94))
    fig.savefig(OUT / "pca.png", dpi=170)
    print(f"Results: {OUT}")


if __name__ == "__main__":
    main()
