"""Three figures describing the ORIGINAL dataset (anxiety_adhd.csv) and old model."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/mnt/4tb/jason")
OUT = ROOT / "qwen-comorbidity/plots_old_model"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "text.color": INK, "font.size": 11,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.titlelocation": "left", "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlepad": 14,
    "axes.axisbelow": True, "grid.color": GRID, "xtick.major.size": 0, "ytick.major.size": 0})


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(OUT / name)


df = pd.read_csv(ROOT / "anxiety_adhd.csv", low_memory=False)

# 1. posts per author
fig, ax = plt.subplots(figsize=(8.5, 4.8))
names = ["1", "2", "3–5", "6–10", "11+"]
for k, (label, name, color) in enumerate([(1, "Comorbid", ORANGE), (0, "Not comorbid", BLUE)]):
    c = df[df.comorbid == label].author.value_counts()
    share = 100 * pd.cut(c, [0, 1, 2, 5, 10, np.inf], labels=names).value_counts(sort=False) / len(c)
    bars = ax.bar(np.arange(5) + (k - .5) * .38, share, .36, color=color, label=f"{name} ({len(c):,} authors)")
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9, color=INK)
ax.set_xticks(range(5), names)
ax.set(xlabel="r/Anxiety posts per author", ylabel="Share of authors (%)", ylim=(0, 85),
       title="Most authors posted only once")
ax.grid(axis="y"); ax.legend(frameon=False)
save(fig, "1_author_distribution.png")

# 2. accuracy by true label
p = pd.read_csv(ROOT / "qwen-comorbidity/evaluations/20261123_142838_802376/predictions.csv")
ok = p.prediction == p.label
groups = [("Comorbid posts", ok[p.label == 1]), ("Not comorbid posts", ok[p.label == 0]), ("All posts", ok)]
fig, ax = plt.subplots(figsize=(8.5, 3))
for i, (name, g) in enumerate(groups):
    ax.barh(i, 100 * g.mean(), .5, color=ORANGE if i == 0 else BLUE if i == 1 else "#898781")
    ax.text(100 * g.mean() + 1.2, i, f"{100 * g.mean():.1f}%  ({g.sum():,} of {len(g):,})", va="center")
ax.set_yticks(range(3), [n for n, _ in groups]); ax.invert_yaxis()
ax.set(xlim=(0, 130), xlabel="Classified correctly (%), held-out posts, 0.5 cutoff",
       title=f"The old model caught {ok[p.label == 1].sum()} of {(p.label == 1).sum()} comorbid posts")
ax.set_xticks(range(0, 101, 20)); ax.grid(axis="x")
fig.text(.01, -.08, f"Always guessing “not comorbid” would score {100 * (p.label == 0).mean():.1f}% on all posts.", color=MUTED, fontsize=10)
save(fig, "2_accuracy_by_class.png")

# 3. comorbid authors by month of their r/Anxiety posts
pos = df[df.comorbid == 1]
months = pd.period_range("2020-02", "2022-11", freq="M")
n = pos.groupby(pd.PeriodIndex(pos.created_at.str[:7], freq="M")).author.nunique().reindex(months, fill_value=0)
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.bar(range(len(n)), n, .8, color=ORANGE)
edge = months.get_loc(pd.Period("2022-05", "M")) + .5
ax.axvspan(edge, len(n) - .5, color="#f0efec", zorder=0)
ax.text((edge + len(n) - .5) / 2, n.max() * .62, "No positives\npossible:\n< 6 months\nof data left", ha="center", va="center", color=MUTED, fontsize=9)
ticks = [i for i, m in enumerate(months) if m.month in (1, 4, 7, 10)]
ax.set_xticks(ticks, [months[i].strftime("%b\n%Y") if months[i].month == 1 or i == ticks[0] else months[i].strftime("%b") for i in ticks])
ax.set(xlim=(-.6, len(n) - .5), ylabel="Unique comorbid authors",
       title="Comorbid authors fade out as the data nears its end")
ax.grid(axis="y")
fig.text(.05, -.05, f"Month of r/Anxiety post, 16 Feb 2020 to 28 Nov 2022. {pos.author.nunique():,} authors in total; "
         "someone who posted in several months counts in each.", color=MUTED, fontsize=9.5)
save(fig, "3_comorbid_authors_by_month.png")
