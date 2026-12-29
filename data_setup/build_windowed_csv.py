"""Give every post in anxiety_adhd.csv the same follow-up window (removes right censoring).

positive: author's first r/ADHD post is 6 to WINDOW months after this post
          (the 6-month gap is already enforced by build_anxiety_adhd_csv.py)
negative: author never posts in r/ADHD in our data
dropped:  posts with less than WINDOW months of data after them, and posts whose
          author first posts in r/ADHD only after the window
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path("/mnt/4tb/jason")

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--input", type=Path, default=ROOT / "anxiety_adhd.csv")
p.add_argument("--window", type=int, default=18, help="follow-up in months")
p.add_argument("--cutoff", default="2022-11-29", help="must match build_anxiety_adhd_csv.py")
p.add_argument("--output", type=Path)
a = p.parse_args()
out = a.output or ROOT / f"anxiety_adhd_{a.window}mo.csv"

df = pd.read_csv(a.input, low_memory=False)
posted = pd.to_datetime(df.created_at, utc=True, format="ISO8601")
adhd = pd.to_datetime(df.first_adhd_at, utc=True, format="ISO8601")
end = posted + pd.DateOffset(months=a.window)

followed = end <= pd.Timestamp(a.cutoff, tz="UTC")
positive = followed & adhd.notna() & (adhd <= end)
negative = followed & adhd.isna()

print(f"dropped, too little follow-up:   {(~followed).sum()}")
print(f"dropped, ADHD post after window: {(followed & adhd.notna() & (adhd > end)).sum()}")
df = df.assign(comorbid=positive.astype(int))[positive | negative]
df.to_csv(out, index=False, mode="x")  # "x": refuse to overwrite an existing file
print(f"{out}: {len(df)} posts, {positive.sum()} positive from {df.author[df.comorbid == 1].nunique()} authors")
