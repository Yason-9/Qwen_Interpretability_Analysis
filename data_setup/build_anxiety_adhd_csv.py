"""Build the labelled r/Anxiety dataset from Reddit JSONL exports.

comorbid = 1: the author later posted in r/ADHD. Only their r/Anxiety posts from
              at least 6 months before their first r/ADHD post are kept.
comorbid = 0: the author never posted in r/ADHD in our data.

Rules follow Lee et al. (2024), https://arxiv.org/abs/2403.05561, with one change:
r/ADHD posts whose text is empty or removed still count as posting in r/ADHD.
"""
import argparse
import json

import pandas as pd

START = pd.Timestamp("2020-02-16", tz="UTC")
CUTOFF = pd.Timestamp("2022-11-29", tz="UTC")  # exclusive
GAP = pd.DateOffset(months=6)
MISSING = ["", "[deleted]", "[removed]"]
FIELDS = ["id", "author", "created_utc", "title", "selftext", "removed_by_category"]


def load_posts(path):
    """Read an export, keeping posts in the study period with a known author."""
    with open(path, encoding="utf-8") as file:
        rows = [[post.get(field) for field in FIELDS] for post in map(json.loads, file)]
    df = pd.DataFrame(rows, columns=FIELDS)

    for column in ["author", "title", "selftext"]:
        df[column] = df[column].fillna("").str.strip()
    df["author"] = df["author"].str.lower()
    df["created_at"] = pd.to_datetime(df["created_utc"].astype(float), unit="s", utc=True)

    in_period = (df["created_at"] >= START) & (df["created_at"] < CUTOFF)
    return df[in_period & ~df["author"].isin(MISSING)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--anxiety", required=True, help="r/Anxiety posts (JSONL)")
    parser.add_argument("--adhd", required=True, help="r/ADHD posts (JSONL)")
    parser.add_argument("--output", default="anxiety_adhd.csv")
    args = parser.parse_args()

    # When did each author first post in r/ADHD? (blank if never)
    adhd = load_posts(args.adhd)
    first_adhd = adhd.groupby("author")["created_at"].min()

    # Keep r/Anxiety posts that still have their text
    df = load_posts(args.anxiety)
    has_text = ~df["selftext"].str.lower().isin(MISSING) & df["removed_by_category"].isna()
    df = df[has_text].drop_duplicates("id")

    # Label by author, then drop posts too close to, or after, the first r/ADHD post.
    # This also drops everyone who posted in r/ADHD first.
    df["first_adhd_at"] = df["author"].map(first_adhd)
    df["comorbid"] = df["first_adhd_at"].notna().astype(int)
    early_enough = df["created_at"] + GAP <= df["first_adhd_at"]
    df = df[(df["comorbid"] == 0) | early_enough]

    df["post"] = (df["title"] + "\n" + df["selftext"]).str.strip()
    for column in ["created_at", "first_adhd_at"]:
        df[column] = df[column].dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    columns = ["id", "author", "created_utc", "created_at", "title", "selftext", "post", "comorbid", "first_adhd_at"]
    df[columns].to_csv(args.output, index=False, mode="x")  # "x": refuse to overwrite an existing file

    for label, group in df.groupby("comorbid"):
        print(f"comorbid={label}: {len(group)} posts from {group['author'].nunique()} authors")


if __name__ == "__main__":
    main()
