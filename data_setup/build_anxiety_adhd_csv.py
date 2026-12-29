#!/usr/bin/env python3
"""Build an Anxiety-post dataset from local Reddit JSONL exports (Python 3.10+).

Run:
  python data_setup/build_anxiety_adhd_csv.py --anxiety r_Anxiety_posts.jsonl --adhd r_ADHD_posts.jsonl --output anxiety_adhd.csv

Study rules: Use February 16, 2020 through November 28, 2022 inclusive (UTC).
Remove submissions with empty or removed bodies before finding first posts.
For users observed in both subreddits, keep every Anxiety post at least six
calendar months before their first observed ADHD post. Other Anxiety authors
receive label 0. Every CSV row is an Anxiety submission. No split is applied.

The label describes observed subreddit posting, not a confirmed diagnosis.
"Anxiety-only" means absent from the supplied ADHD data in the observation
window, not proof that the author never posted elsewhere or has no ADHD.
The exact paper count cannot be guaranteed from different source data.

Streams files line by line: RAM scales with Anxiety authors/post IDs, not the
ADHD file size. Standard library only for JSONL/.gz/.bz2/.xz; .zst requires
`python -m pip install zstandard`. Files must remain unchanged during the run.
"""

import argparse
import bz2
import calendar
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import gzip
import io
import json
import lzma
from pathlib import Path
import sys

UTC = timezone.utc
MISSING = {"", "[deleted]", "[removed]", "null", "none"}


def timestamp(value):
    """Accept Unix seconds (number/string) or an ISO timestamp; naive ISO is UTC."""
    if value is None or isinstance(value, bool):
        raise ValueError("missing/invalid created_utc")
    try:
        return datetime.fromtimestamp(float(value), UTC)
    except (TypeError, ValueError, OverflowError, OSError):
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def six_months_after(date):
    month_index = date.year * 12 + date.month - 1 + 6
    year, month = divmod(month_index, 12)
    month += 1
    day = min(date.day, calendar.monthrange(year, month)[1])
    return date.replace(year=year, month=month, day=day)


def iso(date):
    return date.isoformat().replace("+00:00", "Z") if date else ""


@contextmanager
def open_jsonl(path):
    suffix = path.suffix.lower()
    opener = {".gz": gzip.open, ".bz2": bz2.open, ".xz": lzma.open}.get(suffix, open)
    if suffix == ".zst":
        try:
            import zstandard
        except ImportError as exc:
            raise RuntimeError("For .zst input, run: python -m pip install zstandard") from exc
        with path.open("rb") as raw:
            with zstandard.ZstdDecompressor().stream_reader(raw) as stream:
                with io.TextIOWrapper(stream, encoding="utf-8-sig") as text:
                    yield text
    else:
        with opener(path, "rt", encoding="utf-8-sig") as text:
            yield text


timestamp_start = datetime(2020, 2, 16, tzinfo=UTC)


def records(paths, subreddit, cutoff, skip_invalid, stats):
    for path in paths:
        print(f"Reading {path}", file=sys.stderr, flush=True)
        with open_jsonl(path) as handle:
            for line_number, line in enumerate(handle, 1):
                stats["lines"] += 1
                if not line.strip():
                    stats["blank_lines"] += 1
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("JSON line must be an object")
                    sub = row.get("subreddit")
                    if not isinstance(sub, str):
                        raise ValueError("missing/invalid subreddit")
                    if sub.strip().lower().removeprefix("/r/").removeprefix("r/") != subreddit:
                        stats["other_subreddit"] += 1
                        continue
                    author = row.get("author")
                    if author is None or (isinstance(author, str) and author.strip().lower() in MISSING):
                        stats["unknown_author"] += 1
                        continue
                    if not isinstance(author, str):
                        raise ValueError("author must be a string")
                    when = timestamp(row.get("created_utc"))
                    if when < timestamp_start:
                        stats["before_start"] += 1
                        continue
                    if when >= cutoff:
                        stats["at_or_after_cutoff"] += 1
                        continue
                except (ValueError, TypeError, OverflowError, OSError) as exc:
                    stats["invalid"] += 1
                    if not skip_invalid:
                        raise ValueError(f"{path}, line {line_number}: {exc}") from exc
                    continue
                if row.get("removed_by_category") or not clean_text(row.get("selftext")):
                    stats["removed_or_empty"] += 1
                    continue
                stats["valid_records"] += 1
                stats["month_" + when.strftime("%Y-%m")] += 1
                yield row, author.strip().lower(), when


def clean_text(value):
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("title/selftext must be strings or null")
    return "" if value.strip().lower() in {"[deleted]", "[removed]"} else value.strip()


def build(args):
    cutoff = timestamp(args.cutoff)
    inputs = args.anxiety + args.adhd
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output = args.output.resolve()
    if args.output in {p.resolve() for p in inputs}:
        raise ValueError("Output must differ from every input file")
    if args.output.exists():
        raise FileExistsError(f"Output already exists; choose another --output: {args.output}")
    authors = {}
    scans = {name: Counter() for name in ("anxiety_index", "adhd_index", "anxiety_export")}
    for _, author, when in records(args.anxiety, "anxiety", cutoff, args.skip_invalid, scans["anxiety_index"]):
        if author not in authors:
            authors[author] = {"anxiety": when, "adhd": None}
        elif when < authors[author]["anxiety"]:
            authors[author]["anxiety"] = when
    if not authors:
        raise ValueError("No identifiable Anxiety authors before cutoff; check the inputs")
    for _, author, when in records(args.adhd, "adhd", cutoff, args.skip_invalid, scans["adhd_index"]):
        state = authors.get(author)
        if state is None:
            continue
        if state["adhd"] is None or when < state["adhd"]:
            state["adhd"] = when
    if not scans["adhd_index"]["valid_records"]:
        raise ValueError("No identifiable ADHD posts before cutoff; refusing to label everyone 0")

    author_counts = Counter()
    for state in authors.values():
        first = state["adhd"]
        if first is None:
            label, reason = 0, "anxiety_only"
        elif first <= state["anxiety"]:
            label, reason = None, "excluded_adhd_first_or_tied"
        else:
            label, reason = 1, "comorbid"
        state["label"] = label
        author_counts[reason] += 1

    columns = ["id", "author", "subreddit", "created_utc", "created_at", "title", "selftext", "post",
               "comorbid", "first_anxiety_at", "first_adhd_at"]
    seen = set()
    exported_authors = {0: set(), 1: set()}
    rows = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation avoids overwriting any existing result. A failed run
    # removes only the new incomplete CSV that this run created.
    with args.output.open("x", encoding="utf-8", newline="") as handle:
        try:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for row, author, when in records(args.anxiety, "anxiety", cutoff, args.skip_invalid, scans["anxiety_export"]):
                state = authors[author]
                label = state["label"]
                if label is None:
                    rows["excluded_author_posts"] += 1
                    continue
                if label == 1 and six_months_after(when) > state["adhd"]:
                    rows["too_close_to_or_after_first_adhd"] += 1
                    continue
                post_id = str(row.get("id") or "").strip().removeprefix("t3_")
                if not post_id:
                    raise ValueError("An included Anxiety post has no id; cannot deduplicate reliably")
                if post_id in seen:
                    rows["duplicate_ids"] += 1
                    continue
                title, body = clean_text(row.get("title")), clean_text(row.get("selftext"))
                post = "\n".join(part for part in (title, body) if part)
                if not post:
                    rows["empty_text"] += 1
                    continue
                seen.add(post_id)
                writer.writerow(dict(zip(columns, [post_id, author, "Anxiety", when.timestamp(), iso(when),
                    title, body, post, label, iso(state["anxiety"]), iso(state["adhd"])])))
                rows[f"comorbid_{label}"] += 1
                exported_authors[label].add(author)
        except BaseException:
            handle.close()
            args.output.unlink()
            raise
    summary = {
        "output": str(args.output), "cutoff_exclusive": iso(cutoff), "start_inclusive": iso(timestamp_start),
        "total_posts": rows["comorbid_0"] + rows["comorbid_1"],
        "posts": dict(rows), "authors_before_per_post_gap": dict(author_counts),
        "exported_authors": {str(k): len(v) for k, v in exported_authors.items()},
        "scans": {k: dict(v) for k, v in scans.items()},
    }
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--anxiety", nargs="+", type=Path, required=True, help="One or more Anxiety JSONL files")
    parser.add_argument("--adhd", nargs="+", type=Path, required=True, help="One or more ADHD JSONL files")
    parser.add_argument("--output", type=Path, default=Path("anxiety_adhd.csv"))
    parser.add_argument("--cutoff", default="2022-11-29T00:00:00Z", help="Exclusive UTC observation cutoff")
    parser.add_argument("--skip-invalid", action="store_true", help="Skip malformed records (counts printed); default is to fail")
    args = parser.parse_args()
    try:
        build(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()