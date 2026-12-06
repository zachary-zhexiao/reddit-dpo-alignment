"""Export the poster test cohort or sample new posts by subreddit."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from .jsonl import read_jsonl
from .judges.inputs import output_path, positive_int


def sample_by_subreddit(posts, reference, size, seed):
    counts = Counter(row["subreddit"] for row in reference)
    ids = {row["post_id"] for row in posts}
    if not counts or len(ids) != len(posts) or not 0 < size <= len(posts):
        raise ValueError("Expected unique eligible posts and a non-empty reference sample")
    allocation = {s: divmod(size * n, len(reference)) for s, n in counts.items()}
    quotas = {s: count for s, (count, _) in allocation.items()}
    remaining = size - sum(quotas.values())
    for sub in sorted(quotas, key=lambda s: (-allocation[s][1], s))[:remaining]:
        quotas[sub] += 1
    groups = defaultdict(list)
    for row in posts:
        groups[row["subreddit"]].append(row)
    rng = random.Random(seed)
    picked = []
    for sub, n in sorted(quotas.items()):
        eligible = sorted(groups[sub], key=lambda x: x["post_id"])
        if n > len(eligible):
            raise ValueError(f"{sub} has {len(eligible)} eligible posts but a quota of {n}")
        picked.extend(rng.sample(eligible, n))
    rng.shuffle(picked)
    return picked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--training-posts", type=Path, help="JSONL with one row per training post")
    mode.add_argument("--post-ids", type=Path, help="Replay a fixed cohort from one post ID per line")
    parser.add_argument("--test-pool", type=Path, required=True, help="Prepared test_posts.parquet")
    parser.add_argument("--exclude", type=Path, nargs="*", default=[], help="Earlier test cohorts, in JSONL")
    parser.add_argument("--size", type=positive_int, default=512)
    parser.add_argument("--seed", type=int, default=70231)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import pyarrow.parquet as pq

    pool = pq.read_table(args.test_pool, columns=["post_id", "subreddit", "prompt"]).to_pylist()
    if args.post_ids:
        if args.exclude:
            parser.error("--exclude applies only to sampling with --training-posts")
        ids = args.post_ids.read_text(encoding="utf-8").split()
        by_id = {row["post_id"]: row for row in pool}
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= by_id.keys():
            raise ValueError("The fixed cohort needs unique post IDs from the prepared test pool")
        picked = [by_id[pid] for pid in ids]
    else:
        train = read_jsonl(args.training_posts)
        train_ids = {row["post_id"] for row in train}
        if len(train) != len(train_ids):
            raise ValueError("Training posts must be unique")
        excluded = train_ids | {row["post_id"] for path in args.exclude for row in read_jsonl(path)}
        eligible = [row for row in pool if row["post_id"] not in excluded]
        picked = sample_by_subreddit(eligible, train, args.size, args.seed)
    with output_path(args.output).open("x", encoding="utf-8") as f:
        for row in picked:
            out = dict(post_id=row["post_id"], subreddit=row["subreddit"], post=row["prompt"])
            f.write(json.dumps(out, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
