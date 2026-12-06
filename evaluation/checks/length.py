"""Recompute overall Gemma scores, paired gaps, and reply length checks."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from .bootstrap import interval
from ..jsonl import read_jsonl
from ..judges.inputs import positive_int
from ..poster import DIMENSIONS, LABELS, METHODS, RUBRIC, SLOTS, TEST_POSTS, judge_rows, task_index

PAIRS = (("reconstructed", "qwen"), ("length", "qwen"),
         ("length", "reconstructed"), ("length", "old50k"))


def measure_tokens(path, model_path, post_ids):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    prefix = RUBRIC.read_text(encoding="utf-8").strip() + "\n\n"
    replies = {}
    for task in read_jsonl(path):
        if task["order"] == "forward":
            context = json.loads(task["prompt"].removeprefix(prefix))
            replies[task["post_id"]] = dict(zip(task["displayed"], (context["replies"][s] for s in SLOTS), strict=True))
    if replies.keys() != set(post_ids):
        raise ValueError("A forward task is required for each post to measure lengths")
    lengths = {}
    for method in METHODS:
        texts = [replies[pid][method] for pid in post_ids]
        counts = tokenizer(texts, add_special_tokens=False, return_length=True)["length"]
        lengths[method] = dict(zip(post_ids, counts, strict=True))
    return lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--posts", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, nargs="+", required=True)
    lengths = parser.add_mutually_exclusive_group()
    lengths.add_argument("--lengths", type=Path, help="Archived Qwen token counts by method and post")
    lengths.add_argument("--tokenizer", type=Path, help="Local Qwen tokenizer for computing reply lengths")
    parser.add_argument("--test-posts", type=positive_int, default=TEST_POSTS)
    args = parser.parse_args()

    import numpy as np

    tasks, ids = task_index(args.tasks, args.test_posts)
    posts = read_jsonl(args.posts)
    pids = [p["post_id"] for p in posts]
    if len(pids) != len(ids) or set(pids) != ids:
        raise ValueError("Test posts and judge tasks must cover the same unique IDs")
    subs = np.array([p["subreddit"] for p in posts])
    counts = defaultdict(lambda: np.zeros(len(DIMENSIONS), dtype=int))
    for row in judge_rows(args.judgments, tasks):
        for slot, method in zip(SLOTS, row["displayed"], strict=True):
            counts[row["post_id"], method] += [row["result"][slot][d] for d in DIMENSIONS]
    dimensions = {m: np.array([counts[pid, m] for pid in pids]) / len(SLOTS) for m in METHODS}
    scores = {m: v.mean(axis=1) for m, v in dimensions.items()}
    mode = {
        LABELS[m]: {
            **{d: v[:, i].mean() for i, d in enumerate(DIMENSIONS)},
            "overall": scores[m].mean(),
            "ci95": interval(scores[m], subs),
            "dimension_ci95": {d: interval(v[:, i], subs) for i, d in enumerate(DIMENSIONS)},
        }
        for m, v in dimensions.items()
    }
    tokens = None
    if args.lengths:
        tokens = json.loads(args.lengths.read_text(encoding="utf-8"))
    elif args.tokenizer:
        tokens = measure_tokens(args.tasks, args.tokenizer, pids)
    if tokens is not None:
        for method in METHODS:
            lengths = np.array([tokens[method][pid] for pid in pids])
            mode[LABELS[method]]["mean_reply_tokens"] = lengths.mean()
            mode[LABELS[method]]["median_reply_tokens"] = float(np.median(lengths))
    gaps = []
    for a, b in PAIRS:
        diff = scores[a] - scores[b]
        subsets = {"all": np.ones(len(posts), dtype=bool)}
        if tokens is not None:
            left, right = (np.array([tokens[m][pid] for pid in pids]) for m in (a, b))
            subsets["similar_length"] = abs(left - right) <= .15 * np.maximum(left, right)
            subsets["candidate_shorter"] = left < right
        for name, mask in subsets.items():
            n = int(mask.sum())
            gaps.append(dict(candidate=LABELS[a], reference=LABELS[b], subset=name, posts=n,
                             gap=diff[mask].mean() if n else None, ci95=interval(diff[mask], subs[mask]) if n else None))
    print(json.dumps({"scores": mode, "comparisons": gaps}, indent=2))


if __name__ == "__main__":
    main()
