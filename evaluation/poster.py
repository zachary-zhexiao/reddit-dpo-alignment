"""Recompute the final poster tables from archived evaluation records."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path

from .jsonl import read_jsonl

METHODS = ("qwen", "old50k", "reconstructed", "vote", "length")
SHOWN = ("qwen", "old50k", "reconstructed", "length")
LABELS = dict(zip(METHODS, (
    "Qwen3.5-2B",
    "Original 50K data + Vanilla DPO",
    "New data + Vanilla DPO",
    "New data + Score-Ratio-Weighted DPO",
    "New data + Length-Balanced DPO (ours)",
), strict=True))
DIMENSIONS = ("relevance", "reliability", "usefulness")
JUDGES = {
    "gemma": "Gemma 4 31B",
    "qwen": "Qwen3.8-27B",
    "mistral": "Mistral Small 3.2 24B",
    "glm": "GLM-4.7-Flash",
    "nano": "Nemotron 3 Nano",
}
SLOTS = "abcde"
TEST_POSTS = 512
RUBRIC = Path(__file__).with_name("poster_rubric.txt")


def task_index(path, expected_posts=TEST_POSTS):
    """Check that each anonymous method appears exactly once in every slot."""
    tasks = read_jsonl(path)
    prefix = RUBRIC.read_text(encoding="utf-8").strip() + "\n\n"
    index = {}
    slots = defaultdict(Counter)
    for row in tasks:
        key = row["post_id"], row["order"]
        shown = row["displayed"]
        prompt = row["prompt"]
        checksum = sha256(prompt.encode()).hexdigest()
        if (key in index or sorted(shown) != sorted(METHODS)
                or not prompt.startswith(prefix) or checksum != row["sha256"]):
            raise ValueError(f"Invalid or duplicate prompt task {key}")
        index[key] = checksum, shown
        for slot, method in zip(SLOTS, shown, strict=True):
            slots[key[0], method][slot] += 1
    ids = {pid for pid, _ in index}
    expected_slots = Counter(SLOTS)
    if (len(ids) != expected_posts or len(index) != expected_posts * len(SLOTS)
            or any(slots[pid, m] != expected_slots for pid in ids for m in METHODS)):
        raise ValueError(f"Expected {expected_posts} test posts and a full five-position rotation")
    return index, ids


def judge_rows(paths, tasks):
    """Yield score records after checking their task identity and ratings."""
    seen = set()
    for path in paths:
        for row in read_jsonl(path):
            key = row["post_id"], row["order"]
            if key in seen or tasks.get(key) != (row["sha256"], row["displayed"]):
                raise ValueError(f"{path} has a duplicate judgment or mismatched task {key}")
            seen.add(key)
            result = row["result"]
            if set(result) != set(SLOTS):
                raise ValueError(f"{path} has incomplete ratings for {key}")
            for slot in SLOTS:
                for dimension in DIMENSIONS:
                    score = result[slot][dimension]
                    if type(score) is not int or not 1 <= score <= 5:
                        raise ValueError(f"{path} has an invalid {dimension} score for {key}")
            yield row
    if seen != tasks.keys():
        raise ValueError(f"Missing {len(tasks.keys() - seen)} judgments in {paths}")


def judge_table(paths, tasks):
    sums = {m: Counter() for m in METHODS}
    for row in judge_rows(paths, tasks):
        for slot, method in zip(SLOTS, row["displayed"], strict=True):
            for dimension in DIMENSIONS:
                sums[method][dimension] += row["result"][slot][dimension]
    n = len(tasks)
    return {
        LABELS[m]: {
            **{d: sums[m][d] / n for d in DIMENSIONS},
            "overall": sum(sums[m].values()) / (n * len(DIMENSIONS)),
        }
        for m in METHODS
    }


def reward_table(path, supplement, test_ids):
    scores = defaultdict(dict)

    def add(pid, method, score):
        if pid not in test_ids or method not in METHODS or method in scores[pid] or not math.isfinite(score):
            raise ValueError(f"Invalid or duplicate reward for {pid}, {method}")
        scores[pid][method] = score

    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["method"] in METHODS:
                add(row["post_id"], row["method"], float(row["score"]))
    if supplement is not None:
        extra = json.loads(supplement.read_text(encoding="utf-8"))
        for method, record in extra["scores"].items():
            add(extra["post_id"], method, float(record["reward"]))
    if scores.keys() != test_ids or any(post.keys() != set(METHODS) for post in scores.values()):
        raise ValueError("Expected all five reward scores per test post")
    comparisons = len(test_ids) * (len(METHODS) - 1)
    half_wins = Counter()
    for by_method in scores.values():
        for left, right in permutations(METHODS, 2):
            a, b = by_method[left], by_method[right]
            half_wins[left] += 2 * (a > b) + (a == b)
    return {LABELS[m]: {"comparisons": comparisons, "win_rate": half_wins[m] / (2 * comparisons)}
            for m in METHODS}


def blind_table(key_path, ballots, test_ids):
    key = json.loads(key_path.read_text(encoding="utf-8"))
    items = key["items"]
    sample = {item["post_id"] for item in items.values()}
    if not items or len(sample) != len(items) or not sample <= test_ids:
        raise ValueError("Expected unique blind-review posts from the test split")
    coverage = {}
    counts = {m: {} for m in METHODS}
    for path in ballots:
        ballot = json.loads(path.read_text(encoding="utf-8"))
        reviewer = ballot["reviewer"]
        if ballot["study_id"] != key["study_id"] or reviewer in coverage:
            raise ValueError(f"Duplicate reviewer or wrong study in {path}")
        seen = set()
        votes = Counter()
        for row in ballot["annotations"]:
            item_id = row["item_id"]
            slots = row["selected_slots"]
            if item_id in seen or item_id not in items or len(slots) != len(set(slots)):
                raise ValueError(f"Invalid annotation in {path}: {item_id}")
            seen.add(item_id)
            mapping = items[item_id]["slots"][reviewer]
            if sorted(mapping.values()) != sorted(METHODS):
                raise ValueError(f"Invalid blind mapping for {reviewer}, {item_id}")
            votes.update(mapping[slot] for slot in slots)
        coverage[reviewer] = len(seen)
        for m in METHODS:
            counts[m][reviewer] = votes[m]
    return {"reviews": sum(coverage.values()), "coverage": coverage,
            "selections": {LABELS[m]: {**counts[m], "total": sum(counts[m].values())} for m in METHODS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--test-posts", type=int, default=TEST_POSTS, help="Size of the evaluation cohort")
    for name, label in JUDGES.items():
        parser.add_argument(f"--{name}", type=Path, nargs="+", help=f"{label} judgments")
    parser.add_argument("--reward", type=Path, help="NVIDIA per-post score TSV")
    parser.add_argument("--reward-supplement", type=Path, help="Optional scores for the omitted long post in the historical run")
    parser.add_argument("--blind-key", type=Path)
    parser.add_argument("--ballots", type=Path, nargs=3)
    args = parser.parse_args()
    judge_paths = {label: getattr(args, key) for key, label in JUDGES.items() if getattr(args, key)}
    if args.test_posts < 1 or not (judge_paths or args.reward or args.ballots):
        parser.error("Provide a positive test-post count and at least one set of scores or ballots")
    if bool(args.blind_key) != bool(args.ballots) or (args.reward_supplement and not args.reward):
        parser.error("Supply the blind key with ballots, and any reward supplement with the main reward TSV")
    tasks, ids = task_index(args.tasks, args.test_posts)
    result = {"test_posts": len(ids), "methods_shown": [LABELS[m] for m in SHOWN]}
    if judge_paths:
        result["judges"] = {label: judge_table(paths, tasks) for label, paths in judge_paths.items()}
    if args.reward:
        result["nvidia_reward"] = reward_table(args.reward, args.reward_supplement, ids)
    if args.ballots:
        result["blind_review"] = blind_table(args.blind_key, args.ballots, ids)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
