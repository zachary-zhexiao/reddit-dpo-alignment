"""Prepare, score, or summarize the two-order Gemma controls."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from evaluation.judges.inputs import output_path, positive_int
from evaluation.judges.listwise import RATING, score, validate_rating
from evaluation.checks.bootstrap import interval
from evaluation.jsonl import read_jsonl, response_index
from evaluation.poster import DIMENSIONS

RUBRIC = Path(__file__).with_name("pairwise_rubric.txt")
NAME = "gemma-4-31B-it"
PROFILE = {"thinking": True, "budget": 6144, "stream": False}
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["a", "b", "verdict", "reason"],
    "properties": {
        "a": RATING, "b": RATING, "verdict": {"enum": ["A", "B", "tie"]}, "reason": {"type": "string"},
    },
}


def validate(result):
    if not isinstance(result, dict) or set(result) != set(SCHEMA["required"]) or result["verdict"] not in ("A", "B", "tie"):
        raise ValueError("Incomplete pairwise verdict")
    if not isinstance(result["reason"], str) or not result["reason"].strip():
        raise ValueError("Missing pairwise verdict explanation")
    validate_rating(result["a"])
    validate_rating(result["b"])
    return result


def prepare(args):
    rubric = RUBRIC.read_text(encoding="utf-8").strip()
    posts = read_jsonl(args.posts)
    a, b = response_index(args.left), response_index(args.right)
    ids = {p["post_id"] for p in posts}
    if not ids or len(posts) != len(ids) or not (ids == a.keys() == b.keys()):
        raise ValueError("Both checkpoints need one reply for every fixed test post")
    if args.orders[0] == args.orders[1]:
        raise ValueError("The two order names must be different")
    with output_path(args.output).open("x", encoding="utf-8") as f:
        for i, post in enumerate(posts):
            pid = post["post_id"]
            replies = {"left": a[pid]["response"], "right": b[pid]["response"]}
            for order, displayed in zip(args.orders, (["left", "right"], ["right", "left"]), strict=True):
                ctx = dict(subreddit=post["subreddit"], post=post["post"],
                           response_a=replies[displayed[0]], response_b=replies[displayed[1]])
                prompt = rubric + "\n\n" + json.dumps(ctx, indent=2, ensure_ascii=False).replace("<", r"\u003c")
                row = dict(post_id=pid, subreddit=post["subreddit"], order=order, displayed=displayed,
                           prompt=prompt, sha256=sha256(prompt.encode()).hexdigest(), shard=i % args.shards)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(tasks, judgments):
    expected = {}
    subreddits = {}
    placements = defaultdict(list)
    for t in tasks:
        key = t["post_id"], t["order"]
        if key in expected or sha256(t["prompt"].encode()).hexdigest() != t["sha256"]:
            raise ValueError(f"Invalid task {key}")
        expected[key] = t
        subreddits[key[0]] = t["subreddit"]
        placements[key[0]].append(t["displayed"])
    both = [["left", "right"], ["right", "left"]]
    if not expected or any(sorted(x) != both for x in placements.values()):
        raise ValueError("Each post needs both display orders")
    seen = set()
    votes = defaultdict(list)
    ratings = {m: Counter() for m in ("left", "right")}
    counts_by_order = defaultdict(Counter)
    for row in judgments:
        key = row["post_id"], row["order"]
        if key in seen or key not in expected:
            raise ValueError(f"Unexpected judgment {key}")
        task = expected[key]
        if (row.get("sha256", row.get("prompt_sha256")) != task["sha256"]
                or row.get("displayed", task["displayed"]) != task["displayed"]):
            raise ValueError(f"Mismatched judgment {key}")
        seen.add(key)
        result = validate(row["result"])
        order = dict(zip("AB", task["displayed"], strict=True))
        choice = order.get(result["verdict"], "tie")
        counts_by_order[key[1]][choice] += 1
        votes[key[0]].append(.5 if choice == "tie" else float(choice == "left"))
        for slot, method in order.items():
            ratings[method].update({d: result[slot.lower()][d] for d in DIMENSIONS})
    if seen != expected.keys():
        raise ValueError(f"Missing {len(expected.keys() - seen)} judgments")
    shares = [sum(votes[pid]) / 2 for pid in subreddits]
    total = sum(shares)
    n = len(shares)
    return dict(posts=n, judgments=len(seen), counts_by_order=counts_by_order,
                votes={"left": total, "right": n - total},
                vote_share={"left": total / n, "right": 1 - total / n},
                left_share_ci95=interval(shares, list(subreddits.values())),
                scores={m: {**{d: v[d] / len(seen) for d in DIMENSIONS},
                            "overall": sum(v.values()) / (len(seen) * len(DIMENSIONS))}
                        for m, v in ratings.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    prep = commands.add_parser("prepare")
    for flag in ("posts", "left", "right", "output"):
        prep.add_argument(f"--{flag}", type=Path, required=True)
    prep.add_argument("--orders", nargs=2, default=("AB", "BA"), metavar=("LEFT_FIRST", "RIGHT_FIRST"))
    prep.add_argument("--shards", type=positive_int, default=2)
    scoring = commands.add_parser("score")
    scoring.add_argument("--tasks", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True)
    scoring.add_argument("--port", type=int, default=8870)
    scoring.add_argument("--shard", type=int)
    scoring.add_argument("--workers", type=positive_int, default=40)
    summary = commands.add_parser("summarize")
    summary.add_argument("--tasks", type=Path, required=True)
    summary.add_argument("--judgments", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args)
    elif args.mode == "score":
        score(args, NAME, PROFILE, schema=SCHEMA, validator=validate, schema_name="reddit_comparison")
    else:
        judgments = [row for path in args.judgments for row in read_jsonl(path)]
        print(json.dumps(summarize(read_jsonl(args.tasks), judgments), indent=2))


if __name__ == "__main__":
    main()
