"""Make an anonymous HTML review form and a separate private scoring key."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

from ..cohort import sample_by_subreddit
from ..jsonl import read_jsonl
from ..judges.inputs import add_input_args, load_inputs, output_path, positive_int
from ..poster import METHODS, SLOTS

TEMPLATE = Path(__file__).with_name("template.html")


def build_study(posts, replies, readers, rng):
    public = {"readers": readers, "items": []}
    private = {}
    for i, post in enumerate(posts, start=1):
        pid = post["post_id"]
        item_id = f"P{i:03d}"
        methods = rng.sample(METHODS, len(METHODS))
        orders = {name: rng.sample(range(len(methods)), len(methods)) for name in readers}
        public["items"].append(dict(id=item_id, subreddit=post["subreddit"], post=post["post"],
                                    replies=[replies[m][pid] for m in methods], order=orders))
        private[item_id] = dict(post_id=pid, subreddit=post["subreddit"], slots={
            name: dict(zip(SLOTS.upper(), (methods[index] for index in order), strict=True))
            for name, order in orders.items()
        })
    identity = sha256(json.dumps(public, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    public["id"] = identity
    return public, dict(study_id=identity, items=private)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_args(parser)
    parser.add_argument("--readers", nargs=3, required=True)
    parser.add_argument("--sample", type=Path, help="Optional exact blind-review post list in JSONL")
    parser.add_argument("--size", type=positive_int, default=120)
    parser.add_argument("--seed", type=int, default=496731)
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.readers)) != len(args.readers):
        parser.error("Reviewer names must be distinct")
    if args.html.resolve() == args.key.resolve() or args.html.exists() or args.key.exists():
        parser.error("Use two new, distinct paths for the HTML form and private key")
    posts, replies = load_inputs(args.posts, args.reply)
    if args.sample:
        indexed = {row["post_id"]: row for row in posts}
        ids = [row["post_id"] for row in read_jsonl(args.sample)]
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= indexed.keys():
            raise ValueError("The supplied blind sample needs unique IDs from the test posts")
        sample = [indexed[pid] for pid in ids]
    else:
        sample = sample_by_subreddit(posts, posts, args.size, args.seed)
    public, private = build_study(sample, replies, args.readers, random.Random(args.seed))
    html = TEMPLATE.read_text(encoding="utf-8")
    payload = json.dumps(public, ensure_ascii=False).replace("<", r"\u003c")
    with output_path(args.key).open("x", encoding="utf-8") as f:
        json.dump(private, f, ensure_ascii=False, indent=2)
        f.write("\n")
    with output_path(args.html).open("x", encoding="utf-8") as f:
        f.write(html.replace("__STUDY_DATA__", payload))


if __name__ == "__main__":
    main()
