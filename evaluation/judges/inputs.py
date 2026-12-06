"""Align saved model replies with their original test posts."""

import argparse
from pathlib import Path

from evaluation.jsonl import read_jsonl
from evaluation.poster import METHODS


def add_input_args(parser):
    parser.add_argument("--posts", type=Path, required=True, help="JSONL with post_id, subreddit, and post")
    parser.add_argument("--reply", action="append", required=True, metavar="METHOD=FILE",
                        help="One generated-response JSONL for each of " + ", ".join(METHODS))


def load_inputs(posts_path, reply_args):
    posts = read_jsonl(posts_path)
    ids = {row["post_id"] for row in posts}
    if not ids or len(ids) != len(posts):
        raise ValueError("The test posts must have unique IDs")
    by_method = {}
    for config in reply_args:
        method, sep, path = config.partition("=")
        if not sep or not path or method not in METHODS or method in by_method:
            raise ValueError(f"Invalid or duplicate --reply {config}")
        rows = read_jsonl(path)
        indexed = {row["post_id"]: row["response"] for row in rows}
        if len(indexed) != len(rows) or indexed.keys() != ids:
            raise ValueError(f"{path} must contain one reply for each test post")
        if any(not isinstance(reply, str) for reply in indexed.values()):
            raise ValueError(f"{path} contains a non-text reply")
        by_method[method] = indexed
    if by_method.keys() != set(METHODS):
        raise ValueError("Supply one --reply file for each of " + ", ".join(METHODS))
    return posts, by_method


def output_path(value):
    """Create the parent directory for a derived artifact."""
    filename = Path(value)
    filename.parent.mkdir(parents=True, exist_ok=True)
    return filename


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number
