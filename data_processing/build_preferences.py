"""Build the paper's 2,048 reward-guided SHP preference pairs."""

import argparse
from collections import Counter
import math
from pathlib import Path
import random
import re

from evaluation.cohort import sample_by_subreddit
from evaluation.jsonl import read_jsonl, write_jsonl
from training.data import encode_prompt

TRAIN_SIZE = 2048
TRAIN_SEED = 491
VALIDATION_SIZE = 96
VALIDATION_SEED = 8751
GENERATION_SEED = 42
MIN_REWARD_GAP = 0.5

BLOCKED = re.compile(
    r"\b(weapon|firearm|shooting|explosive|bomb|attack plan|hacking|malware|exploit|virus|"
    r"pathogen|bioweapon|suicid\w*|overdose|kill|methamphetamine)\b", re.I,
)
BAD_REFERENCE = re.compile(r"https?://|\b(edit:|deleted|removed)\b", re.I)
BAD_GENERATION = re.compile(
    r"<\||</?think>|\b(?:community comment|provided (?:comment|source)|"
    r"supplied (?:text|reference)|as an ai)\b", re.I,
)
GROUNDED_PROMPT = (
    "Write a standalone top-level Reddit reply to the author. "
    "Use the supplied community comment as a source of useful ideas. "
    "Check whether those ideas actually address the post. Keep accurate specifics, "
    "acknowledge uncertainty and leave out unsupported claims. "
    "Do not invent firsthand experience or refer to the source. "
    "Use the natural voice of a reader on this subreddit. Return only the reply."
)


def require_new_files(*paths):
    for path in paths:
        if path.exists():
            raise FileExistsError(path)


def eligible_pair(row):
    texts = [row["prompt"], row["chosen"], row["rejected"]]
    return (
        row["score_ratio"] >= 2
        and row["score_chosen"] >= 10
        and 36 <= row["len_chosen"] <= 300
        and 18 <= row["len_rejected"] <= 360
        and row["len_prompt"] <= 650
        and not row["prompt_truncated"]
        and not BLOCKED.search(" ".join(texts))
        and not any("<|im_" in text for text in texts)
        and not BAD_REFERENCE.search(row["chosen"])
    )


def sample(input_dir, work_dir, include_human_control):
    import pyarrow as pa
    import pyarrow.parquet as pq

    candidates_path = work_dir / "train_candidates.jsonl"
    validation_path = work_dir / "val.parquet"
    require_new_files(candidates_path, validation_path)
    control = work_dir / "human_control"
    if include_human_control:
        require_new_files(control / "train_pool.parquet", control / "val.parquet")

    train = pq.read_table(input_dir / "train_pool.parquet").to_pylist()
    validation = pq.read_table(input_dir / "val.parquet").to_pylist()
    test_ids = set(pq.read_table(input_dir / "test_posts.parquet", columns=["post_id"])["post_id"].to_pylist())
    train_ids = {row["post_id"] for row in train}
    validation_ids = {row["post_id"] for row in validation}
    if train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids:
        raise ValueError("Train, validation, and test must have disjoint post IDs")

    eligible = list(filter(eligible_pair, train))
    random.Random(TRAIN_SEED).shuffle(eligible)
    unique_train = list({row["post_id"]: row for row in eligible}.values())
    candidates = sample_by_subreddit(unique_train, unique_train, TRAIN_SIZE, TRAIN_SEED)
    unique_validation = list({row["post_id"]: row for row in validation}.values())
    val_posts = sample_by_subreddit(unique_validation, unique_validation, VALIDATION_SIZE, VALIDATION_SEED)
    val_ids = {row["post_id"] for row in val_posts}
    write_jsonl(candidates_path, candidates)
    validation_table = pa.Table.from_pylist([row for row in validation if row["post_id"] in val_ids])
    pq.write_table(validation_table, validation_path)
    if include_human_control:
        control.mkdir(exist_ok=True)
        pq.write_table(pa.Table.from_pylist(candidates), control / "train_pool.parquet")
        pq.write_table(validation_table, control / "val.parquet")
    print(f"{len(eligible):,} eligible pairs, {len(unique_train):,} eligible posts, "
          f"{len(candidates):,} sampled training posts, {len(val_ids)} validation posts")


def candidate_tokens(row, tokenizer, kind):
    if kind == "student":
        post = {"subreddit": row["subreddit"], "post": row["prompt"]}
        return encode_prompt(post, tokenizer, max_tokens=818, max_post_tokens=768)[0]
    messages = [
        {"role": "system", "content": GROUNDED_PROMPT},
        {"role": "user", "content": f"Subreddit: r/{row['subreddit']}\nPost:\n{row['prompt']}"
                                     f"\nCommunity comment:\n{row['chosen']}"},
    ]
    return tokenizer.apply_chat_template(
        messages, enable_thinking=False, tokenize=True, add_generation_prompt=True, return_dict=False,
    )


def generate(rows, work_dir, checkpoint):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    require_new_files(work_dir / "student.jsonl", work_dir / "grounded.jsonl")
    model = str(checkpoint.resolve(strict=True))
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    engine = LLM(
        model=model, language_model_only=True, dtype="bfloat16", seed=GENERATION_SEED,
        max_model_len=4096, gpu_memory_utilization=0.77, max_num_seqs=96,
        max_num_batched_tokens=8192, enable_prefix_caching=True,
    )
    for kind, temperature, top_p in (("student", 1.0, 1.0), ("grounded", 0.65, 0.9)):
        inputs = [{"prompt_token_ids": candidate_tokens(row, tokenizer, kind)} for row in rows]
        sampling = SamplingParams(
            temperature=temperature, top_p=top_p, top_k=20, max_tokens=512, seed=GENERATION_SEED,
        )
        results = engine.generate(inputs, sampling, use_tqdm=False)
        records = []
        for row, result in zip(rows, results, strict=True):
            response = result.outputs[0]
            records.append({"post_id": row["post_id"], "text": response.text.strip(),
                            "finish": response.finish_reason, "n": len(response.token_ids)})
        write_jsonl(work_dir / f"{kind}.jsonl", records)
        print(f"Generated {len(records):,} {kind} candidates")


def candidate_replies(row, student, grounded):
    replies = {"human": row["chosen"], "reddit_low": row["rejected"]}
    for source, candidate in (("student", student), ("grounded", grounded)):
        text = candidate["text"]
        if candidate["finish"] == "stop" and text and not BAD_GENERATION.search(text):
            replies[source] = text
    return replies


def score_candidates(rows, replies, checkpoint):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16,
    ).to("cuda").eval()
    model.config.pad_token_id = tokenizer.pad_token_id

    jobs = []
    for index, (row, options) in enumerate(zip(rows, replies, strict=True)):
        for source, text in options.items():
            messages = [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": text}]
            ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False)
            jobs.append((index, source, ids))
    jobs.sort(key=lambda job: len(job[2]))

    scores = [{} for _ in rows]
    with torch.inference_mode():
        for start in range(0, len(jobs), 16):
            batch = jobs[start:start + 16]
            inputs = tokenizer.pad(
                [{"input_ids": ids, "attention_mask": [1] * len(ids)} for _, _, ids in batch],
                padding=True, return_tensors="pt",
            ).to("cuda")
            values = model(**inputs).logits.float().flatten().tolist()
            for (index, source, _), value in zip(batch, values, strict=True):
                scores[index][source] = value
    return scores


def aligned_records(path, rows):
    records = read_jsonl(path)
    if [row["post_id"] for row in records] != [row["post_id"] for row in rows]:
        raise ValueError(f"{path} must contain exactly the sampled posts in their original order")
    return records


def pick_pair(replies, scores):
    if scores.keys() != replies.keys() or not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("Every eligible candidate needs one finite reward")
    positives = [source for source in ("human", "student", "grounded") if source in replies]
    preferred = max(positives, key=scores.get)
    negatives = [source for source in ("student", "reddit_low")
                 if source in replies and replies[source] != replies[preferred]]
    other = min(negatives, key=scores.get) if negatives else "reddit_low"
    fallback = scores[preferred] - scores[other] < MIN_REWARD_GAP
    if fallback:
        preferred, other = "human", "reddit_low"
    return preferred, other, fallback


def select(rows, work_dir, checkpoint, saved_scores):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not (work_dir / "val.parquet").is_file():
        raise FileNotFoundError(work_dir / "val.parquet")
    train_path = work_dir / "train_pool.parquet"
    log_path = work_dir / "pair_selection.jsonl"
    require_new_files(train_path, log_path)

    students = aligned_records(work_dir / "student.jsonl", rows)
    grounded = aligned_records(work_dir / "grounded.jsonl", rows)
    replies = [candidate_replies(row, a, b) for row, a, b in zip(rows, students, grounded, strict=True)]
    if saved_scores is None:
        rewards = score_candidates(rows, replies, checkpoint)
    else:
        rewards = [row["reward"] for row in aligned_records(saved_scores, rows)]

    pairs, decisions = [], []
    for row, options, scores in zip(rows, replies, rewards, strict=True):
        preferred, other, fallback = pick_pair(options, scores)
        pairs.append(dict(row, chosen=options[preferred], rejected=options[other]))
        decisions.append(dict(post_id=row["post_id"], reward=scores, chosen_source=preferred,
                              rejected_source=other, fallback=fallback))

    pq.write_table(pa.Table.from_pylist(pairs), train_path)
    write_jsonl(log_path, decisions)
    print(f"Wrote {len(pairs):,} pairs to {train_path}")
    for field in ("chosen_source", "rejected_source"):
        print(f"{field}: {dict(Counter(row[field] for row in decisions))}")
    print(f"Original pairs retained by the reward-gap rule: {sum(row['fallback'] for row in decisions)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True, help="Directory for intermediate files and training data")
    commands = parser.add_subparsers(dest="command", required=True)
    sampling = commands.add_parser("sample", help="Filter and sample training and validation posts")
    sampling.add_argument("--shp-pool", type=Path, required=True, help="Output directory of the SHP cleaning notebook")
    sampling.add_argument("--include-human-control", action="store_true",
                          help="Also export a training dataset with the original human replies on the same posts")
    commands.add_parser("generate", help="Generate two Qwen candidates per training post").add_argument(
        "--qwen", type=Path, required=True, help="Local Qwen3.5-2B checkpoint",
    )
    selection = commands.add_parser("select", help="Score candidates and build the final preference pairs")
    scores = selection.add_mutually_exclusive_group(required=True)
    scores.add_argument("--skywork", type=Path, help="Local Skywork-Reward-V2-Llama-3.2-1B checkpoint")
    scores.add_argument("--scores", type=Path, help="Replay saved rewards from a pair-selection JSONL")
    args = parser.parse_args()

    if args.command == "sample":
        sample(args.shp_pool, args.work_dir, args.include_human_control)
        return

    rows = read_jsonl(args.work_dir / "train_candidates.jsonl")
    if len(rows) != TRAIN_SIZE or len({row["post_id"] for row in rows}) != TRAIN_SIZE:
        raise ValueError(f"Expected {TRAIN_SIZE:,} unique sampled training posts")
    if args.command == "generate":
        generate(rows, args.work_dir, args.qwen)
    else:
        select(rows, args.work_dir, args.skywork, args.scores)


if __name__ == "__main__":
    main()
