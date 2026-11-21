"""Build Reddit prompts and adapt preference records for DPO.

Generation records contain post_id, subreddit, and post. Preference records
also contain chosen and rejected strings. Other fields remain as metadata.
"""

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = (
    "Write a helpful, relevant, specific, and clear Reddit comment. "
    "Return only the comment."
)


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def build_prompt_messages(subreddit: str, post: str) -> list[dict[str, str]]:
    """Use only subreddit and post; human replies never enter the prompt."""
    subreddit = _text(subreddit, "subreddit")
    post = _text(post, "post")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Subreddit: r/{subreddit}\n\nPost:\n{post}"},
    ]


def to_dpo_example(record: Mapping[str, Any]) -> dict[str, Any]:
    """Convert raw chosen/rejected strings to TRL conversational completions."""
    post_id = _text(record.get("post_id"), "post_id")
    chosen = _text(record.get("chosen"), "chosen")
    rejected = _text(record.get("rejected"), "rejected")
    if chosen == rejected:
        raise ValueError("chosen and rejected must differ")
    return {
        **record,
        "post_id": post_id,
        "prompt": build_prompt_messages(record.get("subreddit"), record.get("post")),
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
    }


def encode_prompt(record, tokenizer, max_tokens, max_post_tokens=None):
    """Keep the instruction/subreddit and shorten only the post when needed."""
    subreddit, post = record["subreddit"], record["post"]

    def encode(text):
        return tokenizer.apply_chat_template(
            build_prompt_messages(subreddit, text), tokenize=True,
            add_generation_prompt=True, enable_thinking=False, return_dict=False,
        )

    post_truncated = False
    if max_post_tokens is not None:
        post_tokens = tokenizer.encode(post, add_special_tokens=False)
        if len(post_tokens) > max_post_tokens:
            post = tokenizer.decode(post_tokens[:max_post_tokens], skip_special_tokens=False)
            post_truncated = True
    tokens = encode(post)
    if len(tokens) <= max_tokens:
        return tokens, post_truncated
    post_tokens = tokenizer.encode(post, add_special_tokens=False)
    overhead = len(encode("x"))
    budget = min(len(post_tokens), max_tokens - overhead - 8)
    while budget > 0:
        shortened = tokenizer.decode(post_tokens[:budget], skip_special_tokens=False)
        tokens = encode(shortened)
        if len(tokens) <= max_tokens:
            return tokens, True
        budget -= len(tokens) - max_tokens + 1
    raise ValueError("max_prompt_tokens is too small for the instruction and subreddit")


def _iter_shp(files, revision):
    for filename in files:
        with Path(filename).open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                label = row["labels"]
                if label not in (0, 1):
                    raise ValueError(f"Invalid SHP label: {label}")
                chosen, rejected = ("A", "B") if label == 1 else ("B", "A")
                yield {
                    "pair_id": f"{row['post_id']}:{row['c_root_id_A']}:{row['c_root_id_B']}",
                    "post_id": row["post_id"],
                    "subreddit": row["domain"].rsplit("_", 1)[0],
                    "post": (row["history"] or "").strip(),
                    "chosen": (row[f"human_ref_{chosen}"] or "").strip(),
                    "rejected": (row[f"human_ref_{rejected}"] or "").strip(),
                    "score_ratio": float(row["score_ratio"]),
                }


def _valid_pair(row):
    deleted = {"", "[deleted]", "[removed]"}
    return (row["post"].lower() not in deleted and row["chosen"].lower() not in deleted
            and row["rejected"].lower() not in deleted and row["chosen"] != row["rejected"])


def _prepare_batch(batch, tokenizer, max_prompt_tokens, max_completion_tokens,
                   max_post_tokens=None, max_total_tokens=None):
    fields = ["pair_id", "post_id", "subreddit", "prompt", "chosen", "rejected", "score_ratio",
              "chosen_tokens", "rejected_tokens", "sequence_tokens", "prompt_truncated"]
    result = {key: [] for key in fields}
    chosen_ids = tokenizer(batch["chosen"], add_special_tokens=False)["input_ids"]
    rejected_ids = tokenizer(batch["rejected"], add_special_tokens=False)["input_ids"]
    prompts = {}
    for index in range(len(batch["post_id"])):
        chosen_length, rejected_length = len(chosen_ids[index]), len(rejected_ids[index])
        if max(chosen_length, rejected_length) + 1 > max_completion_tokens:
            continue
        row = {key: values[index] for key, values in batch.items()}
        key = (row["subreddit"], row["post"])
        if key not in prompts:
            ids, truncated = encode_prompt(row, tokenizer, max_prompt_tokens, max_post_tokens)
            prompts[key] = (tokenizer.decode(ids, skip_special_tokens=False), len(ids), truncated)
        prompt, prompt_length, truncated = prompts[key]
        prepared = {
            "pair_id": row["pair_id"], "post_id": row["post_id"], "subreddit": row["subreddit"],
            "prompt": prompt, "chosen": row["chosen"] + tokenizer.eos_token,
            "rejected": row["rejected"] + tokenizer.eos_token, "score_ratio": row["score_ratio"],
            "chosen_tokens": chosen_length, "rejected_tokens": rejected_length,
            "sequence_tokens": prompt_length + max(chosen_length, rejected_length) + 1,
            "prompt_truncated": truncated or row.get("prompt_truncated", False),
        }
        for field in fields:
            result[field].append(prepared[field])
    if max_total_tokens is not None and result["prompt"]:
        def sequence_lengths(field):
            inputs = [prompt + reply for prompt, reply in zip(result["prompt"], result[field])]
            return tokenizer(inputs, add_special_tokens=False, return_length=True)["length"]

        lengths = [max(a, b) for a, b in zip(sequence_lengths("chosen"), sequence_lengths("rejected"))]
        result["sequence_tokens"] = lengths
        keep = [i for i, length in enumerate(lengths) if length <= max_total_tokens]
        result = {field: [values[i] for i in keep] for field, values in result.items()}
    return result


def _load_shp_rows(config, split):
    from datasets import Dataset

    root = Path(config["dataset_path"])
    cache_dir = str(Path(config["data_root"]) / "cache/huggingface/datasets")
    dataset_format = config.get("dataset_format", "raw_shp")
    if dataset_format == "parquet":
        name = {"train": "train_pool", "validation": "val", "test": "test"}[split]
        return Dataset.from_parquet(str(root / f"{name}.parquet"), cache_dir=cache_dir).rename_column("prompt", "post")
    if dataset_format != "raw_shp":
        raise ValueError(f"Unsupported dataset format: {dataset_format}")
    manifest = json.loads((root / "download_manifest.json").read_text())
    if manifest["revision"] != config["dataset_revision"]:
        raise ValueError("Downloaded SHP revision differs from the experiment config")
    files = sorted(str(path) for path in root.glob(f"*/{split}.json"))
    if len(files) != 18:
        raise ValueError(f"Expected 18 subreddit files for {split}, found {len(files)}")
    return Dataset.from_generator(
        _iter_shp, gen_kwargs={"files": files, "revision": config["dataset_revision"]},
        cache_dir=cache_dir,
    )


def _sample(dataset, max_samples, seed):
    if max_samples is None:
        return dataset
    if max_samples <= 0:
        raise ValueError("max_samples must be positive")
    return dataset.shuffle(seed=seed).select(range(min(max_samples, len(dataset))))


def load_shp_dataset(config, tokenizer, split, max_samples=None):
    """Read local preferences and keep both replies intact within the token budget."""
    dataset = _load_shp_rows(config, split)
    summary = {"raw_pairs": len(dataset)}
    prepared_pool = config.get("dataset_format") == "parquet"
    if not prepared_pool:
        dataset = _sample(dataset, max_samples, config["seed"])
    input_count = len(dataset)
    dataset = dataset.filter(_valid_pair, desc=f"Checking {split} preference pairs")
    summary["invalid_pairs"] = input_count - len(dataset)
    valid_count = len(dataset)
    limits = {"max_prompt_tokens": config["max_prompt_tokens"],
              "max_completion_tokens": config["max_completion_tokens"],
              "max_post_tokens": config.get("max_post_tokens"),
              "max_total_tokens": config.get("max_total_tokens", {}).get(split)}
    # Invalidate old schemas even when datasets serializes this module by reference.
    cache_key = [dataset._fingerprint, config["model_revision"], limits]
    prepared_fingerprint = hashlib.sha256(
        Path(__file__).read_bytes() + json.dumps(cache_key).encode()
    ).hexdigest()[:32]  # Leave room for datasets' multiprocessing shard suffix.
    dataset = dataset.map(
        _prepare_batch, batched=True, batch_size=128, remove_columns=dataset.column_names,
        fn_kwargs={"tokenizer": tokenizer, **limits},
        desc=f"Preparing bounded {split} prompts and complete replies",
        num_proc=config["training"]["dataset_num_proc"],
        new_fingerprint=prepared_fingerprint,
    )
    summary["long_completion_pairs"] = valid_count - len(dataset)
    if prepared_pool:
        summary["eligible_pairs"] = len(dataset)
        dataset = _sample(dataset, max_samples, config["seed"])
    if not len(dataset):
        raise ValueError(f"No usable preference pairs remain in {split}")
    summary.update({"selected_pairs": len(dataset) if prepared_pool else input_count,
                    "usable_pairs": len(dataset),
                    "prompt_truncated_pairs": sum(dataset["prompt_truncated"]),
                    "fingerprint": dataset._fingerprint})
    return dataset, summary
