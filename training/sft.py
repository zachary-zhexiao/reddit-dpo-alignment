"""Train a LoRA adapter on one preferred Reddit reply per sampled post."""

import argparse
from collections import Counter, defaultdict
import json
import math
import os
import random

from .data import load_shp_dataset
from .model import build_policy_model, external_output_path, load_config, load_tokenizer


def select_posts(pool, count, min_ratio, seed):
    """Allocate posts proportionally by subreddit using largest remainders."""
    groups = defaultdict(lambda: defaultdict(list))
    fields = pool.select_columns(["subreddit", "post_id", "score_ratio"])
    for index, row in enumerate(fields):
        if row["score_ratio"] >= min_ratio:
            groups[row["subreddit"]][row["post_id"]].append(index)
    total = sum(map(len, groups.values()))
    if not 0 < count <= total:
        raise ValueError(f"Requested {count} distinct posts from {total} eligible posts")
    quotas = {sub: count * len(posts) // total for sub, posts in groups.items()}
    order = sorted(groups, key=lambda sub: (-(count * len(groups[sub]) % total), sub))
    for sub in order[:count - sum(quotas.values())]:
        quotas[sub] += 1
    rng = random.Random(seed)
    selected = []
    for sub, posts in sorted(groups.items()):
        for post in rng.sample(sorted(posts), quotas[sub]):
            selected.append(rng.choice(posts[post]))
    return pool.select(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--posts", type=int, default=10000)
    parser.add_argument("--min-score-ratio", type=float, default=2.0)
    parser.add_argument("--resume-from-checkpoint")
    args = parser.parse_args()
    config = load_config(args.config)
    from accelerate import PartialState
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer
    import torch

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    state = PartialState()
    set_seed(config["seed"])
    tokenizer = load_tokenizer(config)
    output = external_output_path(config, args.output_dir)
    settings = config["training"]
    with state.main_process_first():
        if state.is_main_process:
            if output.exists() and any(output.iterdir()) and not args.resume_from_checkpoint:
                raise FileExistsError(output)
            output.mkdir(parents=True, exist_ok=True)
        pool, _ = load_shp_dataset(config, tokenizer, "train")
        selected = select_posts(pool, args.posts, args.min_score_ratio, config["seed"])
        if state.is_main_process:
            metadata = selected.select_columns(["pair_id", "post_id", "subreddit", "score_ratio"])
            metadata.to_json(str(output / "selection.jsonl"), force_ascii=False)

        def encode(batch):
            prompts = tokenizer(batch["prompt"], add_special_tokens=False)["input_ids"]
            replies = tokenizer(batch["chosen"], add_special_tokens=False)["input_ids"]
            tokens = [p + r for p, r in zip(prompts, replies, strict=True)]
            if any(not r or r[-1] != tokenizer.eos_token_id for r in replies):
                raise ValueError("Each complete chosen reply must end in the chat EOS token")
            limit = config.get("max_total_tokens", {}).get("train")
            if limit is not None and max(map(len, tokens)) > limit:
                raise ValueError("A chosen reply exceeds the training token budget")
            return {"input_ids": tokens, "length": list(map(len, tokens)),
                    "labels": [[-100] * len(p) + r for p, r in zip(prompts, replies, strict=True)]}

        dataset = selected.map(encode, batched=True, remove_columns=selected.column_names)
    batch = settings["per_device_train_batch_size"]
    accum = settings["gradient_accumulation_steps"]
    steps = math.ceil(math.ceil(len(dataset) / (batch * state.num_processes)) / accum)
    training_args = SFTConfig(
        output_dir=str(output), num_train_epochs=1, learning_rate=settings["learning_rate"],
        per_device_train_batch_size=batch, gradient_accumulation_steps=accum,
        optim="adamw_torch", lr_scheduler_type="linear", warmup_steps=round(steps * settings["warmup_ratio"]),
        dataset_kwargs={"skip_prepare_dataset": True}, train_sampling_strategy="group_by_length",
        packing=False, padding_free=False, bf16=True, average_tokens_across_devices=True,
        activation_checkpointing=settings["activation_checkpointing"], max_grad_norm=1.0,
        ddp_find_unused_parameters=False, logging_first_step=True, logging_steps=10,
        logging_nan_inf_filter=False, save_steps=max(1, steps // 2), save_total_limit=3,
        disable_tqdm=True, report_to="none", seed=config["seed"], data_seed=config["seed"],
    )
    trainer = SFTTrainer(model=build_policy_model(config, tokenizer), args=training_args,
                         train_dataset=dataset, processing_class=tokenizer)
    example = dataset[0]
    batch_example = trainer.data_collator([example])
    assert batch_example["labels"][0].tolist() == example["labels"]
    assert example["labels"][0] == -100 and example["labels"][-1] == tokenizer.eos_token_id
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    if trainer.state.global_step != steps or not math.isfinite(result.training_loss):
        raise RuntimeError("SFT did not finish the requested epoch with a finite loss")
    trainer.save_model(str(output / "adapter"))
    if state.is_main_process:
        record = {**result.metrics, "global_step": steps, "posts": len(selected), "min_score_ratio": args.min_score_ratio,
                  "by_subreddit": dict(Counter(selected["subreddit"])), "config": config,
                  "world_size": state.num_processes, "effective_batch": batch * accum * state.num_processes}
        (output / "metrics.json").write_text(json.dumps(record, indent=2) + "\n")
    state.wait_for_everyone()


if __name__ == "__main__":
    main()
