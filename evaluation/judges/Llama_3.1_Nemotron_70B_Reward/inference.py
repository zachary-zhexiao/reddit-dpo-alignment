"""Score each post/reply with the NVIDIA 70B model and emit a per-post TSV."""

import argparse
import csv
import math
from pathlib import Path

from evaluation.judges.inputs import add_input_args, load_inputs, output_path, positive_int
from evaluation.poster import METHODS


def install_host_staging():
    """Work around incorrect direct GPU copies on affected multi-GPU hosts."""
    import accelerate.hooks
    from accelerate.utils import operations
    import torch

    send_to_device = operations.send_to_device

    def via_host(tensor, device, *args, **kwargs):
        if isinstance(tensor, torch.Tensor) and tensor.is_cuda and device is not None:
            target = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
            if target.type == "cuda" and target.index is not None and target != tensor.device:
                tensor = tensor.to("cpu", non_blocking=False)
        return send_to_device(tensor, device, *args, **kwargs)

    operations.send_to_device = via_host
    accelerate.hooks.send_to_device = via_host


def load_model(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.host_staging:
        install_host_staging()
    tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    max_memory = None
    if args.gpu_memory is not None:
        max_memory = {gpu: args.gpu_memory for gpu in range(torch.cuda.device_count())}
        max_memory["cpu"] = "3GiB"
    model = AutoModelForCausalLM.from_pretrained(
        args.weights, local_files_only=True, dtype=torch.bfloat16, device_map="balanced",
        max_memory=max_memory, attn_implementation="sdpa",
    ).eval()
    if any(str(device) in {"cpu", "disk"} for device in model.hf_device_map.values()):
        raise RuntimeError("The BF16 model requires enough GPU memory to keep all weights resident")
    return tokenizer, model


def encode(tokenizer, post, reply):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": post}, {"role": "assistant", "content": reply}],
        tokenize=True, add_generation_prompt=False, return_dict=False,
    )


def reward_scores(tokenizer, model, sequences):
    batch = tokenizer.pad(
        [{"input_ids": ids, "attention_mask": [1] * len(ids)} for ids in sequences],
        padding=True, return_tensors="pt",
    ).to(model.get_input_embeddings().weight.device)
    positions = (batch.attention_mask.cumsum(1) - 1).clamp(min=0)
    output = model(**batch, position_ids=positions, logits_to_keep=1, use_cache=False)
    return output.logits[:, -1, 0].float().cpu().tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_args(parser)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--gpu-memory", help="Per-visible-GPU weight budget, e.g. 83GiB")
    parser.add_argument("--host-staging", action="store_true", help="Route cross-GPU tensors through host RAM")
    parser.add_argument("--allow-long-inputs", action="store_true",
                        help="Score inputs above the published 4,096-token limit one at a time")
    args = parser.parse_args()
    target = output_path(args.output)
    if target.exists():
        raise FileExistsError(target)
    posts, replies = load_inputs(args.posts, args.reply)

    import torch

    tokenizer, model = load_model(args)
    jobs = []
    for post in posts:
        pid = post["post_id"]
        prompt = f"Subreddit: r/{post['subreddit']}\nPost:\n{post['post']}"
        for method in METHODS:
            ids = encode(tokenizer, prompt, replies[method][pid])
            if len(ids) > model.config.max_position_embeddings or (len(ids) > 4096 and not args.allow_long_inputs):
                raise ValueError(f"Input for {pid}/{method} is {len(ids)} tokens. See --allow-long-inputs.")
            jobs.append((pid, method, ids))
    short = sorted((j for j in jobs if len(j[2]) <= 4096), key=lambda job: len(job[2]))
    long = ([j] for j in jobs if len(j[2]) > 4096)
    batches = [short[i:i + args.batch_size] for i in range(0, len(short), args.batch_size)]

    with torch.inference_mode():
        probe = [encode(tokenizer, "What is 1+1?", answer) for answer in ("1+1=2", "1+1=3")]
        observed = reward_scores(tokenizer, model, probe)
        if any(not math.isfinite(a) or abs(a - b) > .25
               for a, b in zip(observed, (-3.28125, -4.28125), strict=True)):
            raise RuntimeError(f"Published reward example failed: {observed}. Check GPU copies or use --host-staging.")
        rows = []
        for batch in [*batches, *long]:
            scores = reward_scores(tokenizer, model, [ids for _, _, ids in batch])
            for (pid, method, ids), score in zip(batch, scores, strict=True):
                if not math.isfinite(score):
                    raise ValueError(f"Non-finite reward for {pid}/{method}")
                rows.append((method, pid, score, len(ids)))
    with target.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(("method", "post_id", "score", "tokens"))
        writer.writerows(rows)
    print(f"{len(rows)} rewards in {target}")


if __name__ == "__main__":
    main()
