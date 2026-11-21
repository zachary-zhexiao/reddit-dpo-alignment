"""Compare two response files using a local SteamSHP-Large checkpoint."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path


def read_index(path, field):
    """Read one post or response per ID, in input order."""
    rows = {}
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            post_id = row.get("post_id")
            if not isinstance(post_id, str) or not post_id or post_id in rows:
                raise ValueError(f"Missing or duplicate post_id in {path}: {post_id!r}")
            if not isinstance(row.get(field), str):
                raise ValueError(f"Missing {field} for {post_id} in {path}")
            rows[post_id] = row
    return rows


def pack_pair(tokenizer, post, a, b, token_limit):
    """Keep replies intact and use the longest shared post prefix that fits."""
    words = post.split()

    def tokenize(prefix):
        prompts = [f"POST: {prefix}\n\n RESPONSE A: {first}\n\n RESPONSE B: {second}"
                   "\n\n Which response is better? RESPONSE" for first, second in ((a, b), (b, a))]
        return tokenizer(prompts, truncation=False, verbose=False)["input_ids"]

    full = tokenize(" ".join(words))
    if max(map(len, full)) <= token_limit:
        return full, len(words)
    left, right = 1, len(words) - 1
    best, count = None, 0
    while left <= right:
        middle = (left + right) // 2
        candidate = tokenize(" ".join(words[:middle]))
        if max(map(len, candidate)) <= token_limit:
            best, count = candidate, middle
            left = middle + 1
        else:
            right = middle - 1
    return best, count


def score_token_orders(model, tokenizer, items, label_ids):
    """Return the B model's two probabilities, one for each display order."""
    import torch

    rows = [ids for orders in items for ids in orders]
    inputs = tokenizer.pad({"input_ids": rows}, padding=True, return_tensors="pt").to(model.device)
    start = torch.full((len(rows), 1), model.config.decoder_start_token_id,
                       dtype=torch.long, device=model.device)
    with torch.inference_mode():
        logits = model(**inputs, decoder_input_ids=start, use_cache=False).logits[:, -1, label_ids].float()
        probabilities = logits.softmax(dim=-1).view(-1, 2, 2).cpu().tolist()
    return [(ab[1], ba[0]) for ab, ba in probabilities]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--posts", required=True, type=Path, help="JSONL with post_id and post")
    parser.add_argument("--responses-a", type=Path, required=True)
    parser.add_argument("--responses-b", type=Path, required=True)
    parser.add_argument("--model-a", default="original_qwen")
    parser.add_argument("--model-b", default="vanilla_dpo")
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16, help="Post pairs per batch")
    parser.add_argument("--max-input-tokens", type=int, default=512)
    args = parser.parse_args()
    if args.batch_size < 1 or not 1 <= args.max_input_tokens <= 512:
        parser.error("Expected a positive batch size and a token budget between 1 and 512")
    if args.model_a == args.model_b:
        parser.error("Use distinct names for the two models")

    import torch
    from transformers import T5ForConditionalGeneration, T5Tokenizer

    posts = read_index(args.posts, "post")
    a_rows, b_rows = (read_index(path, "response") for path in (args.responses_a, args.responses_b))
    if not posts or posts.keys() != a_rows.keys() or posts.keys() != b_rows.keys():
        raise ValueError("The posts and both response files must contain exactly the same post IDs")
    path = args.model_path.resolve()
    manifest = json.loads((path / "download_manifest.json").read_text())
    tokenizer = T5Tokenizer.from_pretrained(path, local_files_only=True)
    label_ids = [tokenizer.encode(label, add_special_tokens=False) for label in ("A", "B")]
    if any(len(ids) != 1 for ids in label_ids) or label_ids[0] == label_ids[1]:
        raise RuntimeError("Expected one distinct token for each SteamSHP label")
    label_ids = [ids[0] for ids in label_ids]

    results, pending = {}, []
    for post_id, row in posts.items():
        a, b = (" ".join(source[post_id]["response"].split()) for source in (a_rows, b_rows))
        if not row["post"].strip():
            raise ValueError(f"Empty post: {post_id}")
        result = results[post_id] = {"post_id": post_id, "subreddit": row.get("subreddit")}
        if not a or not b:
            result.update(status="empty_response", empty_a=not a, empty_b=not b)
            continue
        orders, count = pack_pair(tokenizer, row["post"], a, b, args.max_input_tokens)
        if orders is None:
            result.update(status="too_long")
            continue
        original_words = len(row["post"].split())
        result.update(status="scored", input_tokens=max(map(len, orders)), post_words_used=count,
                      post_words_available=original_words, post_truncated=count != original_words)
        if a == b:
            result.update(verdict="tie", p_b=0.5, same_response=True)
        else:
            pending.append((post_id, orders))

    args.output_dir.mkdir(parents=True, exist_ok=False)
    if pending:
        model = T5ForConditionalGeneration.from_pretrained(
            path, local_files_only=True, weights_only=True, use_safetensors=False, dtype=torch.float32,
        ).to(args.device).eval()
        for offset in range(0, len(pending), args.batch_size):
            batch = pending[offset:offset + args.batch_size]
            scores = score_token_orders(model, tokenizer, [orders for _, orders in batch], label_ids)
            for (post_id, _), (p_ab, p_ba) in zip(batch, scores, strict=True):
                if not math.isfinite(p_ab) or not math.isfinite(p_ba):
                    raise ValueError(f"Non-finite SteamSHP probability for {post_id}")
                p_b = (p_ab + p_ba) / 2
                verdict = "b" if p_b > 0.5 else "a" if p_b < 0.5 else "tie"
                results[post_id].update(verdict=verdict, p_b=p_b, p_b_ab=p_ab, p_b_ba=p_ba,
                                        order_disagreed=(p_ab - 0.5) * (p_ba - 0.5) < 0)

    statuses = Counter(row["status"] for row in results.values())
    wins = Counter(row["verdict"] for row in results.values() if row["status"] == "scored")
    scored = statuses["scored"]
    summary = {
        "judge": manifest["model_id"], "judge_revision": manifest["revision"],
        "model_a": args.model_a, "model_b": args.model_b, "total_posts": len(posts),
        "max_input_tokens": args.max_input_tokens, "scored_posts": scored, "coverage": scored / len(posts),
        "excluded_posts": {reason: total for reason, total in statuses.items() if reason != "scored"},
        "truncated_post_contexts": sum(row.get("post_truncated", False) for row in results.values()),
        "wins_a": wins["a"], "wins_b": wins["b"], "ties": wins["tie"],
        "win_rate_a": wins["a"] / scored if scored else None,
        "win_rate_b": wins["b"] / scored if scored else None,
        "tie_rate": wins["tie"] / scored if scored else None,
        "evaluated_in_both_orders": len(pending),
        "order_disagreements": sum(row.get("order_disagreed", False) for row in results.values()),
    }
    with (args.output_dir / "pair_scores.jsonl").open("x") as handle:
        for row in results.values():
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
