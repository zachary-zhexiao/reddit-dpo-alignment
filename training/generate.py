"""Generate Reddit replies with either the original Qwen or a saved adapter."""

import argparse
import json
from pathlib import Path

from .data import encode_prompt
from .model import external_output_path, load_config, load_inference_model, load_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dpo.json")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--adapter-path")
    parser.add_argument("--model-key")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    args = parser.parse_args()
    config = load_config(args.config)

    import torch
    from transformers import set_seed

    set_seed(config["seed"])
    records, seen = [], set()
    with Path(args.input).open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record["post_id"] not in seen:
                records.append(record)
                seen.add(record["post_id"])
    if args.max_samples is not None:
        records = records[:args.max_samples]
    if not records:
        raise ValueError("Generation input contains no posts")
    output = external_output_path(config, args.output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model_key = args.model_key or ("vanilla_dpo" if args.adapter_path else "original")
    generation = dict(config["generation"])
    batch_size = generation.pop("batch_size")
    if args.max_new_tokens is not None:
        generation["max_new_tokens"] = args.max_new_tokens
    metadata = {"config": config, "input": str(Path(args.input).resolve()),
                "adapter_path": args.adapter_path, "model_key": model_key,
                "generation": generation, "posts": len(records)}
    output.with_suffix(".run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    tokenizer = load_tokenizer(config)
    model = load_inference_model(config, tokenizer, args.adapter_path)
    with output.open("x") as handle, torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            prompt_ids = [encode_prompt(record, tokenizer, config["max_prompt_tokens"],
                                        config.get("max_post_tokens"))[0]
                          for record in batch]
            inputs = tokenizer.pad({"input_ids": prompt_ids,
                                    "attention_mask": [[1] * len(ids) for ids in prompt_ids]},
                                   padding=True, return_tensors="pt").to(model.device)
            generated = model.generate(**inputs, **generation)
            replies = tokenizer.batch_decode(generated[:, inputs["input_ids"].shape[1]:],
                                             skip_special_tokens=True)
            for record, reply in zip(batch, replies):
                handle.write(json.dumps({"post_id": record["post_id"], "model_key": model_key,
                                         "response": reply}, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"Generated {min(start + batch_size, len(records))}/{len(records)} posts", flush=True)


if __name__ == "__main__":
    main()
