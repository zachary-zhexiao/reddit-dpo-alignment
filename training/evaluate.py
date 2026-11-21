"""Compare original and DPO policies on the same held-out preference pairs."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

from .data import load_shp_dataset
from .model import external_output_path, load_base_model, load_config, load_inference_model, load_tokenizer
from .train import build_trainer


def summarize_preferences(rows, normalize=False):
    """Count direct chosen/rejected rankings, keeping exact ties separate."""
    rankings = {}
    summary = {}
    for model in ["original", "trained"]:
        margins = []
        for row in rows:
            chosen, rejected = row[f"{model}_chosen_logp"], row[f"{model}_rejected_logp"]
            if normalize:
                chosen /= row["chosen_tokens"]
                rejected /= row["rejected_tokens"]
            margins.append(chosen - rejected)
        rankings[model] = [margin > 0 for margin in margins]
        wins = sum(rankings[model])
        ties = sum(margin == 0 for margin in margins)
        summary[model] = {"chosen_higher": wins, "rejected_higher": len(rows) - wins - ties,
                          "ties": ties, "chosen_rate": wins / len(rows)}
    summary["change_percentage_points"] = (
        summary["trained"]["chosen_rate"] - summary["original"]["chosen_rate"]
    ) * 100
    summary["not_chosen_to_chosen"] = sum(not a and b for a, b in zip(*rankings.values()))
    summary["chosen_to_not_chosen"] = sum(a and not b for a, b in zip(*rankings.values()))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dpo.json")
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    output = external_output_path(config, args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a fresh evaluation directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import set_seed

    if torch.cuda.device_count() != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Run this comparison in one process with one visible GPU")
    set_seed(config["seed"])
    started = time.monotonic()
    tokenizer = load_tokenizer(config)
    dataset, data_summary = load_shp_dataset(config, tokenizer, args.split, args.max_samples)
    policy = load_inference_model(config, tokenizer, args.adapter_path).requires_grad_(False)
    reference = load_base_model(config, tokenizer).requires_grad_(False).eval()
    trainer = build_trainer(config, policy, reference, tokenizer, dataset, dataset, output)
    captured = {"original": [], "trained": []}

    def recorder(name):
        def capture(module, inputs, kwargs, result):
            # TRL concatenates chosen then rejected and masks prompt/padding labels.
            mask = kwargs["labels"][:, 1:] != -100
            logps = result.log_probs[:, -mask.shape[1]:]
            totals = (logps.float() * mask).sum(dim=1)
            lengths = mask.sum(dim=1)
            if not torch.isfinite(totals).all() or not (lengths > 0).all():
                raise ValueError("Invalid completion scores or token counts")
            chosen, rejected = totals.chunk(2)
            chosen_lengths, rejected_lengths = lengths.chunk(2)
            captured[name].extend(torch.stack(
                [chosen, rejected, chosen_lengths, rejected_lengths], dim=1
            ).cpu().tolist())
            count = len(captured[name])
            if name == "trained" and (count % 1000 == 0 or count == len(dataset)):
                print(json.dumps({"scored_pairs": count, "total_pairs": len(dataset),
                                  "elapsed_seconds": time.monotonic() - started}), flush=True)
        return capture

    hooks = [policy.register_forward_hook(recorder("trained"), with_kwargs=True),
             reference.register_forward_hook(recorder("original"), with_kwargs=True)]
    try:
        torch.cuda.reset_peak_memory_stats()
        dpo_metrics = trainer.evaluate()
    finally:
        for hook in hooks:
            hook.remove()
    if not all(len(scores) == len(dataset) for scores in captured.values()):
        raise RuntimeError("Captured scores do not match the held-out dataset")

    rows = []
    for example, original, trained in zip(dataset, captured["original"], captured["trained"]):
        if original[2:] != trained[2:]:
            raise RuntimeError("Policies were scored on different completion tokens")
        rows.append({"pair_id": example["pair_id"], "post_id": example["post_id"],
                     "subreddit": example["subreddit"], "chosen_tokens": int(original[2]),
                     "rejected_tokens": int(original[3]),
                     "original_chosen_logp": original[0], "original_rejected_logp": original[1],
                     "trained_chosen_logp": trained[0], "trained_rejected_logp": trained[1]})
    beta = config["training"]["beta"]
    margins = [beta * ((r["trained_chosen_logp"] - r["original_chosen_logp"]) -
                       (r["trained_rejected_logp"] - r["original_rejected_logp"])) for r in rows]
    metrics = {"pairs": len(rows), "sequence_logprob": summarize_preferences(rows),
               "mean_token_logprob": summarize_preferences(rows, normalize=True),
               "relative_dpo_chosen_rate": sum(m > 0 for m in margins) / len(rows),
               "dpo_metrics": dpo_metrics, "elapsed_seconds": time.monotonic() - started,
               "peak_memory_bytes": torch.cuda.max_memory_allocated()}
    source_files = ["evaluate.py", "data.py", "model.py", "train.py"]
    record = {"config": config, "split": args.split, "dataset": data_summary,
              "adapter_path": str(Path(args.adapter_path).resolve()),
              "adapter_sha256": hashlib.sha256(
                  (Path(args.adapter_path) / "adapter_model.safetensors").read_bytes()).hexdigest(),
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "versions": {name: importlib.metadata.version(name) for name in
                           ["torch", "transformers", "trl", "peft"]},
              "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                for name in source_files},
              "completion_tokens_include_eos": True, "ties_count_as_chosen": False}
    (output / "pair_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (output / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
