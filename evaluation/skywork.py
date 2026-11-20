#!/usr/bin/env python3
"""Score generated Reddit comments with a local Skywork Reward Model.

This module deliberately separates scoring from checkpoint selection.  The
``select-validation-checkpoint`` command can only be used with validation
artifacts; final-test scoring has a summary-only command.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Iterable

try:  # Supports both `python -m evaluation.skywork` and `python evaluation/skywork.py`.
    from evaluation.evaluate import read_jsonl, write_jsonl
except ModuleNotFoundError:  # pragma: no cover - exercised by the documented script invocation.
    from evaluate import read_jsonl, write_jsonl


class SkyworkRewardScorer:
    """Local scorer for a single fixed Skywork reward-model revision."""

    def __init__(self, model_name: str, device: str, max_length: int, trust_remote_code: bool) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Skywork scoring requires torch and transformers. Install them in the training environment."
            ) from exc
        self.torch = torch
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        load_kwargs: dict[str, Any] = {
            "torch_dtype": torch.bfloat16 if device != "cpu" else torch.float32,
            "num_labels": 1,
            "trust_remote_code": trust_remote_code,
        }
        if device == "auto":
            load_kwargs["device_map"] = "auto"
            self.input_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.input_device = device
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, **load_kwargs)
        if device != "auto":
            self.model.to(device)
        self.model.eval()

    def score(self, post: str, response: str) -> float:
        """Return the scalar reward for a post-response conversation."""
        messages = [{"role": "user", "content": post}, {"role": "assistant", "content": response}]
        formatted = self.tokenizer.apply_chat_template(messages, tokenize=False)
        # Skywork's original examples remove a template-added BOS token before tokenization.
        if self.tokenizer.bos_token and formatted.startswith(self.tokenizer.bos_token):
            formatted = formatted[len(self.tokenizer.bos_token) :]
        encoded = self.tokenizer(
            formatted,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).to(self.input_device)
        with self.torch.no_grad():
            return float(self.model(**encoded).logits.squeeze().float().cpu().item())


def require_text(row: dict[str, Any], field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"post_id={row.get('post_id')!r} needs a non-empty {field!r} field")
    return value


def score_records(
    rows: Iterable[dict[str, Any]], scorer: SkyworkRewardScorer, model_label: str | None, checkpoint: str | None
) -> list[dict[str, Any]]:
    """Score generated responses, plus optional human chosen references, one row at a time."""
    scored: list[dict[str, Any]] = []
    for row in rows:
        post_id = require_text(row, "post_id")
        post, response = require_text(row, "post"), require_text(row, "response")
        output = dict(row)
        if model_label is not None:
            output["model"] = model_label
        if checkpoint is not None:
            output["checkpoint"] = checkpoint
        if not isinstance(output.get("model"), str) or not output["model"]:
            raise ValueError(f"post_id={post_id!r} needs model in the input or --model-label")
        output["skywork_reward"] = scorer.score(post, response)
        reference = output.get("reference_chosen")
        if reference is not None:
            reference = require_text(output, "reference_chosen")
            output["skywork_reference_chosen_reward"] = scorer.score(post, reference)
            output["skywork_margin_vs_chosen"] = output["skywork_reward"] - output["skywork_reference_chosen_reward"]
            output["skywork_generated_beats_chosen"] = output["skywork_margin_vs_chosen"] > 0
        scored.append(output)
    return scored


def summarize_final_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize final-test Skywork results by model without selecting a winner."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        model = require_text(row, "model")
        if not isinstance(row.get("skywork_reward"), (int, float)):
            raise ValueError(f"post_id={row.get('post_id')!r} has no skywork_reward")
        groups.setdefault(model, []).append(row)
    summaries = []
    for model, group in sorted(groups.items()):
        rewards = [float(row["skywork_reward"]) for row in group]
        with_reference = [row for row in group if "skywork_margin_vs_chosen" in row]
        summary: dict[str, Any] = {
            "model": model,
            "n_posts": len(group),
            "mean_skywork_reward": statistics.mean(rewards),
            "median_skywork_reward": statistics.median(rewards),
            "reference_chosen_pairs": len(with_reference),
        }
        if with_reference:
            margins = [float(row["skywork_margin_vs_chosen"]) for row in with_reference]
            summary.update(
                {
                    "mean_margin_vs_chosen": statistics.mean(margins),
                    "generated_vs_chosen_win_rate": sum(margin > 0 for margin in margins) / len(margins),
                }
            )
        summaries.append(summary)
    return {"purpose": "final_test_reporting_only", "models": summaries}


def select_validation_checkpoint(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Rank validation checkpoints by mean Skywork reward and select the best one."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        checkpoint = require_text(row, "checkpoint")
        if not isinstance(row.get("skywork_reward"), (int, float)):
            raise ValueError(f"post_id={row.get('post_id')!r} has no skywork_reward")
        groups.setdefault(checkpoint, []).append(row)
    ranking = [
        {
            "checkpoint": checkpoint,
            "n_posts": len(group),
            "mean_skywork_reward": statistics.mean(float(row["skywork_reward"]) for row in group),
            "median_skywork_reward": statistics.median(float(row["skywork_reward"]) for row in group),
        }
        for checkpoint, group in groups.items()
    ]
    ranking.sort(key=lambda item: (-item["mean_skywork_reward"], item["checkpoint"]))
    if not ranking:
        raise ValueError("No scored validation rows supplied")
    return {
        "purpose": "validation_checkpoint_selection",
        "selection_rule": "highest mean_skywork_reward on the fixed validation post set",
        "selected_checkpoint": ranking[0]["checkpoint"],
        "ranked_checkpoints": ranking,
    }


def load_score_files(paths: list[str]) -> list[dict[str, Any]]:
    return [row for path in paths for row in read_jsonl(path)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score", help="score generated responses with a local Skywork model")
    score.add_argument("--responses", required=True, help="JSONL with post_id, post, response, model, and optional reference_chosen")
    score.add_argument("--output", required=True)
    score.add_argument("--skywork-model", required=True, help="Pinned Hugging Face model ID or revision")
    score.add_argument("--device", default="auto", help="auto, cpu, or a torch device such as cuda:0")
    score.add_argument("--max-length", type=int, default=4096)
    score.add_argument("--model-label", help="Override/add model name in every output row")
    score.add_argument("--checkpoint", help="Required later for validation checkpoint selection")
    score.add_argument("--trust-remote-code", action="store_true")
    select = commands.add_parser("select-validation-checkpoint", help="select a checkpoint from validation-only Skywork scores")
    select.add_argument("--scores", action="append", required=True, help="Scored validation JSONL; repeat for more files")
    select.add_argument("--output", required=True)
    final = commands.add_parser("final-summary", help="report final-test Skywork metrics without checkpoint selection")
    final.add_argument("--scores", action="append", required=True, help="Scored test JSONL; repeat for more models")
    final.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "score":
        scorer = SkyworkRewardScorer(args.skywork_model, args.device, args.max_length, args.trust_remote_code)
        write_jsonl(args.output, score_records(read_jsonl(args.responses), scorer, args.model_label, args.checkpoint))
        return
    result = select_validation_checkpoint(load_score_files(args.scores)) if args.command == "select-validation-checkpoint" else summarize_final_scores(load_score_files(args.scores))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
