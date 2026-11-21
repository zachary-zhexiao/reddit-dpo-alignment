"""Train DPO with LoRA on the official local SHP training split."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from methods.preference import (
    LENGTH_BALANCED,
    METHODS,
    SCORE_WEIGHTED,
    length_gap_groups,
    sample_length_balanced,
    score_ratio_weights,
    weighted_sigmoid_loss,
)

from .data import load_shp_dataset
from .model import build_policy_model, external_output_path, load_config, load_inference_model, load_tokenizer


class PreferenceLengthSampler:
    """Shuffle update-sized groups, then form nearby-length batches for each rank.

    Accelerate performs the rank sharding. This sampler emits the same global
    ordering on every rank and pads only the final distributed micro-batch.
    """

    def __init__(self, lengths, micro_batch_size, accumulation_steps, world_size, seed,
                 gap_groups=None, group_by_length=True):
        self.lengths = list(lengths)
        self.micro_batch_size = micro_batch_size
        self.global_micro_batch = micro_batch_size * world_size
        self.update_size = self.global_micro_batch * accumulation_steps
        self.world_size = world_size
        self.seed = seed
        self.gap_groups = gap_groups
        self.group_by_length = group_by_length
        self.epoch = 0

    def __len__(self):
        return math.ceil(len(self.lengths) / self.global_micro_batch) * self.global_micro_batch

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        import torch

        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = (sample_length_balanced(self.gap_groups, len(self.lengths), generator) if self.gap_groups
                 else torch.randperm(len(self.lengths), generator=generator).tolist())
        padding = len(self) - len(order)
        if padding:
            order += (order * math.ceil(padding / len(order)))[:padding]
        for start in range(0, len(order), self.update_size):
            group = order[start:start + self.update_size]
            if self.group_by_length:
                group.sort(key=self.lengths.__getitem__, reverse=True)
            for offset in range(0, len(group), self.global_micro_batch):
                batch = group[offset:offset + self.global_micro_batch]
                for rank in range(self.world_size):
                    yield from batch[rank::self.world_size]


def training_plan(config, pairs, world_size):
    settings = config["training"]
    global_micro = settings["per_device_train_batch_size"] * world_size
    batches_per_rank = math.ceil(pairs / global_micro)
    updates_per_epoch = math.ceil(batches_per_rank / settings["gradient_accumulation_steps"])
    total_updates = settings.get("max_steps", -1)
    if total_updates <= 0:
        total_updates = math.ceil(updates_per_epoch * settings.get("num_train_epochs", 1))
    save_steps = settings.get("save_steps")
    if save_steps is None:
        half_epoch = max(1, updates_per_epoch // 2)
        save_steps = min(total_updates, max(1, half_epoch // 100 * 100) if half_epoch >= 100 else half_epoch)
    if save_steps <= 0 or total_updates <= 0:
        raise ValueError("Training updates and save_steps must be positive")
    return {"updates_per_epoch": updates_per_epoch, "total_updates": total_updates,
            "effective_batch_pairs": global_micro * settings["gradient_accumulation_steps"],
            "padded_pairs_per_epoch": batches_per_rank * global_micro - pairs,
            "save_steps": save_steps, "eval_steps": settings.get("eval_steps") or save_steps}


def build_trainer(config, policy, reference, tokenizer, train_dataset, eval_dataset, output_dir):
    import torch
    from trl import DPOConfig, DPOTrainer
    from transformers import TrainerCallback

    class CheckFiniteMetrics(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.started = time.monotonic()

        def on_log(self, args, state, control, logs=None, **kwargs):
            for name, value in (logs or {}).items():
                if isinstance(value, float) and not math.isfinite(value):
                    raise FloatingPointError(f"Non-finite metric at step {state.global_step}: {name}={value}")
            if logs is not None:
                logs["step"] = state.global_step
                if hasattr(self, "started"):
                    logs["elapsed_train_seconds"] = time.monotonic() - self.started

    class PreferenceTrainer(DPOTrainer):
        def _prepare_dataset(self, *args, **kwargs):
            from accelerate import PartialState

            with PartialState().main_process_first():
                return super()._prepare_dataset(*args, **kwargs)

        def _get_train_sampler(self, train_dataset=None):
            if not group_by_length and gap_groups is None:
                return super()._get_train_sampler(train_dataset)
            train_dataset = self.train_dataset if train_dataset is None else train_dataset
            lengths = self.train_dataset["sequence_tokens"]
            if len(lengths) != len(train_dataset):
                raise RuntimeError("Length metadata no longer matches the prepared dataset")
            return PreferenceLengthSampler(lengths, self.args.per_device_train_batch_size,
                                           self.args.gradient_accumulation_steps,
                                           self.accelerator.num_processes, self.args.data_seed,
                                           gap_groups=gap_groups, group_by_length=group_by_length)

        def _set_signature_columns_if_needed(self):
            super()._set_signature_columns_if_needed()
            if method in SCORE_WEIGHTED and "dpo_weight" not in self._signature_columns:
                self._signature_columns.append("dpo_weight")

        def _compute_loss(self, model, inputs, return_outputs):
            if "dpo_weight" not in inputs:
                if self.model.training and method in SCORE_WEIGHTED:
                    raise RuntimeError("Training batch is missing score-ratio weights")
                return super()._compute_loss(model, inputs, return_outputs)
            weights = inputs["dpo_weight"]
            inputs = {key: value for key, value in inputs.items() if key != "dpo_weight"}
            if not self.model.training:
                return super()._compute_loss(model, inputs, return_outputs)

            mask = inputs["completion_mask"]
            labels = inputs["input_ids"].masked_fill(mask == 0, -100)
            model_inputs = {key: value for key, value in inputs.items() if key != "completion_mask"}
            output = model(**model_inputs, labels=labels, fused_lm_head=True, use_cache=False)
            chosen, rejected = output.log_probs[:, -(mask.size(1) - 1):].sum(dim=1).chunk(2)
            ref_chosen, ref_rejected = self.compute_ref_log_probs(self.ref_model, inputs)
            if weights.shape != chosen.shape:
                raise RuntimeError("Score-ratio weights do not align with preference pairs")
            loss, unweighted, margins = weighted_sigmoid_loss(
                chosen, rejected, ref_chosen, ref_rejected, weights, self.beta,
            )
            with torch.no_grad():
                metrics = self._metrics["train"]
                metrics["loss/unweighted"].append(self.accelerator.gather(unweighted.detach()).mean().item())
                all_margins = self.accelerator.gather(margins.detach())
                metrics["rewards/accuracies"].append((all_margins > 0).float().mean().item())
                metrics["rewards/margins"].append(all_margins.mean().item())
            return (loss, output) if return_outputs else loss

    settings = config["training"]
    method = settings.get("method", "vanilla_dpo")
    if method not in METHODS:
        raise ValueError(f"Unknown preference method: {method}")
    group_by_length = settings.get("length_grouping", False)
    gap_groups = (length_gap_groups(train_dataset["chosen_tokens"], train_dataset["rejected_tokens"])
                  if method in LENGTH_BALANCED else None)
    plan = training_plan(config, len(train_dataset), int(os.environ.get("WORLD_SIZE", "1")))
    args = DPOConfig(
        output_dir=str(output_dir), max_steps=settings.get("max_steps", -1),
        num_train_epochs=settings.get("num_train_epochs", 1),
        learning_rate=settings["learning_rate"], beta=settings["beta"], loss_type=["sigmoid"],
        per_device_train_batch_size=settings["per_device_train_batch_size"],
        gradient_accumulation_steps=settings["gradient_accumulation_steps"],
        per_device_eval_batch_size=settings.get("per_device_eval_batch_size", 1),
        warmup_steps=round(plan["total_updates"] * settings["warmup_ratio"]),
        max_length=config["max_prompt_tokens"] + config["max_completion_tokens"],
        bf16=True, fp16=False, activation_checkpointing=settings["activation_checkpointing"],
        activation_checkpointing_kwargs={"use_reentrant": False},
        use_cache=False, disable_dropout=True, use_weighting=False,
        precompute_ref_log_probs=False, sync_ref_model=False,
        optim="adamw_torch", lr_scheduler_type="linear", max_grad_norm=1.0,
        logging_steps=settings["logging_steps"], logging_first_step=True, logging_nan_inf_filter=False,
        eval_strategy="steps", eval_steps=plan["eval_steps"],
        save_strategy="steps", save_steps=plan["save_steps"],
        save_total_limit=settings.get("save_total_limit", 3),
        save_only_model=False, report_to="none", seed=config["seed"], data_seed=config["seed"],
        dataloader_num_workers=0, disable_tqdm=True,
        dataset_num_proc=settings["dataset_num_proc"],
        ddp_find_unused_parameters=False,
    )
    trainer = PreferenceTrainer(model=policy, ref_model=reference, args=args, processing_class=tokenizer,
                                train_dataset=train_dataset, eval_dataset=eval_dataset,
                                callbacks=[CheckFiniteMetrics()])
    if method in SCORE_WEIGHTED:
        collate = trainer.data_collator

        def collate_weights(examples):
            batch = collate(examples)
            if "dpo_weight" in examples[0]:
                batch["dpo_weight"] = torch.tensor([example["dpo_weight"] for example in examples],
                                                   dtype=torch.float32)
            return batch

        trainer.data_collator = collate_weights
    return trainer


def verify_initial_state(trainer):
    """Check the actual collator, reference, loss, and LoRA gradient path."""
    import torch

    model, reference = trainer.model, trainer.ref_model
    if any(parameter.requires_grad for parameter in reference.parameters()):
        raise RuntimeError("Reference policy must be frozen")
    examples = [trainer.train_dataset[index] for index in range(min(2, len(trainer.train_dataset)))]
    inputs = trainer._prepare_inputs(trainer.data_collator(examples))
    mask = inputs["completion_mask"]
    if not (mask.sum(dim=1) > 0).all() or (mask * (1 - inputs["attention_mask"])).any():
        raise RuntimeError("Invalid completion/padding mask")
    model.eval()
    # The reference is already prepared by Accelerate, while the policy's DDP
    # and autocast wrappers are installed later by train(). Match their precision here.
    with torch.no_grad(), trainer.accelerator.autocast(), trainer.compute_loss_context_manager():
        initial_loss = trainer.compute_loss(model, inputs).item()
    if not math.isclose(initial_loss, math.log(2), abs_tol=0.01):
        raise RuntimeError(f"Initial policy/reference mismatch: DPO loss={initial_loss}")
    model.train()
    with trainer.accelerator.autocast(), trainer.compute_loss_context_manager():
        loss = trainer.compute_loss(model, inputs)
    trainer.accelerator.backward(loss)
    gradients = [parameter.grad for name, parameter in model.named_parameters()
                 if parameter.requires_grad and "lora_" in name and parameter.grad is not None]
    if not gradients or not all(torch.isfinite(gradient).all() for gradient in gradients):
        raise RuntimeError("Missing or non-finite LoRA gradients")
    if not any(torch.count_nonzero(gradient) for gradient in gradients):
        raise RuntimeError("All LoRA gradients are zero")
    if any(parameter.grad is not None for parameter in reference.parameters()):
        raise RuntimeError("Reference policy received gradients")
    model.zero_grad(set_to_none=True)
    return {"initial_loss": initial_loss, "lora_gradient_tensors": len(gradients),
            "reference_frozen": True, "completion_mask_valid": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dpo.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-eval-samples", type=int)
    parser.add_argument("--save-steps", type=int)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--initial-adapter", help="Initialize both the policy and frozen reference from this adapter")
    parser.add_argument("--resume-from-checkpoint")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.method is not None:
        config["training"]["method"] = args.method
    if args.max_steps is not None:
        if args.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        config["training"]["max_steps"] = args.max_steps
    if args.save_steps is not None:
        config["training"]["save_steps"] = args.save_steps
        config["training"]["eval_steps"] = args.save_steps

    import torch
    from accelerate import PartialState
    from transformers import set_seed

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    distributed = PartialState()
    output = external_output_path(config, args.output_dir)
    with distributed.main_process_first():
        if distributed.is_main_process:
            if output.exists() and any(output.iterdir()) and not args.resume_from_checkpoint:
                raise FileExistsError(f"Use a fresh run directory or --resume-from-checkpoint: {output}")
            output.mkdir(parents=True, exist_ok=True)
    set_seed(config["seed"])
    started = time.monotonic()
    tokenizer = load_tokenizer(config)
    settings = config["training"]
    method = settings.get("method", "vanilla_dpo")
    with distributed.main_process_first():
        train_limit = args.max_train_samples if args.max_train_samples is not None else settings.get("max_train_samples")
        train_dataset, train_summary = load_shp_dataset(config, tokenizer, "train", train_limit)
        eval_limit = args.max_eval_samples if args.max_eval_samples is not None else settings["max_eval_samples"]
        eval_dataset, eval_summary = load_shp_dataset(config, tokenizer, "validation", eval_limit)
        if method in SCORE_WEIGHTED:
            weights = score_ratio_weights(list(train_dataset["score_ratio"]))
            train_dataset = train_dataset.add_column("dpo_weight", weights)
            train_summary["score_weights"] = {"mean": math.fsum(weights) / len(weights),
                                               "capped_pairs": sum(weight == 3 for weight in weights)}
        if method in LENGTH_BALANCED:
            groups = length_gap_groups(train_dataset["chosen_tokens"], train_dataset["rejected_tokens"])
            train_summary["length_groups"] = {"shorter": len(groups[0]), "similar": len(groups[1]),
                                              "longer": len(groups[2]), "draws_per_epoch": len(train_dataset)}
    plan = training_plan(config, len(train_dataset), distributed.num_processes)
    settings.update(save_steps=plan["save_steps"], eval_steps=plan["eval_steps"])
    if distributed.is_main_process:
        print(json.dumps({"train": train_summary, "validation": eval_summary, "plan": plan}, indent=2), flush=True)
    policy = build_policy_model(config, tokenizer, args.initial_adapter)
    reference = load_inference_model(config, tokenizer, args.initial_adapter)
    if args.initial_adapter:
        # TRL expects a plain reference module. The underlying layers retain the active LoRA weights.
        reference = reference.get_base_model()
    if distributed.num_processes > 1:
        # Some checkpoint loaders defer nonzero-rank initialization to DDP. The frozen
        # reference and the preflight forwards must already be valid on every rank.
        with torch.no_grad():
            for model in (policy, reference):
                for tensor in (*model.parameters(), *model.buffers()):
                    if tensor.numel():
                        torch.distributed.broadcast(tensor, src=0)
    if args.initial_adapter:
        source_layers = dict(policy.get_base_model().named_parameters())
        ref_lora = [(name, p) for name, p in reference.named_parameters() if "lora_" in name]
        if not ref_lora or any(not torch.equal(source_layers[name], p) for name, p in ref_lora):
            raise RuntimeError("The initial policy and reference adapters differ")
    reference.requires_grad_(False).eval()
    reference.config.use_cache = False
    trainer = build_trainer(config, policy, reference, tokenizer, train_dataset, eval_dataset, output)
    loader_updates = math.ceil(len(trainer.get_train_dataloader()) / settings["gradient_accumulation_steps"])
    if loader_updates != plan["updates_per_epoch"]:
        raise RuntimeError("The distributed dataloader differs from the training plan")
    checks = verify_initial_state(trainer) if not args.resume_from_checkpoint else {"resuming": True}
    if distributed.is_main_process:
        print("Preflight checks:", json.dumps(checks), flush=True)
    def sample_reference():
        parts = [next(reference.parameters()).detach().flatten()[:64]]
        parts.extend(p.detach().flatten()[:8] for name, p in reference.named_parameters() if "lora_" in name)
        return torch.cat([part.float() for part in parts])

    reference_probe = sample_reference()

    repo = Path(__file__).resolve().parents[1]
    source_hashes = {}
    for filename in ["training/data.py", "training/model.py", "training/train.py", "training/generate.py",
                     "methods/preference.py",
                     "configs/dpo.json", "requirements.txt"] if distributed.is_main_process else []:
        source = repo / filename
        destination = output / "source" / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        source_hashes[filename] = hashlib.sha256(source.read_bytes()).hexdigest()
    record = {"config": config, "method": method, "train": train_summary,
              "validation": eval_summary, "checks": checks, "source_sha256": source_hashes,
              "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
              "versions": {name: importlib.metadata.version(name) for name in
                           ["torch", "transformers", "peft", "trl", "accelerate", "datasets", "flash-linear-attention"]},
              "python": sys.version,
              "gpu": torch.cuda.get_device_name(distributed.device), "cuda": torch.version.cuda,
              "world_size": distributed.num_processes, "plan": plan,
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE"),
              "resume_from_checkpoint": args.resume_from_checkpoint, "initial_adapter": args.initial_adapter,
              "effective_batch_pairs": plan["effective_batch_pairs"]}
    if distributed.is_main_process:
        (output / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    final_evaluations = [entry for entry in trainer.state.log_history
                         if entry.get("step") == trainer.state.global_step and "eval_loss" in entry]
    final_eval = ({key: value for key, value in final_evaluations[-1].items() if key.startswith("eval_")}
                  if final_evaluations else trainer.evaluate())
    trainer.save_model(str(output / "adapter"))
    trainer.save_state()
    peaks = trainer.accelerator.gather(torch.tensor([torch.cuda.max_memory_allocated()], device=distributed.device))
    unchanged = torch.equal(reference_probe, sample_reference())
    references = trainer.accelerator.gather(torch.tensor([int(unchanged)], device=distributed.device))
    policy_probe = torch.cat([parameter.detach().flatten()[:8].float()
                              for parameter in trainer.model.parameters() if parameter.requires_grad])
    policy_probes = trainer.accelerator.gather(policy_probe.unsqueeze(0))
    policies_match = all(torch.equal(policy_probes[0], probe) for probe in policy_probes)
    metrics = {**result.metrics, **final_eval, "global_step": trainer.state.global_step,
               "elapsed_seconds": time.monotonic() - started,
               "peak_memory_bytes_per_rank": peaks.tolist(),
               "policy_probes_match_across_ranks": policies_match,
               "reference_probe_unchanged": bool(references.all())}
    if not policies_match:
        raise RuntimeError("The policy replicas diverged across data-parallel ranks")
    if not metrics["reference_probe_unchanged"]:
        raise RuntimeError("Reference policy changed during training")
    if trainer.state.global_step != plan["total_updates"]:
        raise RuntimeError("Training stopped before the requested number of updates")
    if distributed.is_main_process:
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics, indent=2), flush=True)
    distributed.wait_for_everyone()


if __name__ == "__main__":
    main()
