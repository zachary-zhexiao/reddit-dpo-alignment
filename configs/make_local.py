"""Write a machine-local DPO config for the original or reconstructed training data."""

import argparse
import json
from pathlib import Path

TEMPLATE = Path(__file__).with_name("dpo.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--recipe", choices=("original", "reconstructed"), default="original")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.model_path / "config.json").is_file():
        parser.error(f"Missing model config under {args.model_path}")
    for name in ("train_pool.parquet", "val.parquet"):
        if not (args.dataset_path / name).is_file():
            parser.error(f"Missing {name} in {args.dataset_path}")
    config = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    for field in ("data_root", "model_path", "dataset_path"):
        config[field] = str(getattr(args, field).expanduser().resolve())
    if args.recipe == "reconstructed":
        config["training"].update(
            max_train_samples=None, learning_rate=1e-5,
            per_device_train_batch_size=4, gradient_accumulation_steps=4,
            per_device_eval_batch_size=4, dataset_num_proc=2,
            save_steps=100000, eval_steps=100000, max_eval_samples=128,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
