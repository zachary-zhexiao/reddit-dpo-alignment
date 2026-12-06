"""Download the pinned base Qwen checkpoint from a Hugging Face mirror."""

import argparse
import json
import os
from pathlib import Path

BASE_CONFIG = Path(__file__).resolve().parents[1] / "configs/dpo.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    revision = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))["model_revision"]
    print(snapshot_download(
        "Qwen/Qwen3.5-2B", revision=revision, endpoint=args.endpoint, local_dir=str(args.output.resolve()),
        ignore_patterns=["*.gguf", "*.bin", "*.pt", "*.pth"],
    ))


if __name__ == "__main__":
    main()
