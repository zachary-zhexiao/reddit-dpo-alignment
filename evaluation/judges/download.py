"""Download pinned judge snapshots from ModelScope."""

import argparse
from pathlib import Path

SNAPSHOTS = {
    "gemma": ("google/gemma-4-31B-it", "99a296e78fad4e318572982cc5a46a346b839a01"),
    "qwen": ("Qwen/Qwen3.8-27B", "6e218df9c23850fe143662112737b1fcb62ee880"),
    "mistral": ("mistralai/Mistral-Small-3.2-24B-Instruct-2506", "fa68418d357bf674a61b695785b4e70fabec7008"),
    "glm": ("ZhipuAI/GLM-4.7-Flash", "b902b78e8586b770f250c17081dfea59900d9e02"),
    "nano": ("nv-community/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8", "f241a090eb968fe169f23bc2c9216780e689b13a"),
    "nvidia_reward": ("nv-community/Llama-3.1-Nemotron-70B-Reward-HF", "b524303b3f88b35d58fd1f337ba7b742364cbb93"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("judge", choices=SNAPSHOTS)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    from modelscope import snapshot_download

    repo, revision = SNAPSHOTS[args.judge]
    ignore = ["*.gguf", "*.bin", "*.pth", "*.pt"]
    if args.judge == "mistral":
        # This run used Mistral's consolidated weights and Tekken tokenizer.
        ignore.extend(["model*.safetensors", "model.safetensors.index.json"])
    print(snapshot_download(repo, revision=revision, local_dir=str(args.output.resolve()),
                            ignore_patterns=ignore))


if __name__ == "__main__":
    main()
