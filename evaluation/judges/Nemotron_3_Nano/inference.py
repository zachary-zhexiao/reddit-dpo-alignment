"""NVIDIA Nemotron 3 Nano FP8 poster judge."""

from evaluation.judges.listwise import judge_main

if __name__ == "__main__":
    judge_main("nano", 8842, ("--trust-remote-code", "--reasoning-parser", "nemotron_v3",
                              "--generation-config", "vllm"), thinking=True, stream=True)
