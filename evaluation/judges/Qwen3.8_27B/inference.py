"""Qwen3.8-27B poster judge."""

from evaluation.judges.listwise import judge_main

if __name__ == "__main__":
    judge_main("qwen38-27b", 8780, ("--dtype", "bfloat16", "--reasoning-parser", "qwen3"),
               thinking=True, budget=6144, context=16384, sequences=64)
