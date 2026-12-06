"""Gemma 4 31B IT poster judge."""

from evaluation.judges.listwise import judge_main

if __name__ == "__main__":
    judge_main("gemma-4-31B-it", 8870, ("--dtype", "bfloat16", "--reasoning-parser", "gemma4"),
               thinking=True, budget=6144, context=16384)
