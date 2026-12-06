"""GLM-4.7-Flash poster judge."""

from evaluation.judges.listwise import judge_main

if __name__ == "__main__":
    judge_main("glm", 8841, ("--reasoning-parser", "glm45", "--generation-config", "vllm"),
               thinking=True, stream=True)
