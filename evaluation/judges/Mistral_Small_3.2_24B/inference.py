"""Mistral Small 3.2 24B poster judge."""

from evaluation.judges.listwise import judge_main

if __name__ == "__main__":
    judge_main("mistral", 8840, ("--tokenizer-mode", "mistral", "--config-format", "mistral",
                                 "--load-format", "mistral", "--generation-config", "vllm"), stream=True)
