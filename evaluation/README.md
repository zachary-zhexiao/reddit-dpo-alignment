# Evaluation pipeline

This directory evaluates two models' generated Reddit comments on the same held-out SHP posts. It does not load Qwen or a LoRA checkpoint: `training/generate.py` should export one JSONL record per test post for each model.

## Generation-file contract

Each response JSONL needs exactly one row for every evaluated `post_id`:

```json
{"post_id":"abc123","subreddit":"askscience","post":"Why is the sky blue?","response":"...","response_tokens":42}
```

`response_tokens` must be the Qwen tokenizer count and is required for real experiments. The evaluator falls back to whitespace words only to keep mock-data tests dependency-free. Both model files must have identical post IDs, posts, prompt template, decoding configuration, and generation seed policy. Store those settings in the generation run's metadata/config file.

## Run

Use a fixed held-out set of posts (first run: 50--100 posts; final run: a preregistered fixed subset or all SHP test posts).

```bash
python evaluation/evaluate.py prepare \
  --responses-a results/base_qwen_test.jsonl \
  --responses-b results/vanilla_dpo_test.jsonl \
  --model-a base_qwen --model-b vanilla_dpo \
  --output results/evaluation/base_vs_vanilla_pairs.jsonl

# Choose a fixed non-Qwen judge model. OPENAI_BASE_URL is optional for an
# OpenAI-compatible endpoint; never commit the API key.
export OPENAI_API_KEY='...'
python evaluation/evaluate.py judge \
  --comparisons results/evaluation/base_vs_vanilla_pairs.jsonl \
  --judge-model '<non-Qwen-judge-model>' \
  --output results/evaluation/base_vs_vanilla_judgments.jsonl

python evaluation/evaluate.py summarize \
  --comparisons results/evaluation/base_vs_vanilla_pairs.jsonl \
  --judgments results/evaluation/base_vs_vanilla_judgments.jsonl \
  --output results/evaluation/base_vs_vanilla_summary.json
```

`prepare` randomizes whether each model is shown as response A or B. `judge` sees only anonymous responses and returns `A`, `B`, or `tie`. `summarize` maps these back to model identities and reports post-level bootstrap 95% confidence intervals, output length, Distinct-2, repetition-4-gram rate, and a length-matched win rate. Length matched means the two generated responses differ by no more than 20% of the longer response; record this definition in the report.

The judge is deliberately separate from preparation. If the group selects another provider, or conducts blind human review, write a JSONL of this form and run `summarize` unchanged:

```json
{"comparison_id":"...","verdict":"A","reason":"...","judge_model":"..."}
```

## Checks before a real run

1. Use the same Qwen chat template for base and DPO models.
2. Generate one response per unique held-out `post_id`; do not evaluate SHP preference pairs as independent examples.
3. Fix decoding settings across models; temperature-zero is simplest for the first baseline test.
4. Save raw pair and judgment JSONL as experiment artifacts, but do not commit API keys or large generated outputs.
5. Use the same script later for SW-DPO and LB-DPO; only the input response file and model name change.

Run the local smoke tests with:

```bash
python -m unittest evaluation.tests.test_evaluate
```
