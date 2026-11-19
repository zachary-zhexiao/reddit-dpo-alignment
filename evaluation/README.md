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

# Choose a fixed non-Qwen judge model and supply its full chat-completions
# endpoint. The API key variable, authentication header, and model ID are all
# provider-specific; never commit the key.
export JUDGE_API_KEY='...'
python evaluation/evaluate.py judge \
  --comparisons results/evaluation/base_vs_vanilla_pairs.jsonl \
  --judge-model '<non-Qwen-judge-model>' \
  --judge-endpoint 'https://provider.example/v1/chat/completions' \
  --api-key-env JUDGE_API_KEY \
  --output results/evaluation/base_vs_vanilla_judgments.jsonl

python evaluation/evaluate.py summarize \
  --comparisons results/evaluation/base_vs_vanilla_pairs.jsonl \
  --judgments results/evaluation/base_vs_vanilla_judgments.jsonl \
  --output results/evaluation/base_vs_vanilla_summary.json
```

`prepare` randomizes whether each model is shown as response A or B. `judge` sees only anonymous responses and returns `A`, `B`, or `tie`. `summarize` maps these back to model identities and reports post-level bootstrap 95% confidence intervals, output length, Distinct-2, repetition-4-gram rate, and a length-matched win rate. Length matched means the two generated responses differ by no more than 20% of the longer response; record this definition in the report.

### How to read `summary.json`

All win-rate fields use the real model identities supplied with `--model-a` and `--model-b`, regardless of whether either model was displayed to the judge as anonymous response A or B for a particular post. For example, if the comparison is `base_qwen vs vanilla_dpo`, the fields will be named `win_rate_base_qwen` and `win_rate_vanilla_dpo`.

| Field | Definition | Interpretation |
| --- | --- | --- |
| `comparison` | `model_a vs model_b` | The real model identities, not the anonymous display order seen by the judge. |
| `n_posts` | Number of held-out posts with one judgment each | The denominator for overall win/loss/tie rates. A post is the independent evaluation unit. |
| `win_rate_<model_a>` | model A wins / `n_posts` | Strict pairwise win rate. A judge tie does **not** count as half a win. |
| `win_rate_<model_b>` | model B wins / `n_posts` | Strict pairwise win rate for the second model. |
| `tie_rate` | ties / `n_posts` | Share of comparisons where the judge found no meaningful difference. |
| `win_rate_<model_a>_95ci` | 2.5th and 97.5th percentiles of post-level bootstrap win rates | Uncertainty interval for the strict win rate, computed by resampling posts with replacement. It is not a confidence interval for a tie-adjusted score. |
| `mean_length_<model>` | Mean `response_tokens` over all evaluated posts | Uses tokenizer counts saved during generation. Compare this alongside win rate to detect verbosity bias. |
| `length_matched_posts` | Number of posts whose two generated responses pass the length-match rule | With the default `--length-match-relative 0.20`, the absolute token-length difference must be at most 20% of the longer answer. |
| `length_matched_win_rate_<model_a>` | model A wins / `length_matched_posts` | Strict win rate after removing comparisons with substantially different generated lengths. `null` means no pair met the length-match rule. |
| `diversity_<model>.distinct_2` | number of unique word bigrams / total word bigrams across that model's outputs | Corpus-level lexical diversity; higher generally means less repetitive wording. |
| `diversity_<model>.repetition_4gram_rate` | repeated word 4-grams / total word 4-grams across that model's outputs | Corpus-level repetition; lower is generally better. |

The current pipeline intentionally reports strict win/loss/tie separately. If a later analysis wants a tie-adjusted score, calculate and label it separately as:

```text
tie_adjusted_score = (wins + 0.5 × ties) / n_posts
```

Do not replace the strict win rate with this value; reporting both makes the tie treatment transparent.

### Two-post smoke test

The repository includes two deliberately small fake model-output files in `evaluation/examples/`. They are only for checking the pipeline; never include them in an experiment result. First test the deterministic preparation step without any API:

```bash
python evaluation/evaluate.py prepare \
  --responses-a evaluation/examples/base_qwen_demo.jsonl \
  --responses-b evaluation/examples/vanilla_dpo_demo.jsonl \
  --model-a base_qwen --model-b vanilla_dpo \
  --output /tmp/base_vs_vanilla_demo_pairs.jsonl
```

For one real, free judge smoke test, OpenRouter currently offers the fixed non-Qwen model `nvidia/nemotron-3.5-lightning:free`. Create an OpenRouter API key, keep it out of Git, and run only these two demo pairs. This model does not support JSON mode, so the command uses `--no-json-mode`; the prompt and parser still require an `A`, `B`, or `tie` JSON object.

```bash
export JUDGE_API_KEY='your-openrouter-key'
python evaluation/evaluate.py judge \
  --comparisons /tmp/base_vs_vanilla_demo_pairs.jsonl \
  --judge-model 'nvidia/nemotron-3.5-lightning:free' \
  --judge-endpoint 'https://openrouter.ai/api/v1/chat/completions' \
  --api-key-env JUDGE_API_KEY \
  --no-json-mode \
  --output /tmp/base_vs_vanilla_demo_judgments.jsonl

python evaluation/evaluate.py summarize \
  --comparisons /tmp/base_vs_vanilla_demo_pairs.jsonl \
  --judgments /tmp/base_vs_vanilla_demo_judgments.jsonl \
  --output /tmp/base_vs_vanilla_demo_summary.json
```

Free-model availability and rate limits can change. Do not use a dynamic router model such as `openrouter/free` for a reported experiment, because it can select a different judge model for different comparisons. For the actual experiment, freeze a specific judge model ID and record it in the experiment configuration.

The judge is deliberately separate from preparation. The built-in HTTP caller accepts the common chat-completions schema (`model`, `messages`, and a `choices[0].message.content` response), so it can point at a hosted provider, API gateway, or local server. For a provider with a different native schema, add a small adapter or write the judgment JSONL yourself; `summarize` remains unchanged. Use `--no-json-mode` if the selected endpoint does not support `response_format`.

For example, a provider needing a different authentication header can be configured without code changes:

```bash
python evaluation/evaluate.py judge ... \
  --judge-endpoint 'https://provider.example/chat/completions' \
  --api-key-env JUDGE_API_KEY \
  --api-key-header 'x-api-key' \
  --api-key-prefix '' \
  --extra-header 'Provider-Project: my-project'
```

If the group conducts blind human review, write a JSONL of this form and run `summarize` unchanged:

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
