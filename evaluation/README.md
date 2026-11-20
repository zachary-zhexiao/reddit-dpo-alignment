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
python -m unittest discover -s evaluation/tests
```

## Skywork Reward Model: validation and final test

Skywork is post-aware: it receives the Reddit `post` as the user turn and a generated `response` as the assistant turn, then returns a scalar reward. Add `reference_chosen` to a response row when you also want the optional generated-versus-Reddit-chosen margin:

```json
{"post_id":"abc123","model":"vanilla_dpo","checkpoint":"step-1000","post":"Why is the sky blue?","response":"...","reference_chosen":"..."}
```

The same scorer is shared, but validation selection and final-test reporting have intentionally different commands. Install the matching `torch` and `transformers` versions in the GPU environment and pin the exact Skywork Hugging Face model revision in your experiment config.

### Validation: select a checkpoint

Generate outputs for the **same fixed validation posts** from each candidate checkpoint, then score each output file. Do not use test posts here.

```bash
python evaluation/skywork.py score \
  --responses results/validation/vanilla_step_1000.jsonl \
  --model-label vanilla_dpo \
  --checkpoint step-1000 \
  --skywork-model '<pinned-skywork-model-id>' \
  --output results/validation/vanilla_step_1000_skywork.jsonl

python evaluation/skywork.py score \
  --responses results/validation/vanilla_step_2000.jsonl \
  --model-label vanilla_dpo \
  --checkpoint step-2000 \
  --skywork-model '<the-same-pinned-skywork-model-id>' \
  --output results/validation/vanilla_step_2000_skywork.jsonl

python evaluation/skywork.py select-validation-checkpoint \
  --scores results/validation/vanilla_step_1000_skywork.jsonl \
  --scores results/validation/vanilla_step_2000_skywork.jsonl \
  --output results/validation/vanilla_checkpoint_selection.json
```

The selection rule is fixed in code: choose the checkpoint with the highest mean Skywork reward. Record output length beside this score, because reward models can prefer verbosity.

### How to read Skywork JSON outputs

Skywork produces three different artifact types. They answer different questions and must not be used interchangeably:

| Artifact | Produced by | Used for | Must not be used for |
| --- | --- | --- | --- |
| Per-response score JSONL | `skywork.py score` | Inspecting each generated response's reward; input to either downstream summary command | Selecting a final result by itself; raw reward values are only comparable under the same fixed scorer configuration. |
| Validation-selection JSON | `skywork.py select-validation-checkpoint` | Ranking candidate checkpoints and choosing one checkpoint **using validation posts only** | Reporting final test performance or selecting a method after looking at test results. |
| Final-test summary JSON | `skywork.py final-summary` | Reporting each already-frozen model's auxiliary Skywork metrics on held-out test posts | Replacing a checkpoint, tuning hyperparameters, or deciding between methods after test evaluation. |

`score` produces one JSONL row per generated response. It preserves the original input fields and adds the following fields:

| Field | Definition |
| --- | --- |
| `skywork_reward` | The local Skywork model's scalar reward for `post + response`. It is not a calibrated probability or an absolute 0--10 quality score. Compare it only across runs using the same Skywork model revision, chat template, and truncation settings. |
| `skywork_reference_chosen_reward` | Optional scalar reward for `post + reference_chosen`. Present only when the input contains `reference_chosen`. |
| `skywork_margin_vs_chosen` | `skywork_reward - skywork_reference_chosen_reward`. A positive value means Skywork prefers the generated response to that Reddit chosen reference. |
| `skywork_generated_beats_chosen` | Boolean version of the margin comparison: `true` only when the margin is strictly greater than zero. |

`select-validation-checkpoint` writes a validation-only JSON summary:

| Field | Definition |
| --- | --- |
| `purpose` | Always `validation_checkpoint_selection`; this artifact may be used to choose a checkpoint. |
| `selection_rule` | The predeclared rule: highest `mean_skywork_reward` on the fixed validation post set. |
| `selected_checkpoint` | The checkpoint chosen by that rule. |
| `ranked_checkpoints` | All checkpoints sorted from highest to lowest mean reward. Each entry reports `n_posts`, mean reward, and median reward. |

`final-summary` writes a final-test reporting JSON summary:

| Field | Definition |
| --- | --- |
| `purpose` | Always `final_test_reporting_only`; do not use this file to replace a checkpoint or tune a hyperparameter. |
| `models` | One aggregate result object per model label. |
| `n_posts` | Number of scored generated responses for that model. |
| `mean_skywork_reward` / `median_skywork_reward` | Aggregate local reward across the model's held-out test responses. Median makes the result less sensitive to a few extreme scores. |
| `reference_chosen_pairs` | Number of rows that contained a usable `reference_chosen`. |
| `mean_margin_vs_chosen` | Average generated-minus-Reddit-chosen reward over comparable rows. |
| `generated_vs_chosen_win_rate` | Fraction of comparable rows where the generated response receives a strictly higher Skywork reward than the Reddit chosen response. |

Skywork fields are auxiliary post-aware metrics, not human win rates. Always report them beside output length and the primary LLM/human pairwise evaluation.

### Two-post local Skywork smoke test

Unlike the LLM judge smoke test, this requires no external API key. It does require `torch`, `transformers`, an internet connection for the first model download, and preferably a GPU. The small non-Qwen model below is about 2.5 GB and is intended only to verify that `skywork.py` works; use a pinned stronger Skywork model for an actual experiment.

```bash
python evaluation/skywork.py score \
  --responses evaluation/examples/skywork_validation_demo.jsonl \
  --skywork-model 'Skywork/Skywork-Reward-V2-Llama-3.2-1B' \
  --device auto \
  --output /tmp/skywork_validation_demo_scores.jsonl

python evaluation/skywork.py select-validation-checkpoint \
  --scores /tmp/skywork_validation_demo_scores.jsonl \
  --output /tmp/skywork_validation_demo_selection.json

python evaluation/skywork.py score \
  --responses evaluation/examples/skywork_final_demo.jsonl \
  --skywork-model 'Skywork/Skywork-Reward-V2-Llama-3.2-1B' \
  --device auto \
  --output /tmp/skywork_final_demo_scores.jsonl

python evaluation/skywork.py final-summary \
  --scores /tmp/skywork_final_demo_scores.jsonl \
  --output /tmp/skywork_final_demo_summary.json
```

The validation demo has two posts for each of `step-1000` and `step-2000`; the selection command should produce one ranked entry per checkpoint. The final demo has two posts for each of `base_qwen` and `vanilla_dpo`; the final-summary command should produce one aggregate entry per model. The numerical ranking from this tiny artificial data is not an experiment result.

### Final test: report only

After checkpoint selection is frozen, score generated responses from the held-out test posts. This command deliberately has no selection or ranking output.

```bash
python evaluation/skywork.py score \
  --responses results/test/vanilla_dpo.jsonl \
  --skywork-model '<the-same-pinned-skywork-model-id>' \
  --output results/test/vanilla_dpo_skywork.jsonl

python evaluation/skywork.py final-summary \
  --scores results/test/base_qwen_skywork.jsonl \
  --scores results/test/vanilla_dpo_skywork.jsonl \
  --scores results/test/sw_dpo_skywork.jsonl \
  --scores results/test/lb_dpo_skywork.jsonl \
  --output results/test/skywork_final_metrics.json
```

The final summary reports mean/median Skywork reward. If `reference_chosen` is included, it also reports the number of comparable rows, mean reward margin versus the Reddit chosen response, and generated-versus-chosen win rate. These are auxiliary post-aware metrics; do not use final-test results to change a checkpoint or hyperparameter.
