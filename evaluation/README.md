# Evaluate replies

Finish the [training and generation steps](../README.md) first. Run from the repo root with the training environment active. Use the same `DATA_ROOT` in each terminal.

## Score replies with the five LLM judges

For each of the 512 test posts, each judge reads the five anonymous replies five times. Each reply appears once in each position. The [scoring guide](poster_rubric.txt) rates how well a reply addresses the post, how reliable it is, and how useful it is. The overall score averages those three ratings.

```bash
D="$DATA_ROOT"
python -m pip install modelscope
REPLIES=(
  --reply "qwen=$D/outputs/qwen.jsonl" --reply "old50k=$D/outputs/old50k.jsonl"
  --reply "reconstructed=$D/outputs/reconstructed.jsonl" --reply "vote=$D/outputs/vote.jsonl"
  --reply "length=$D/outputs/length.jsonl"
)
python -m evaluation.judges.listwise --posts "$D/data/test.jsonl" "${REPLIES[@]}" \
  --output "$D/outputs/tasks.jsonl"
```

Start one judge at a time. Here is Gemma as an example. For the other judges, use their directory and output filename from the table. Nemotron 3 Nano FP8 also needs a CUDA toolkit with `nvcc`.

| Judge directory | Save scores as |
| --- | --- |
| [Gemma_4_31B](judges/Gemma_4_31B/) | `gemma.jsonl` |
| [Qwen3.8_27B](judges/Qwen3.8_27B/) | `qwen_judge.jsonl` |
| [Mistral_Small_3.2_24B](judges/Mistral_Small_3.2_24B/) | `mistral.jsonl` |
| [GLM_4.7_Flash](judges/GLM_4.7_Flash/) | `glm.jsonl` |
| [Nemotron_3_Nano](judges/Nemotron_3_Nano/) | `nano.jsonl` |

```bash
JUDGE=evaluation/judges/Gemma_4_31B
WEIGHTS="$D/models/Gemma-4-31B-it"
bash "$JUDGE/download.sh" --output "$WEIGHTS"
CUDA_VISIBLE_DEVICES=0 PATH="$D/vllm/bin:$PATH" PYTHONPATH=. python "$JUDGE/inference.py" serve \
  --weights "$WEIGHTS"
```

Wait for vLLM to report that the server is ready. In a second terminal, activate the training environment and run the scoring command. Use the same port for both commands.

```bash
D="$DATA_ROOT"
JUDGE=evaluation/judges/Gemma_4_31B
PYTHONPATH=. python "$JUDGE/inference.py" score --tasks "$D/outputs/tasks.jsonl" \
  --output "$D/outputs/gemma.jsonl"
```

Stop each judge server after scoring so the next model can use the GPU.

## Score replies with the 70B reward model

This command uses two 96 GB GPUs and the same `REPLIES` list from above.

```bash
JUDGE=evaluation/judges/Llama_3.1_Nemotron_70B_Reward
WEIGHTS="$D/models/Llama-3.1-Nemotron-70B-Reward-HF"
bash "$JUDGE/download.sh" --output "$WEIGHTS"
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=. python "$JUDGE/inference.py" \
  --posts "$D/data/test.jsonl" "${REPLIES[@]}" --weights "$WEIGHTS" \
  --output "$D/outputs/nvidia_reward.tsv" --gpu-memory 83GiB --host-staging --allow-long-inputs
```

## Combine the scores

```bash
python -m evaluation.poster --tasks "$D/outputs/tasks.jsonl" \
  --gemma "$D/outputs/gemma.jsonl" --qwen "$D/outputs/qwen_judge.jsonl" \
  --mistral "$D/outputs/mistral.jsonl" --glm "$D/outputs/glm.jsonl" --nano "$D/outputs/nano.jsonl" \
  --reward "$D/outputs/nvidia_reward.tsv"
```

## Check whether reply length explains the score gains

```bash
python -m evaluation.checks.length --posts "$D/data/test.jsonl" \
  --tasks "$D/outputs/tasks.jsonl" --judgments "$D/outputs/gemma.jsonl" \
  --tokenizer "$D/models/Qwen3.5-2B"
```

## Compare training on new and original replies to the same posts

Add `--include-human-control` when sampling the 2,048 training posts in the [root README](../README.md). Then train on the original human replies to those posts.

```bash
python configs/make_local.py --recipe reconstructed --data-root "$D" \
  --model-path "$D/models/Qwen3.5-2B" --dataset-path "$D/data/new_pairs/human_control" \
  --output "$D/human_2048.json"
CUDA_VISIBLE_DEVICES=0 python -m training.train --config "$D/human_2048.json" \
  --method vanilla_dpo --output-dir "$D/outputs/human_2048"
CUDA_VISIBLE_DEVICES=0 python -m training.generate --config "$D/human_2048.json" \
  --input "$D/data/test.jsonl" --output "$D/outputs/human_2048.jsonl" --model-key human_2048 \
  --adapter-path "$D/outputs/human_2048/adapter"
```

Start Gemma again and show it both models' replies to each post. Swap the order and score again. A tie gives half a vote to each model.

```bash
COMPARE=evaluation/judges/Gemma_4_31B/pairwise.py
PYTHONPATH=. python "$COMPARE" prepare --posts "$D/data/test.jsonl" \
  --left "$D/outputs/reconstructed.jsonl" --right "$D/outputs/human_2048.jsonl" \
  --output "$D/outputs/control_tasks.jsonl"
PYTHONPATH=. python "$COMPARE" score --tasks "$D/outputs/control_tasks.jsonl" \
  --output "$D/outputs/control_votes.jsonl"
PYTHONPATH=. python "$COMPARE" summarize --tasks "$D/outputs/control_tasks.jsonl" \
  --judgments "$D/outputs/control_votes.jsonl"
```

To reuse the saved `human_vs_new_512_rubric_v2` votes, add `--orders new_A new_B` to `prepare`.

## Make a blind review form

Use the same `REPLIES` list. Share the HTML form with the reviewers and keep the answer key private.

```bash
python -m evaluation.blind_review.prepare --posts "$D/data/test.jsonl" "${REPLIES[@]}" \
  --readers "Reader 1" "Reader 2" "Reader 3" \
  --html "$D/outputs/review.html" --key "$D/outputs/review_key.json"
```

## Rebuild the published tables

Use the saved scores and original ballots to reproduce the published numbers. Set `IRIS_BALLOT` and `YIXUAN_BALLOT` to the corresponding ballot files.

```bash
D=/path/to/project/outputs
A="$D/first_reconstruction_train_mix_n512/human_blind_review_v1"
G="$D/gemma_new_rubric_reward512_poster"
J="$D/judge_panel_inside_weight_v1"
Q="$D/qwen38_27b_fiveway_512_v2"

python -m evaluation.poster \
  --tasks "$Q/tasks.jsonl" \
  --gemma "$G"/gemma[0-3].jsonl \
  --qwen "$Q"/votes[0-3].jsonl \
  --mistral "$J/mistral.jsonl" --glm "$J/glm.jsonl" --nano "$J/nano.jsonl" \
  --reward "$J/nvidia_reward_per_post.tsv" --reward-supplement "$G/reward_added.json" \
  --blind-key "$A/private_key.json" \
  --ballots "$A/zhe_xiao2_drive_export.json" "$IRIS_BALLOT" "$YIXUAN_BALLOT"
```
