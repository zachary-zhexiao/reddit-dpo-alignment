# reddit-dpo-alignment

CMU 10-623 Course Project: Teaching a Reddit Bot to Write Better Replies.

## Repository layout

| Directory | Purpose |
| --- | --- |
| [data_processing/](data_processing/) | Clean SHP and build training pairs |
| [configs/](configs/) | Training settings |
| [training/](training/) | Download Qwen, train DPO, and generate replies |
| [evaluation/](evaluation/) | Score replies and count blind votes |
| [docs/](docs/) | GitHub Pages site with results and reply examples |

## Reproduce the experiments

Run from the root of a Git clone on Linux with a BF16-capable NVIDIA GPU and a compatible CUDA driver. Use Python 3.14 for training and Python 3.13 for vLLM. Keep `DATA_ROOT` outside the repo and use the same path in each terminal.

### 1. Download and clean SHP

```bash
export DATA_ROOT=/path/to/local/project-data
export HF_HOME="$DATA_ROOT/cache/huggingface"
export SHP_SOURCE="$DATA_ROOT/data/raw/SHP"
export SHP_POOL="$DATA_ROOT/data/shp_pool"
export QWEN_MODEL="$DATA_ROOT/models/Qwen3.5-2B"
mkdir -p "$DATA_ROOT/outputs"

python3.14 -m venv "$DATA_ROOT/train-env"
source "$DATA_ROOT/train-env/bin/activate"
python -m pip install -r requirements.txt 'pandas==3.1.1' nbconvert
python -m training.download --output "$QWEN_MODEL"
hf download stanfordnlp/SHP --repo-type dataset \
  --revision e94b5f32602712d78ed494fe79105b1959396686 \
  --include '*/*.json' --local-dir "$SHP_SOURCE"

jupyter nbconvert --to python --output-dir "$DATA_ROOT" data_processing/03_build_candidate_pool.ipynb
python "$DATA_ROOT/03_build_candidate_pool.py"
```

### 2. Build the 2,048 new training pairs

Choose 2,048 posts and ask Qwen to write two replies for each. Skywork scores the human and Qwen replies to help choose a better and a worse reply for training.

```bash
python3.13 -m venv "$DATA_ROOT/vllm"
VLLM_PYTHON="$DATA_ROOT/vllm/bin/python"
"$VLLM_PYTHON" -m pip install 'vllm==0.34.0'

NEW_DATA="$DATA_ROOT/data/new_pairs"
SKYWORK="$DATA_ROOT/models/Skywork-Reward-V2-Llama-3.2-1B"
hf download Skywork/Skywork-Reward-V2-Llama-3.2-1B \
  --revision b755d39d962b7f92117cfe386d8943cf691f16fb --local-dir "$SKYWORK"

python -m data_processing.build_preferences --work-dir "$NEW_DATA" sample --shp-pool "$SHP_POOL"
CUDA_VISIBLE_DEVICES=0 "$VLLM_PYTHON" -m data_processing.build_preferences \
  --work-dir "$NEW_DATA" generate --qwen "$QWEN_MODEL"
CUDA_VISIBLE_DEVICES=0 python -m data_processing.build_preferences \
  --work-dir "$NEW_DATA" select --skywork "$SKYWORK"
```

### 3. Train the four DPO runs

Train for one epoch on one GPU. The original-data run uses 50,000 human pairs. The other three runs share the 2,048 new pairs.

```bash
python configs/make_local.py --recipe original --data-root "$DATA_ROOT" \
  --model-path "$QWEN_MODEL" --dataset-path "$SHP_POOL" --output "$DATA_ROOT/original.json"
python configs/make_local.py --recipe reconstructed --data-root "$DATA_ROOT" \
  --model-path "$QWEN_MODEL" --dataset-path "$NEW_DATA" --output "$DATA_ROOT/new.json"

CUDA_VISIBLE_DEVICES=0 python -m training.train --config "$DATA_ROOT/original.json" \
  --method vanilla_dpo --output-dir "$DATA_ROOT/outputs/old50k"

for run in reconstructed:vanilla_dpo vote:score_ratio_weighted length:length_balanced_dpo; do
  CUDA_VISIBLE_DEVICES=0 python -m training.train --config "$DATA_ROOT/new.json" \
    --method "${run#*:}" --output-dir "$DATA_ROOT/outputs/${run%%:*}"
done
```

For a one-step test, use a fresh output directory and add `--max-steps 1 --max-train-samples 128 --max-eval-samples 4 --save-steps 10`.

### 4. Generate replies and evaluate

Run all five methods on the same 512 test posts used for the poster.

```bash
TEST_POSTS="$DATA_ROOT/data/test.jsonl"
python -m evaluation.cohort --test-pool "$SHP_POOL/test_posts.parquet" \
  --post-ids evaluation/poster_post_ids.txt --output "$TEST_POSTS"

CUDA_VISIBLE_DEVICES=0 python -m training.generate --config "$DATA_ROOT/new.json" \
  --input "$TEST_POSTS" --output "$DATA_ROOT/outputs/qwen.jsonl" --model-key qwen

for method in old50k reconstructed vote length; do
  CUDA_VISIBLE_DEVICES=0 python -m training.generate --config "$DATA_ROOT/new.json" \
    --input "$TEST_POSTS" --output "$DATA_ROOT/outputs/$method.jsonl" --model-key "$method" \
    --adapter-path "$DATA_ROOT/outputs/$method/adapter"
done
```

See the [evaluation guide](evaluation/README.md) to score the replies or rebuild the poster tables from saved ratings and votes.
