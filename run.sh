# Training

for method in vanilla_dpo score_ratio_weighted length_balanced; do
  CUDA_VISIBLE_DEVICES=0 python -m training.train \
    --config "$PROJECT_DATA/dpo.local.json" \
    --method "$method" \
    --output-dir "$PROJECT_DATA/outputs/$method" || break
done