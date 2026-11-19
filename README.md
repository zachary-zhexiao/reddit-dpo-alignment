# reddit-dpo-alignment

CMU 10-623 Course Project: Strength-Aware and Length-Balanced DPO for Reddit Comment Generation.

在 SHP 上比较原始 Qwen3.5-2B、vanilla DPO、score-ratio-weighted DPO 和 length-balanced DPO。

| 成员 | 目录 | 工作 |
| --- | --- | --- |
| Iris Chen | `data_processing/` | 数据预处理、统计与 SteamSHP 复现 |
| Zhe Xiao | `training/` | Qwen/LoRA、vanilla DPO、统一训练和生成 |
| Yixuan Fu | `methods/`、`evaluation/` | 两种 DPO 变体、评估与统计分析 |

模型、完整 SHP、环境、缓存和运行结果统一放在 `/home/user2/data/zachary/10623/`。SHP 使用官方 split，下载版本为 `e94b5f32602712d78ed494fe79105b1959396686`；Qwen3.5-2B 版本为 `15852e8c16360a2fea060d615a32b45270f8a8fc`。下载使用国内镜像并禁用进程代理，训练和生成使用本地文件。

`training/data.py` 负责 prompt 与 SHP 适配，`model.py` 统一加载 Qwen/LoRA，`train.py` 使用 TRL 训练 vanilla DPO，`generate.py` 统一生成原模型或 adapter 的回复。上游架构源码保持原样。

在项目根目录运行：

```bash
source /home/user2/data/zachary/10623/envs/dpo/bin/activate
project_data=/home/user2/data/zachary/10623
CUDA_VISIBLE_DEVICES=2 python -m training.train --config configs/dpo.json --output-dir "$project_data/outputs/vanilla_run"
CUDA_VISIBLE_DEVICES=2 python -m training.generate --input "$project_data/data/smoke/posts.jsonl" --output "$project_data/outputs/original_run/generations.jsonl"
CUDA_VISIBLE_DEVICES=2 python -m training.generate --input "$project_data/data/smoke/posts.jsonl" --adapter-path "$project_data/outputs/vanilla_run/adapter" --output "$project_data/outputs/vanilla_run/generations.jsonl"
```

当前训练和生成只使用物理 GPU 2，通过 `CUDA_VISIBLE_DEVICES=2` 指定；进程内的 `cuda:0` 对应物理 GPU 2。环境复用服务器已有的 Torch 2.15.0+cu132，其余依赖见 `requirements.txt`。`configs/dpo.json` 默认训练 1 个 epoch，小批次 8、累积 8；单卡全局有效 batch 为 64。LoRA rank 16/alpha 32，训练和生成回复上限均为 4096。长度分组只重排一次参数更新内的偏好对。

全量有效训练集为 348,665 对，单卡每轮 5448 次参数更新。`save_steps` 为 checkpoint 间隔；`null` 表示按半轮向下取整到整百（当前 2700），也可设为整数或用 `--save-steps` 覆盖。一轮保存 checkpoint 2700、5400 和最终 5448。`eval_steps: null` 使用相同间隔；`max_eval_samples: null` 使用完整 validation，`save_total_limit` 控制保留数量。`--max-steps` 可覆盖 epoch 预算。

每次使用新的输出目录。运行记录保存实际配置、数据过滤数量、依赖版本及代码快照；断点恢复时加 `--resume-from-checkpoint`，指向实际保留的 checkpoint 目录。生成 JSONL 每行包含 `post_id`、`model_key`、`response`。数据与运行产物不提交 Git。

首轮 1000 次更新已完成，结果位于 `/home/user2/data/zachary/10623/outputs/vanilla_dpo_seed42_1000steps/`；其中 `adapter/` 可直接传给生成命令，`trainer_state.json` 记录逐次验证指标，`metrics.json` 记录训练汇总。训练从 332,940 个过滤后的训练偏好对采样，本轮约覆盖 0.048 个 epoch，并非完整一轮。
