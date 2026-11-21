"""Local Qwen loading and LoRA setup shared by training and generation."""

import json
import os
from pathlib import Path


def load_config(path):
    config = json.loads(Path(path).read_text())
    root = Path(config["data_root"])
    for relative in ["tmp", "cache/cuda", "cache/torch/kernels", "cache/triton", "cache/torchinductor"]:
        (root / relative).mkdir(parents=True, exist_ok=True)
    for name in list(os.environ):
        if name.lower() in {"http_proxy", "https_proxy", "all_proxy", "ftp_proxy", "no_proxy"}:
            del os.environ[name]
    os.environ.update({
        "HF_ENDPOINT": "https://hf-mirror.com",
        "HF_HOME": str(root / "cache/huggingface"),
        "HF_HUB_CACHE": str(root / "cache/huggingface/hub"),
        "HF_DATASETS_CACHE": str(root / "cache/huggingface/datasets"),
        "HF_XET_CACHE": str(root / "cache/huggingface/xet"),
        "HF_HUB_DISABLE_XET": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "HF_DATASETS_DISABLE_PROGRESS_BARS": "1",
        "TMPDIR": str(root / "tmp"),
        "TORCH_HOME": str(root / "cache/torch"),
        "XDG_CACHE_HOME": str(root / "cache"),
        "CUDA_CACHE_PATH": str(root / "cache/cuda"),
        "PYTORCH_KERNEL_CACHE_PATH": str(root / "cache/torch/kernels"),
        "TRITON_CACHE_DIR": str(root / "cache/triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(root / "cache/torchinductor"),
        "NO_PROXY": "*",
        "no_proxy": "*",
        "TOKENIZERS_PARALLELISM": "false",
    })
    return config


def external_output_path(config, path):
    result = Path(path).resolve()
    root = Path(config["data_root"]).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f"Runtime outputs must be stored under {config['data_root']}")
    return result


def load_tokenizer(config):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config["model_path"], local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(config, tokenizer):
    import torch
    from transformers import Qwen3_5ForCausalLM

    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        config["model_path"], dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="sdpa", output_loading_info=True,
    )
    missing = info.get("missing_keys", [])
    unexpected = [key for key in info.get("unexpected_keys", [])
                  if not key.startswith(("model.visual.", "mtp."))]
    if missing or unexpected or info.get("mismatched_keys"):
        raise RuntimeError(f"Unexpected checkpoint loading result: {info}")
    model.config.get_text_config().pad_token_id = tokenizer.pad_token_id
    model.config.get_text_config().eos_token_id = tokenizer.eos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    return model.to(device)


def build_policy_model(config, tokenizer, adapter_path=None):
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    model = load_base_model(config, tokenizer)
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, **config["lora"]))
    model.config.use_cache = False
    model.enable_input_require_grads()
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable or any("lora_" not in name for name in trainable):
        raise RuntimeError("Only LoRA parameters should be trainable")
    model.print_trainable_parameters()
    return model


def load_inference_model(config, tokenizer, adapter_path=None):
    model = load_base_model(config, tokenizer)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    model.config.use_cache = True
    return model.eval()
