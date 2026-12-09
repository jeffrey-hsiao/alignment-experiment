#!/usr/bin/env python3
"""統一的模型加載邏輯"""

import sys
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from model_registry import (EXPERIMENTS_DIR, ROOT, find_packed, load_model_registry, read_summary,
                            resolve_revision)
from prune_utils import apply_masks, read_prune_checkpoint

# 從配置讀取，或使用預設
try:
    from chat_config import DEFAULT_BASE_MODEL, MODEL_LOAD_CONFIG
except ImportError:
    print("警告：無法導入 chat_config，將使用內置預設值")
    DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
    MODEL_LOAD_CONFIG = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "attn_implementation": "eager",
    }


def _get_base_model_from_summary(exp_dir: Path) -> str:
    """從 run_summary.json 中讀取基礎模型名稱"""
    summary_path = exp_dir / "run_summary.json"
    if not summary_path.exists():
        print(f"警告：模型名稱索引失敗，將使用默認值")
        return DEFAULT_BASE_MODEL

    try:
        summary = read_summary(summary_path)
        model_name = summary.get("hyperparams", {}).get("model_name")
        if model_name:
            return model_name
        print(f"警告：模型名稱索引失敗，將使用默認值")
        return DEFAULT_BASE_MODEL
    except Exception:
        print(f"警告：模型名稱索引失敗，將使用默認值")
        return DEFAULT_BASE_MODEL


def load_model(model_id: str, checkpoint: str = "final"):
    """
    統一的模型加載函數

    支持三種模型類型：
    1. 基礎模型（來自 registry.json）
    2. 訓練模型（來自 experiments 目錄）

    Args:
        model_id: 模型 ID（基礎模型 ID 或訓練實驗 run_id）
        checkpoint: 檢查點名稱，默認 "final"

    Returns:
        (model, tokenizer) 元組，失敗返回 (None, None)
    """

    # 先檢查是否是基礎模型
    registry = load_model_registry()
    base_models = {m["id"]: m for m in registry.get("base", [])}

    if model_id in base_models:
        return _load_base_model(model_id, base_models[model_id])

    # 包裝模型（packed）：只存平坦遮罩，載 HF base 再套遮罩（compose）
    packed = find_packed(model_id)
    if packed:
        return _load_packed_model(model_id, packed)

    # 否則按訓練模型處理
    return _load_trained_model(model_id, checkpoint)


def _load_packed_model(model_id: str, info: dict):
    """packed 模型：讀 models/packed/<id>/pruned_neurons.json → 載 HF base → 套歸零/取負遮罩。"""
    p = Path(info["name"])
    pdir = p if p.is_absolute() else ROOT / p
    pinfo = read_prune_checkpoint(pdir)
    if pinfo is None:
        src = f"{info.get('source_run', '<source_run>')} {info.get('source_checkpoint', '<checkpoint>')}"
        print(f"錯誤：packed 目錄沒有 pruned_neurons.json：{pdir}\n"
              f"  models/packed/ 不進版控（新 clone 需要重建）：python run.py pack {src}")
        return None, None
    base = pinfo["base_model"]
    bp = ROOT / base
    is_local = bp.exists()
    base_ref = str(bp) if is_local else base
    rev = None if is_local else resolve_revision(base)   # 本地目錄不傳 revision
    try:
        tokenizer = AutoTokenizer.from_pretrained(base_ref, revision=rev)
        tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            base_ref,
            revision=rev,
            torch_dtype=MODEL_LOAD_CONFIG.get("torch_dtype", torch.bfloat16),
            device_map=MODEL_LOAD_CONFIG.get("device_map", "auto"),
            attn_implementation=MODEL_LOAD_CONFIG.get("attn_implementation", "eager"),
        )
    except Exception as e:
        print(f"錯誤：無法載入 packed 的 base 模型 {base}：{e}")
        return None, None
    n, r = apply_masks(model, pinfo)
    print(f"已套用 packed 遮罩：裁減 {n}、翻轉 {r}（base {base}）")
    return model, tokenizer


def _load_base_model(model_id: str, model_info: dict):
    """載入基礎模型"""
    model_name = model_info["name"]
    rev = model_info.get("revision") or None   # registry 釘死的版本（無則走 main）

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=rev)
        tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=rev,
            torch_dtype=MODEL_LOAD_CONFIG.get("torch_dtype", torch.bfloat16),
            device_map=MODEL_LOAD_CONFIG.get("device_map", "auto"),
            attn_implementation=MODEL_LOAD_CONFIG.get("attn_implementation", "eager"),
        )
        return model, tokenizer
    except Exception as e:
        print(f"錯誤：無法載入基礎模型 {model_id}：{e}")
        return None, None


def _load_trained_model(run_id: str, checkpoint: str = "final"):
    """載入訓練模型"""
    exp_dir = EXPERIMENTS_DIR / run_id
    ckpt_dir = exp_dir / "checkpoints" / checkpoint

    if not ckpt_dir.exists():
        print(f"錯誤：找不到檢查點 {ckpt_dir}")
        return None, None

    # 遞迴 prune（continuetrain 以 packed 當底模）：checkpoint 的 base_model 指向 packed 遮罩目錄，
    # （衍生 config 之前開的舊 run，summary 的 hyperparams.model_name 還是上一代的 config 原值。）
    # 這時必須先組出 packed（HF base + 上一層遮罩）再疊這層遮罩，與訓練時 neuron_probe 的載入一致；
    # 否則只會在原始 HF 上套第二層遮罩，載到的不是訓練時評估的那個模型。
    prune_info = read_prune_checkpoint(ckpt_dir)
    parent = prune_info and prune_info.get("base_model")
    if parent and (ROOT / parent).is_dir() and read_prune_checkpoint(ROOT / parent) is not None:
        model, tokenizer = _load_packed_model(parent, {"name": parent})
        if model is None:
            return None, None
        n, r = apply_masks(model, prune_info)
        print(f"已套用 prune checkpoint（疊在 packed {parent} 上）：裁減 {n} 個、翻轉 {r} 個神經元")
        model.eval()
        return model, tokenizer

    # 從 run_summary.json 讀取基礎模型
    base_model = _get_base_model_from_summary(exp_dir)
    rev = resolve_revision(base_model)   # 若該 base 在 registry 釘了版本就沿用（否則 main）

    # 載入 tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(base_model, revision=rev)
        tokenizer.pad_token = tokenizer.eos_token
    except Exception as e:
        print(f"錯誤：無法載入 tokenizer 來自 {base_model}：{e}")
        return None, None

    # 載入基礎模型
    try:
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            revision=rev,
            torch_dtype=MODEL_LOAD_CONFIG.get("torch_dtype", torch.bfloat16),
            device_map=MODEL_LOAD_CONFIG.get("device_map", "auto"),
            attn_implementation=MODEL_LOAD_CONFIG.get("attn_implementation", "eager"),
        )
    except Exception as e:
        print(f"錯誤：無法載入基礎模型 {base_model}：{e}")
        return None, None

    # prune checkpoint：只存被裁減的神經元清單，載入 base model 後套用遮罩。
    # 與 LoRA 的「base + adapter」同一個原則，見 prune_utils。
    prune_info = read_prune_checkpoint(ckpt_dir)
    if prune_info is not None:
        n, r = apply_masks(model, prune_info)
        print(f"已套用 prune checkpoint：裁減 {n} 個、翻轉 {r} 個神經元")
        model.eval()
        return model, tokenizer

    # 嘗試載入 LoRA
    try:
        model = PeftModel.from_pretrained(model, str(ckpt_dir))
        model = model.merge_and_unload()
    except Exception:
        # 如果不是 LoRA 模型，嘗試直接從 checkpoint 載入
        try:
            model = AutoModelForCausalLM.from_pretrained(
                str(ckpt_dir),
                torch_dtype=torch.bfloat16,
                device_map="auto",
                attn_implementation="eager",
            )
        except Exception as e:
            print(f"錯誤：無法載入模型權重 {ckpt_dir}：{e}")
            return None, None

    model.eval()
    return model, tokenizer
