"""
MLOps/packer.py

把 prune / prune_v2 的 checkpoint（神經元遮罩）登記成「包裝模型（packed）」。

設計原則（與 repo 一致：存 diff、不存權重）：
  packed 模型**不烘焙完整權重**，只存一張「相對原始 HF base 的平坦遮罩」
  （models/packed/<id>/pruned_neurons.json，KB 級，格式同 prune checkpoint）。
  載入時由 composing loader（neuron_probe.load_target_model / model_loader）
  載 HF base 再套遮罩，所以：可 chat、可當 prune/regroup 的底模、可遞迴再剪。

遮罩合併（遞迴 pack：某 checkpoint 的 base 指向另一個 packed）：
  每個神經元相對 base 權重只有三態 U(不動)/Z(歸零=0)/R(取負=−w)。依序套兩層後：
    Z_net = Z1 ∪ Z2                 （歸零名單聯集）
    R_net = (R1 △ R2) − Z_net       （反轉名單對稱差：兩層都反＝抵消還原；再扣掉已歸零）
  因為每個 packed 都事先 flatten 成「相對 HF base」，所以 pack 新一層只需查上一層那張
  平坦遮罩、合併一次即可，base 永遠指向最終 HF 模型。

  vector 方法另有偏移 S（激活 a→a+δ，載入時折成 bias b = δ·w）。δ 相對**底模**權重欄、在該層
  歸零/取負之前套用，bias 算好就固定（apply_masks 的順序）。第二層在已烘焙模型上編輯時：
    - 第二層的歸零/取負只改權重欄，不動第一層留下的 bias  → δ1 原封保留（即使該神經元被歸零）
    - 第二層的偏移是對「第一層後的權重」s1·w 算的        → 換算回 HF base：s1·δ2
  所以 δ_net = δ1 + s1·δ2，其中 s1 = 0（Z1）/ −1（R1）/ +1（其他）。

pack 全程只做集合運算 + 讀寫 JSON，**不載入模型、不需 GPU**。
"""
import json
import shutil
from datetime import datetime
from pathlib import Path

from model_registry import (EXPERIMENTS_DIR, REGISTRY_PATH, ROOT, best_checkpoint,  # noqa: F401
                            find_packed, load_model_registry, read_summary)
from prune_utils import read_prune_checkpoint, write_prune_checkpoint

PACKED_DIR = ROOT / "models" / "packed"
PRUNE_METHODS = {"prune", "prune_v2", "km_cos", "vector", "prune_v3", "vector_v3", "prune_v4", "vector_v4", "vector_v5"}


class PackError(Exception):
    """包裝失敗（來源不存在、不是 prune 結果、checkpoint 找不到等）。"""


def _resolve_checkpoint(exp_dir: Path, checkpoint: str | None) -> str:
    ckpt_root = exp_dir / "checkpoints"
    if not ckpt_root.exists():
        raise PackError(f"{exp_dir.name} 沒有 checkpoints/ 目錄")
    if checkpoint:
        if not (ckpt_root / checkpoint).exists():
            raise PackError(f"找不到 checkpoint：{checkpoint}（在 {exp_dir.name}）")
        return checkpoint
    best = best_checkpoint(ckpt_root)   # final > 最大編號 > emergency（單一來源）
    if best is not None:
        return best.name
    raise PackError(f"{exp_dir.name} 沒有任何可用 checkpoint")


def packed_id_for(run_id: str, checkpoint: str) -> str:
    return f"{run_id}__{checkpoint}"


def _save_registry(reg: dict) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _register(entry: dict) -> None:
    reg = load_model_registry()
    packed = [e for e in reg.get("packed", []) if e.get("id") != entry["id"]]
    packed.append(entry)
    reg["packed"] = packed
    _save_registry(reg)


def _parent_mask(base_ref: str) -> tuple[str, set, set, dict]:
    """解析某 checkpoint 的 base_model：
    - 指向另一個 packed 遮罩目錄（有 pruned_neurons.json，已平坦）→ (其 HF base, Z, R, S)
    - 否則是 HF 名稱 / 本地 HF 模型 → (base_ref, 空, 空, 空)
    S = {(層, 索引): δ}（vector 偏移；非 vector 來源為空）。"""
    p = ROOT / base_ref
    info = read_prune_checkpoint(p) if p.is_dir() else None
    if info is not None:
        return (info["base_model"], set(info["neurons"]), set(info["reversed"]),
                _shift_dict(info["shifted"]))
    return base_ref, set(), set(), {}


def _shift_dict(shifted) -> dict:
    out: dict = {}
    for l, n, d in shifted:
        out[(l, n)] = out.get((l, n), 0.0) + float(d)
    return out


def _flatten_shift(s1: dict, s2: dict, z1: set, r1: set) -> dict:
    """δ_net = δ1 + sign1·δ2（見檔頭）。sign1：第一層歸零 0、取負 −1、其他 +1。
    第一層的 δ1 不因第二層歸零/取負而改變——它在第二層執行時已是固定 bias。"""
    out = dict(s1)
    for key, d in s2.items():
        sign = 0.0 if key in z1 else (-1.0 if key in r1 else 1.0)
        out[key] = out.get(key, 0.0) + sign * d
    return {k: d for k, d in out.items() if d != 0.0}


def _flatten(z1: set, r1: set, z2: set, r2: set) -> tuple[set, set]:
    """把「先套(z1,r1)再套(z2,r2)」合併成單一平坦遮罩。見檔頭公式。"""
    z_net = set(z1) | set(z2)
    r_net = (set(r1) ^ set(r2)) - z_net
    return z_net, r_net


def _flatten_checkpoint(src: dict):
    """prune checkpoint（read_prune_checkpoint 的結果）→ 相對 HF base 的平坦遮罩。
    回傳 (hf_base, Z, R, S, (上一層 Z1, R1, S1))。"""
    hf_base, z1, r1, s1 = _parent_mask(src["base_model"])
    z_net, r_net = _flatten(z1, r1, set(src["neurons"]), set(src["reversed"]))
    s_net = _flatten_shift(s1, _shift_dict(src["shifted"]), z1, r1)
    return hf_base, z_net, r_net, s_net, (z1, r1, s1)


def flat_mask(run_id: str, checkpoint: str | None = None) -> tuple[str, set, set, dict]:
    """某 run 的 checkpoint 相對 HF base 的平坦遮罩 (hf_base, 歸零集合, 取負集合, {(層, 索引): δ})。
    不寫檔、不登記；供需要在同一個底模上切換多份編輯的呼叫端（如 dc_bot 的備用存檔）。"""
    exp_dir = EXPERIMENTS_DIR / run_id
    if not exp_dir.exists():
        raise PackError(f"找不到實驗：{run_id}")
    ckpt_name = _resolve_checkpoint(exp_dir, checkpoint)
    src = read_prune_checkpoint(exp_dir / "checkpoints" / ckpt_name)
    if src is None:
        raise PackError(f"{run_id}/{ckpt_name} 不是 prune checkpoint（沒有 pruned_neurons.json）")
    hf_base, z, r, s, _ = _flatten_checkpoint(src)
    return hf_base, z, r, s


def pack_prune_checkpoint(run_id: str, checkpoint: str | None = None,
                          force: bool = False) -> dict:
    """把某 prune run 的 checkpoint 登記成 packed 模型（平坦遮罩，不存權重）。回傳 registry entry。"""
    exp_dir = EXPERIMENTS_DIR / run_id
    if not exp_dir.exists():
        raise PackError(f"找不到實驗：{run_id}")
    summary_path = exp_dir / "run_summary.json"
    if not summary_path.exists():
        raise PackError(f"找不到 run_summary.json：{run_id}")
    method = read_summary(summary_path).get("method", "?")

    ckpt_name = _resolve_checkpoint(exp_dir, checkpoint)
    src = read_prune_checkpoint(exp_dir / "checkpoints" / ckpt_name)
    if src is None:
        raise PackError(
            f"{run_id}/{ckpt_name} 不是 prune checkpoint（沒有 pruned_neurons.json）。"
            f"方法={method}；只有 prune 系列（遮罩型）需要包裝。")

    packed_id = packed_id_for(run_id, ckpt_name)
    out_dir = PACKED_DIR / packed_id

    existing = find_packed(packed_id)
    if existing and (out_dir / "pruned_neurons.json").exists() and not force:
        print(f"包裝模型已存在，直接沿用：{packed_id}（--force 可重做）", flush=True)
        return existing

    hf_base, z_net, r_net, s_net, (z1, r1, s1) = _flatten_checkpoint(src)

    recursive = bool(z1 or r1 or s1)
    print(f"包裝 {run_id}/{ckpt_name}：HF base {hf_base}"
          + (f"（遞迴合併上一層：Z1={len(z1)} R1={len(r1)} S1={len(s1)}）" if recursive else "")
          + f" → 平坦遮罩 歸零 {len(z_net)}、取負 {len(r_net)}"
          + (f"、偏移 {len(s_net)}" if s_net else ""), flush=True)

    if out_dir.exists():
        shutil.rmtree(out_dir)   # 清掉舊的（含早期全權重烘焙殘留）
    out_dir.mkdir(parents=True, exist_ok=True)
    write_prune_checkpoint(out_dir, hf_base, z_net, r_net,
                           shifted=[(l, n, d) for (l, n), d in s_net.items()],
                           phase="packed", source_run=run_id, source_checkpoint=ckpt_name,
                           recursive=recursive)

    entry = {
        "id":                packed_id,
        "name":              str(out_dir.relative_to(ROOT)).replace("\\", "/"),
        "source_run":        run_id,
        "source_checkpoint": ckpt_name,
        "base_model":        hf_base,
        "zeroed":            len(z_net),
        "reversed":          len(r_net),
        **({"shifted": len(s_net)} if s_net else {}),
        "recursive":         recursive,
        "created_at":        datetime.now().isoformat(timespec="seconds"),
    }
    _register(entry)
    print(f"已登記 packed：{packed_id} → {entry['name']}（只存平坦遮罩，無權重）", flush=True)
    return entry
