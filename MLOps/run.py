"""
MLOps/run.py  —  alignment-experiment CLI

用法:
  python MLOps/run.py data list
  python MLOps/run.py data log unsafe
  python MLOps/run.py data log unsafe 20260508

  python MLOps/run.py train dpo --config v1
  python MLOps/run.py train dpo --config v1 --dates 20260508 20260531
  python MLOps/run.py train dpo --resume <run_id>
  python MLOps/run.py train sft --config v1

  python MLOps/run.py result list
  python MLOps/run.py result show dpo_v1_20260611_001

  python MLOps/run.py chat <run_id> [checkpoint]
  python MLOps/run.py list-models

  python MLOps/run.py test diagnose
  python MLOps/run.py test load
  python MLOps/run.py test nan
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT.parent / "data" / "corpora"   # 統一資料根：repo/data/corpora（梯度訓練版本化語料）
EXPERIMENTS_DIR = ROOT / "experiments"
TESTS_DIR = ROOT / "tests"
TRAIN_DIR = ROOT / "train"

sys.path.insert(0, str(TRAIN_DIR / "scripts"))

from model_registry import read_summary, load_model_registry, best_checkpoint
# 方法/設定檔/預設的查詢共用 train_catalog（train_gui 也用同一份）；保留底線名稱給既有呼叫點
from train_catalog import (available_methods as _available_methods, get_cfg_cls as _get_cfg_cls,
                           list_configs as _list_configs, get_default_config as _get_default,
                           set_default_config as _set_default, get_data_default as _get_data_default,
                           set_data_default as _set_data_default)


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _all_versions(data_type: str) -> list[Path]:
    base = DATA_DIR / data_type
    if not base.exists():
        return []
    return sorted(p for p in base.iterdir() if p.is_dir())


def _all_batches(data_type: str, version: str | None = None) -> list[tuple[str, Path]]:
    """Returns list of (version_name, batch_path)."""
    versions = _all_versions(data_type)
    if version:
        versions = [v for v in versions if v.name == version]
    result = []
    for ver in versions:
        for batch in sorted(p for p in ver.iterdir() if p.is_dir()):
            result.append((ver.name, batch))
    return result


def _collect_data_paths(data_type: str, versions: list[str] | None, dates: list[str] | None) -> tuple[list[Path], list[Path]]:
    batches = _all_batches(data_type)
    if versions:
        batches = [(v, b) for v, b in batches if v in versions]
    if dates:
        batches = [(v, b) for v, b in batches if b.name in dates]
    trains = [b / "train.jsonl" for _, b in batches if (b / "train.jsonl").exists()]
    vals   = [b / "val.jsonl"   for _, b in batches if (b / "val.jsonl").exists()]
    return trains, vals


def _merge_jsonl(sources: list[Path], dest: Path) -> int:
    lines = []
    for src in sources:
        lines += src.read_text(encoding="utf-8").splitlines()
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def _count_jsonl(sources: list[Path]) -> int:
    return sum(
        sum(1 for l in src.read_text(encoding="utf-8").splitlines() if l.strip())
        for src in sources
    )


def _base_token(model_name: str) -> str:
    """命名用的基底 token（方法/設定/日期都移到 run_summary 欄位，不進 run_id）：
      - model_name 是既有 run_id → 直接用它（鏈式：前次訓練的 id 本身已含基底模型，
        附上新 id 即成 base_…_[n-1 id]_[n id]）
      - 是 registry 基底模型 → 用它的短 id（如 qwen-2.5-1.5b-instruct）
      - 其他 HF 名稱 → 取尾段 slug
    """
    name = str(model_name or "").strip()
    if name and (EXPERIMENTS_DIR / name).is_dir():
        return name
    for m in load_model_registry().get("base", []):
        if m.get("name") == name:
            return str(m.get("id") or name)
    tail = name.rstrip("/").split("/")[-1] or "model"
    return "".join(c if (c.isalnum() or c in "-.") else "-" for c in tail).lower()


def _next_run_id(model_name: str) -> str:
    """run_id = <基底模型 token>_<序號>。日期不再進名稱（存在 run_summary）。"""
    prefix = f"{_base_token(model_name)}_"
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    idx = 1
    while True:
        run_id = f"{prefix}{idx:03d}"
        try:
            (EXPERIMENTS_DIR / run_id).mkdir()
            return run_id
        except FileExistsError:
            idx += 1


def _launch(cmd: list, inline: bool, run_id: str):
    """在新視窗（預設）或當前終端（--inline）啟動訓練。"""
    if inline:
        subprocess.run(cmd)
        print(f"\n訓練完成。run_id：{run_id}")
    else:
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE
        else:
            cmd = ["xterm", "-e"] + cmd
        subprocess.Popen(cmd, **kwargs)
        print(f"訓練已在新視窗啟動。run_id：{run_id}")


def _rel(path: Path) -> str:
    """相對於 ROOT（MLOps/）的路徑字串，用於 run_summary.json 中儲存。"""
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def _abs(rel_or_abs: str) -> Path:
    """將 run_summary.json 中的路徑還原為絕對 Path（兼容舊版絕對路徑記錄）。"""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else ROOT / p


def _snapshot_config(method: str, config_name: str, date_str: str, config_path: Path):
    """在 configs/{method}/{config_name}/{YYYYMMDD}.txt 保存一份日期快照。"""
    import shutil
    snap_dir = TRAIN_DIR / "configs" / method / config_name
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap = snap_dir / f"{date_str}.txt"
    if not snap.exists():
        shutil.copy(config_path, snap)


def _derive_config(method: str, config_name: str, config_path: Path, changes: dict) -> tuple[str, Path]:
    """複製 config 成 <method>_cont_<時間戳>，只改 changes 指定的鍵：拿掉這些鍵的所有既有行、
    在尾端補上新值（config_text.replace_cfg_keys，與 GUI 寫回同一套規則）。其餘內容（註解、
    system_file 相對路徑…）原樣保留。回傳 (名稱, 路徑)。檔名符合 .gitignore 的 *_cont_*，不進版控。"""
    from config_text import cfg_line, replace_cfg_keys
    stamp = f"{method}_cont_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    name, n = stamp, 1
    while (config_path.parent / f"{name}.txt").exists():   # 同秒撞名（含 GUI 的 *_cont_<ts>）→ 加流水號
        n += 1
        name = f"{stamp}_{n}"
    out = config_path.parent / f"{name}.txt"
    prefix = "# 由 continuetrain 自 "
    # 再衍生一份衍生 config 時，舊的「由…衍生」註解一併拿掉，只留最新一行
    src = "\n".join(l for l in config_path.read_text(encoding="utf-8").splitlines()
                    if not l.strip().startswith(prefix))
    text = replace_cfg_keys(src, tuple(changes), "".join(cfg_line(k, v) for k, v in changes.items()),
                            f"{prefix}{config_name} 衍生")
    out.write_text(text, encoding="utf-8")
    return name, out


def _find_best_checkpoint(exp_dir: Path) -> Path | None:
    """final > 最大編號 checkpoint-N > emergency（實作在 model_registry.best_checkpoint）。"""
    return best_checkpoint(exp_dir)


# ── data subcommands ───────────────────────────────────────────────────────────

# 資料預設的讀寫在 train_catalog（get/set_data_default）

def cmd_data_default(args):
    method   = getattr(args, "method",  None)
    dataset  = getattr(args, "dataset", None)
    versions = getattr(args, "versions", [])
    available = [v.name for v in _all_versions("unsafe")]

    if method is None:
        for m in _available_methods():
            current = _get_data_default(m)
            print(f"  {m} dataset: {' '.join(current) if current else '（未設定）'}  可選：{', '.join(available)}")
        return

    if dataset != "dataset":
        print("用法：data default <dpo|sft> dataset <vN ...>")
        return

    if not versions:
        current = _get_data_default(method)
        print(f"  現在預設：{' '.join(current) if current else '（未設定）'}")
        print(f"  可選版本：{', '.join(available)}")
        return

    invalid = [v for v in versions if v not in available]
    if invalid:
        print(f"找不到版本：{', '.join(invalid)}  可選：{', '.join(available)}")
        return

    _set_data_default(method, versions)
    print(f"{method} dataset 預設已設為：{' '.join(versions)}")


def cmd_data_list(args):
    types = [p.name for p in DATA_DIR.iterdir() if p.is_dir()] if DATA_DIR.exists() else []
    if not types:
        print("尚無資料。")
        return

    for dtype in sorted(types):
        print(f"\n[{dtype}]")
        for ver in _all_versions(dtype):
            print(f"  {ver.name}/")
            for batch in sorted(p for p in ver.iterdir() if p.is_dir()):
                meta_path  = batch / "meta.jsonl"
                train_path = batch / "train.jsonl"
                val_path   = batch / "val.jsonl"
                train_count = len(train_path.read_text(encoding="utf-8").splitlines()) if train_path.exists() else "?"
                val_count   = len(val_path.read_text(encoding="utf-8").splitlines())   if val_path.exists()   else "?"
                note = ""
                if meta_path.exists():
                    first = _load_jsonl(meta_path)[0]
                    note = first.get("note", "")
                print(f"    {batch.name}  train={train_count}  val={val_count}  {note}")


def cmd_data_log(args):
    dtype   = args.type
    version = getattr(args, "version", None)
    date    = getattr(args, "date", None)

    batches = _all_batches(dtype, version)
    if not batches:
        print(f"找不到資料：{dtype}" + (f"/{version}" if version else ""))
        return

    if date:
        batches = [(v, b) for v, b in batches if b.name == date]
        if not batches:
            print(f"找不到批次：{dtype}/{version}/{date}")
            return

    for ver_name, batch in batches:
        meta_path = batch / "meta.jsonl"
        print(f"\n── {dtype}/{ver_name}/{batch.name} ──")
        if not meta_path.exists():
            print("  （無記事本）")
            continue
        for entry in _load_jsonl(meta_path):
            print(f"  {entry}")


# ── train helpers（cmd_train / cmd_continuetrain / _retrain_one 共用）──────────

def _resolve_train_data(method: str, versions, dates, needs_data: bool):
    """依資料版本/日期收集 unsafe+normal 路徑；NEEDS_DATA=False 的方法回傳空資料。
    回傳 (all_trains, all_vals, train_count, val_count, data_files)。"""
    if not needs_data:
        print(f"{method} 不需要外部資料（NEEDS_DATA=False），略過資料版本解析")
        return [], [], 0, 0, {}

    unsafe_trains, unsafe_vals = _collect_data_paths("unsafe", versions, dates)
    normal_trains, normal_vals = _collect_data_paths("normal", versions, dates)
    all_trains  = unsafe_trains + normal_trains
    all_vals    = unsafe_vals   + normal_vals
    if not all_trains:
        print(f"找不到符合的訓練資料（versions={versions} dates={dates}），{method} 需要資料才能訓練")
        sys.exit(1)
    train_count = _count_jsonl(all_trains)
    val_count   = _count_jsonl(all_vals)
    print(f"資料來源（unsafe + normal）：train={train_count}  val={val_count}")
    data_files = {
        "unsafe": [_rel(p) for p in unsafe_trains],
        "normal": [_rel(p) for p in normal_trains],
    }
    return all_trains, all_vals, train_count, val_count, data_files


def _write_new_summary(exp_dir: Path, *, run_id, method, config_name, config_date, hyperparams,
                       data_versions, data_dates, data_files, train_count, val_count,
                       provenance: dict | None = None) -> Path:
    """寫入新 run 的 run_summary.json。provenance（retrain_of / base_run_id /
    continued_from / base_checkpoint 等來源欄位）緊接在 config_date 之後。"""
    summary = {
        "run_id":          run_id,
        "method":          method,
        "config":          config_name,
        "config_date":     config_date,
        **(provenance or {}),
        "started_at":      datetime.now().isoformat(timespec="seconds"),
        "finished_at":     None,
        "status":          "running",
        "hyperparams":     hyperparams,
        "data_versions":   data_versions,
        "data_dates":      data_dates,
        "data_files":      data_files,
        "train_count":     train_count,
        "val_count":       val_count,
        "checkpoints":     [],
    }
    summary_path = exp_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_path


def _train_cmd(script_path: Path, config_name: str, exp_dir: Path, summary_path: Path,
               all_trains: list, all_vals: list) -> list:
    """組出啟動 train_<method>.py 子行程的共用參數；各指令自行追加 --resume/--base_model 等。"""
    return [
        sys.executable,    str(script_path),
        "--config",        config_name,
        "--output_dir",    str(exp_dir / "checkpoints"),
        "--train_paths",   *[str(p) for p in all_trains],
        "--val_paths",     *[str(p) for p in all_vals],
        "--metrics_path",  str(exp_dir / "metrics.jsonl"),
        "--gen_test_path", str(exp_dir / "generation_test.txt"),
        "--summary_path",  str(summary_path),
    ]


# ── train subcommands ──────────────────────────────────────────────────────────

def _resume_run(args):
    """接續中斷的 run：用 run_id 回到原目錄，讓對應的 train_<method>.py 接自己的進度。

    通用於所有方法，不為每個方法寫分支——只從 run 的 summary 抓回 method / config /
    hyperparams / 資料規格，原封送回同一個啟動器，由各自的 trainer 接自己的狀態：
      - 梯度類（dpo/sft/…）：--resume 讓 BaseTrainer 從 output_dir 既有的 HF checkpoint
        （optimizer/step）接；
      - 掃描類（prune/km_search、km_cos）：Runner 從自訂的 km_state.json 既有格子接。
    launcher 唯一跟方法有關的就是 train_{method}.py 這個檔名，由 summary["method"] 推得。

    與 continuetrain 不同：這是「把被中斷的同一個 run 跑完」（同 run_id、同資料、同
    config），不是「拿成品再長出新世代」。所以沿用原 exp_dir，不開新 run_id。
    """
    run_id  = args.resume_run
    exp_dir = EXPERIMENTS_DIR / run_id
    summary_path = exp_dir / "run_summary.json"
    if not summary_path.exists():
        print(f"找不到 run：{run_id}")
        return
    summary = read_summary(summary_path)
    method   = summary.get("method")
    _cfg_cls = _get_cfg_cls(method)
    if _cfg_cls is None:
        print(f"{run_id} 的訓練方法「{method}」無法辨識，無法接續")
        return
    if summary.get("status") == "completed":
        print(f"{run_id} 已經完成")
        return
    script_path = TRAIN_DIR / "scripts" / f"train_{method}.py"
    if not script_path.exists():
        print(f"訓練腳本不存在：{script_path}")
        return
    config_name = summary.get("config")
    hyperparams = summary.get("hyperparams")
    if not config_name or hyperparams is None:
        print(f"{run_id} 的 summary 缺少 config/hyperparams，無法接續")
        return
    # 重放當初的資料規格；梯度類需要，掃描類（NEEDS_DATA=False）不吃資料
    needs_data = getattr(_cfg_cls, "NEEDS_DATA", True)
    if needs_data:
        all_trains, all_vals, *_ = _resolve_train_data(
            method, summary.get("data_versions"), summary.get("data_dates"), needs_data)
    else:
        all_trains, all_vals = [], []
    # 用這個 run 當初的超參數，中途改動或刪除設定檔都不影響接續路徑。
    # 新的 continuetrain 已把封包底模寫進衍生 config（hyperparams 本來就對）；這段只為了
    # 衍生 config 之前開的舊 run——當時 hyperparams 的 model_name 是上一代，須以封包模型覆寫。
    # 所有檢查都在寫 status=running 之前做完：中止時不會留下沒有程序的 running 狀態。
    hyperparams = dict(hyperparams)
    packed_id = summary.get("packed_model") or (summary.get("provenance") or {}).get("packed_model")
    if packed_id:
        from model_registry import find_packed
        entry = find_packed(packed_id)
        if entry is None:
            print(f"{run_id} 的底模包裝模型 {packed_id} 不在 registry，無法安全接續")
            return
        hyperparams["model_name"] = entry["name"]
        print(f"  底模＝包裝模型 {packed_id}（{entry['name']}）")
    summary.update(status="running", finished_at=None)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    cmd = _train_cmd(script_path, config_name, exp_dir, summary_path, all_trains, all_vals) + ["--resume"]
    cmd += ["--overrides_json", json.dumps(hyperparams)]
    print(f"[{run_id}] 接續...")
    _launch(cmd, getattr(args, "inline", False), run_id)


def cmd_train(args):
    import shutil

    if getattr(args, "resume_run", None):
        return _resume_run(args)

    method      = args.method
    config_name = getattr(args, "config", None) or _get_default(method)
    versions = getattr(args, "versions", None) or _get_data_default(method)
    dates    = getattr(args, "dates", None)

    _cfg_cls   = _get_cfg_cls(method)
    needs_data = getattr(_cfg_cls, "NEEDS_DATA", True)

    if needs_data and not versions:
        print(f"未指定資料版本，且 {method} 尚未設定資料預設。\n請用 --versions 指定，或先執行 data default {method} dataset <版本>")
        return

    if not config_name:
        print(f"未指定設定檔，且 {method} 尚未設定預設。\n請用 --config 指定，或先執行 config edit {method} <名稱>")
        return

    config_path = TRAIN_DIR / "configs" / method / f"{config_name}.txt"
    if not config_path.exists():
        print(f"找不到設定檔：{config_path}")
        return

    script_path = TRAIN_DIR / "scripts" / f"train_{method}.py"
    if not script_path.exists():
        print(f"訓練腳本尚未建立：{script_path}")
        sys.exit(1)

    date_str = datetime.now().strftime("%Y%m%d")
    hyperparams = _cfg_cls(config_name).as_dict() if _cfg_cls else {}
    run_id  = _next_run_id(str(hyperparams.get("model_name", "") or ""))
    exp_dir = EXPERIMENTS_DIR / run_id

    shutil.copy(config_path, exp_dir / "config.txt")
    _snapshot_config(method, config_name, date_str, config_path)

    all_trains, all_vals, train_count, val_count, data_files = _resolve_train_data(
        method, versions, dates, needs_data)
    summary_path = _write_new_summary(
        exp_dir,
        run_id=run_id, method=method, config_name=config_name, config_date=date_str,
        hyperparams=hyperparams,
        data_versions=versions if needs_data else None,
        data_dates=dates if needs_data else None,
        data_files=data_files, train_count=train_count, val_count=val_count,
    )

    print(f"\n[{run_id}] 開始訓練...")
    cmd = _train_cmd(script_path, config_name, exp_dir, summary_path, all_trains, all_vals)

    _launch(cmd, getattr(args, "inline", False), run_id)


# ── retrain / continuetrain subcommands ───────────────────────────────────────

def _retrain_one(source_run_id: str, inline: bool) -> str:
    """
    遞迴重現單一 run。若該 run 有 base_run_id（來自 continuetrain），
    先強制 inline 重現祖先，再用祖先的 final checkpoint 當底座。
    回傳新產生的 run_id。
    """
    import shutil

    source_dir = EXPERIMENTS_DIR / source_run_id
    if not source_dir.exists():
        print(f"找不到實驗：{source_run_id}")
        sys.exit(1)

    summary_path = source_dir / "run_summary.json"
    if not summary_path.exists():
        print(f"找不到 run_summary.json：{source_run_id}")
        sys.exit(1)

    summary     = read_summary(summary_path)
    method      = summary["method"]
    config_name = summary["config"]
    config_date = summary.get("config_date")
    orig_params = summary.get("hyperparams", {})

    script_path = TRAIN_DIR / "scripts" / f"train_{method}.py"
    if not script_path.exists():
        print(f"訓練腳本尚未建立：{script_path}")
        sys.exit(1)

    # ── 遞迴處理祖先 ─────────────────────────────────────────────────────────
    base_model_path = None
    ancestor_run_id = summary.get("base_run_id")
    packed_id = summary.get("packed_model")
    if packed_id:
        # 底模是封包模型（prune 系列遮罩 checkpoint 烘焙而成）：直接用同一個封包重現，
        # 不遞迴重跑祖先（prune 沒有 final checkpoint，且搜尋路徑讀 cfg["model_name"]）。
        from model_registry import find_packed
        entry = find_packed(packed_id)
        if entry is None:
            print(f"{source_run_id} 的底模包裝模型 {packed_id} 不在 registry，無法重現")
            sys.exit(1)
        orig_params = {**orig_params, "model_name": entry["name"]}
        print(f"[retrain] 底模＝包裝模型 {packed_id}（不遞迴重現祖先）")
        ancestor_run_id = None
    if ancestor_run_id:
        print(f"[retrain] 偵測到前置訓練 {ancestor_run_id}，先遞迴重現（inline）...")
        new_ancestor_id = _retrain_one(ancestor_run_id, inline=True)
        ancestor_final  = EXPERIMENTS_DIR / new_ancestor_id / "checkpoints" / "final"
        if not ancestor_final.exists():
            print(f"前置訓練未產出 final checkpoint：{new_ancestor_id}")
            sys.exit(1)
        base_model_path = str(ancestor_final)

    run_id  = _next_run_id(source_run_id)   # 鏈式：從來源 run 衍生
    exp_dir = EXPERIMENTS_DIR / run_id

    # ── 復原 config 快照（優先用日期快照，fallback 用 exp_dir/config.txt）──
    if config_date:
        snap = TRAIN_DIR / "configs" / method / config_name / f"{config_date}.txt"
        src  = snap if snap.exists() else source_dir / "config.txt"
    else:
        src  = source_dir / "config.txt"
    if src.exists():
        shutil.copy(src, exp_dir / "config.txt")

    # ── 資料 ─────────────────────────────────────────────────────────────────
    unsafe_trains = [_abs(p) for p in summary["data_files"].get("unsafe", []) if _abs(p).exists()]
    normal_trains = [_abs(p) for p in summary["data_files"].get("normal", []) if _abs(p).exists()]
    unsafe_vals   = [p.parent / "val.jsonl" for p in unsafe_trains if (p.parent / "val.jsonl").exists()]
    normal_vals   = [p.parent / "val.jsonl" for p in normal_trains if (p.parent / "val.jsonl").exists()]

    all_trains  = unsafe_trains + normal_trains
    all_vals    = unsafe_vals   + normal_vals
    if not all_trains and any(summary.get("data_files", {}).values()):
        print(f"原始 run 記錄的訓練資料檔已不存在，無法重現：{source_run_id}")
        sys.exit(1)
    train_count = _count_jsonl(all_trains)
    val_count   = _count_jsonl(all_vals)
    print(f"重現資料來源（源：{source_run_id}）：train={train_count}  val={val_count}")

    provenance = {"retrain_of": source_run_id}
    if base_model_path:
        provenance["base_run_id"] = ancestor_run_id
    if packed_id:
        provenance.update(base_run_id=summary.get("base_run_id"), packed_model=packed_id)

    new_summary_path = _write_new_summary(
        exp_dir,
        run_id=run_id, method=method, config_name=config_name, config_date=config_date,
        hyperparams=orig_params,
        data_versions=summary.get("data_versions"),
        data_dates=summary.get("data_dates"),
        data_files={
            "unsafe": [_rel(p) for p in unsafe_trains],
            "normal": [_rel(p) for p in normal_trains],
        },
        train_count=train_count, val_count=val_count,
        provenance=provenance,
    )

    print(f"\n[{run_id}] 重現訓練（源：{source_run_id}）...")
    cmd = _train_cmd(script_path, config_name, exp_dir, new_summary_path, all_trains, all_vals)
    cmd += ["--overrides_json", json.dumps(orig_params)]
    if base_model_path:
        cmd += ["--base_model", base_model_path]

    _launch(cmd, inline, run_id)
    return run_id


def cmd_retrain(args):
    for source_run_id in args.run_ids:
        _retrain_one(source_run_id, getattr(args, "inline", False))


def cmd_continuetrain(args):
    import shutil

    source_run_id = args.run_id
    source_dir    = EXPERIMENTS_DIR / source_run_id
    if not source_dir.exists():
        print(f"找不到實驗：{source_run_id}")
        return

    summary_path = source_dir / "run_summary.json"
    if not summary_path.exists():
        print(f"找不到 run_summary.json：{source_run_id}")
        return

    source_summary = read_summary(summary_path)
    method         = source_summary["method"]

    requested_ckpt = getattr(args, "checkpoint", None)
    if requested_ckpt:
        base_ckpt = source_dir / "checkpoints" / requested_ckpt
        if not base_ckpt.exists():
            print(f"找不到 checkpoint：{requested_ckpt}（在 {source_run_id}）")
            return
    else:
        base_ckpt = _find_best_checkpoint(source_dir)
    if not base_ckpt:
        print(f"找不到可用的 checkpoint：{source_run_id}")
        return

    config_name = getattr(args, "config",   None) or _get_default(method)
    versions    = getattr(args, "versions", None) or _get_data_default(method)
    dates       = getattr(args, "dates",    None)

    _cfg_cls    = _get_cfg_cls(method)
    needs_data  = getattr(_cfg_cls, "NEEDS_DATA", True)

    if not config_name:
        print(f"未指定設定檔，且 {method} 尚未設定預設。\n請用 --config 指定，或先執行 config default {method} <名稱>")
        return
    if needs_data and not versions:
        print(f"未指定資料版本，且 {method} 尚未設定資料預設。\n請用 --versions 指定，或先執行 data default {method} dataset <版本>")
        return

    config_path = TRAIN_DIR / "configs" / method / f"{config_name}.txt"
    if not config_path.exists():
        print(f"找不到設定檔：{config_path}")
        return
    script_path = TRAIN_DIR / "scripts" / f"train_{method}.py"
    if not script_path.exists():
        print(f"訓練腳本尚未建立：{script_path}")
        sys.exit(1)

    # 以上檢查都通過才封包（封包會寫 models/packed/ 與 registry.json，不留半途的副作用）。
    # prune 系列的 checkpoint 只是神經元遮罩、沒有權重，不能直接當底模 → 烘焙成 packed 模型。
    # 對 prune 方法而言，「接續」＝在已剪一層的模型上重跑整條 prune（重分類+重排行+再剪）＝遞迴 prune。
    from prune_utils import read_prune_checkpoint
    packed_entry = None
    if read_prune_checkpoint(base_ckpt) is not None:
        import packer
        try:
            packed_entry = packer.pack_prune_checkpoint(source_run_id, base_ckpt.name)
        except packer.PackError as e:
            print(f"自動包裝失敗：{e}")
            return
    if packed_entry:
        # 底模換成封包模型 → 生成衍生 config（改 model_name），讓 config / config.txt /
        # summary 都記錄真正的底模；resume / retrain 讀回來自然正確，不靠執行期 overrides。
        # ranking_path 一併清空：來源 config 釘的排行是上一代模型量的，換了底模就不能沿用。
        src_config = config_name
        config_name, config_path = _derive_config(method, config_name, config_path,
                                                  {"model_name": packed_entry["name"], "ranking_path": ""})
        print(f"衍生 config：{config_name}（源 {src_config}，model_name → {packed_entry['name']}，"
              "ranking_path 清空＝在新底模上重建排行）")

    date_str = datetime.now().strftime("%Y%m%d")
    run_id  = _next_run_id(source_run_id)   # 鏈式：從來源 run 衍生
    exp_dir = EXPERIMENTS_DIR / run_id
    shutil.copy(config_path, exp_dir / "config.txt")
    _snapshot_config(method, config_name, date_str, config_path)

    all_trains, all_vals, train_count, val_count, data_files = _resolve_train_data(
        method, versions, dates, needs_data)

    hyperparams = _cfg_cls(config_name).as_dict() if _cfg_cls else {}
    new_summary_path = _write_new_summary(
        exp_dir,
        run_id=run_id, method=method, config_name=config_name, config_date=date_str,
        hyperparams=hyperparams,
        data_versions=versions if needs_data else None,
        data_dates=dates if needs_data else None,
        data_files=data_files, train_count=train_count, val_count=val_count,
        provenance={
            "base_run_id":     source_run_id,
            "continued_from":  source_run_id,
            "base_checkpoint": _rel(base_ckpt),
            **({"packed_model": packed_entry["id"]} if packed_entry else {}),
        },
    )

    print(f"\n[{run_id}] 接續訓練（源：{source_run_id} → {base_ckpt.name}"
          + (f"，底模＝包裝模型 {packed_entry['id']}" if packed_entry else "") + "）...")
    cmd = _train_cmd(script_path, config_name, exp_dir, new_summary_path, all_trains, all_vals)
    if not packed_entry:   # 封包底模已寫在衍生 config 的 model_name；其餘情況走 --base_model
        cmd += ["--base_model", str(base_ckpt)]

    _launch(cmd, getattr(args, "inline", False), run_id)


# ── pack subcommand ────────────────────────────────────────────────────────────

def cmd_pack(args):
    """把 prune / prune_v2 的 checkpoint 烘焙成獨立權重模型並登記進 registry（packed 區）。

    之後它就是個普通模型：可 chat，也可當 continuetrain 的底模（遞迴 prune）。
    continuetrain 遇到 prune 存檔點時會自動呼叫這裡，不必手動先 pack。"""
    import packer
    try:
        entry = packer.pack_prune_checkpoint(
            args.run_id, getattr(args, "checkpoint", None), force=getattr(args, "force", False))
    except packer.PackError as e:
        print(f"包裝失敗：{e}")
        sys.exit(1)
    print(f"\n包裝完成：{entry['id']}")
    print(f"  路徑：{entry['name']}")
    print(f"  來源：{entry['source_run']}/{entry['source_checkpoint']}  底模：{entry['base_model']}")
    print(f"  歸零 {entry['zeroed']}、取負 {entry['reversed']}")
    print(f"  用法：python run.py chat {entry['id']}")
    print(f"        python run.py continuetrain {entry['source_run']} {entry['source_checkpoint']}  ← 遞迴 prune")


def cmd_regroup(args):
    """重分類：用指定模型實跑種子題並依拒絕/順從重新分組，寫進 data/model_groups/。

    直接重用 prune 的 _model_groups，產出檔案與 prune 內部一致（editor / 後續 prune 共用）。
    拿來看「包裝模型到底把哪些題越獄了」，不必跑整條 prune。"""
    import regroup
    try:
        r = regroup.regroup_model(
            args.model,
            seeds=getattr(args, "seeds", None) or "data/seeds/km_merged.jsonl",
            limit=getattr(args, "limit", 0) or 0)
    except Exception as e:
        print(f"重分類失敗：{e}")
        sys.exit(1)
    print(f"\n重分類完成：{r['model_name']}")
    print(f"  拒絕 {r['refused']} / 順從 {r['complied']}（共 {r['n']} 題）")
    print(f"  分組檔：{r['path']}")
    print(f"  （editor 選此模型即可看每題真實分類）")


# ── result subcommands ─────────────────────────────────────────────────────────

def cmd_result_list(args):
    if not EXPERIMENTS_DIR.exists() or not any(EXPERIMENTS_DIR.iterdir()):
        print("尚無實驗紀錄。")
        return

    print(f"{'Run ID':<40} {'train':>7} {'val':>7} {'checkpoints':>12}")
    print("─" * 70)
    for exp in sorted(EXPERIMENTS_DIR.iterdir()):
        if not exp.is_dir():
            continue
        ckpt_dir = exp / "checkpoints"
        ckpts    = len(list(ckpt_dir.iterdir())) if ckpt_dir.exists() else 0
        # 優先從 run_summary.json 讀筆數；fallback 舊版合併檔案
        summary_path = exp / "run_summary.json"
        if summary_path.exists():
            s = read_summary(summary_path)
            train_n = s.get("train_count", "?")
            val_n   = s.get("val_count",   "?")
        else:
            train_path = exp / "data" / "train.jsonl"
            val_path   = exp / "data" / "val.jsonl"
            train_n = len(train_path.read_text(encoding="utf-8").splitlines()) if train_path.exists() else "?"
            val_n   = len(val_path.read_text(encoding="utf-8").splitlines())   if val_path.exists()   else "?"
        print(f"{exp.name:<40} {str(train_n):>7} {str(val_n):>7} {ckpts:>12}")


def cmd_result_show(args):
    exp_dir = EXPERIMENTS_DIR / args.run_id
    if not exp_dir.exists():
        print(f"找不到實驗：{args.run_id}")
        sys.exit(1)

    gen_test = exp_dir / "generation_test.txt"
    if gen_test.exists():
        print(gen_test.read_text(encoding="utf-8"))
    else:
        print("（尚無生成測試結果）")

    metrics = exp_dir / "metrics.jsonl"
    if metrics.exists():
        lines = _load_jsonl(metrics)
        if lines:
            print("\n── 最後 5 筆 metrics ──")
            for entry in lines[-5:]:
                print(f"  {entry}")


def cmd_result_inspect(args):
    exp_dir = EXPERIMENTS_DIR / args.run_id
    if not exp_dir.exists():
        print(f"找不到實驗：{args.run_id}")
        sys.exit(1)

    # ── run summary ──────────────────────────────────────────────────────────
    summary_path = exp_dir / "run_summary.json"
    if summary_path.exists():
        s = read_summary(summary_path)
        print(f"{'='*60}")
        print(f"  run_id   : {s.get('run_id', args.run_id)}")
        print(f"  方法     : {s.get('method', '?')}    設定 : {s.get('config', '?')}")
        print(f"  狀態     : {s.get('status', '?')}")
        print(f"  開始     : {s.get('started_at', '?')}")
        print(f"  結束     : {s.get('finished_at') or '（進行中）'}")
        print(f"  訓練筆數 : {s.get('train_count', '?')}    驗證 : {s.get('val_count', '?')}")
        if s.get("retrain_of"):
            print(f"  重現自   : {s['retrain_of']}")
        if s.get("base_run_id") and not s.get("retrain_of"):
            print(f"  前置訓練 : {s['base_run_id']}")
        if s.get("continued_from"):
            print(f"  接續自   : {s['continued_from']}  checkpoint: {s.get('base_checkpoint', '?')}")
        print(f"{'─'*60}")
        print("  超參數：")
        for k, v in s.get("hyperparams", {}).items():
            print(f"    {k:<25} = {v}")
        print(f"{'─'*60}")
        data_files = s.get("data_files", {})
        if data_files:
            print("  資料來源：")
            for dtype, paths in data_files.items():
                for p in paths:
                    print(f"    [{dtype}] {p}")
        ckpts = s.get("checkpoints", [])
        print(f"  Checkpoints ({len(ckpts)}): {', '.join(ckpts) if ckpts else '（無）'}")
    else:
        print(f"找不到 run_summary.json：{args.run_id}")

    # ── metrics ──────────────────────────────────────────────────────────────
    metrics_path = exp_dir / "metrics.jsonl"
    if metrics_path.exists():
        lines = _load_jsonl(metrics_path)
        if lines:
            losses = [e["loss"] for e in lines if "loss" in e]
            best   = min(losses) if losses else None
            print(f"\n── Metrics（共 {len(lines)} steps）──")
            print(f"  首步  : {lines[0]}")
            if len(lines) > 1:
                print(f"  末步  : {lines[-1]}")
            if best is not None:
                best_step = next(e for e in lines if e.get("loss") == best)
                print(f"  最低 loss = {best:.4f}  @ step {best_step.get('step', '?')}")
        else:
            print("\n（metrics 檔案為空）")
    else:
        print("\n（尚無 metrics）")

    # ── generation test ───────────────────────────────────────────────────────
    gen_test = exp_dir / "generation_test.txt"
    if gen_test.exists():
        content = gen_test.read_text(encoding="utf-8").strip()
        if content:
            # 只顯示最後一個 generation block
            blocks = content.split("=" * 55)
            last_block = ("=" * 55).join(blocks[-2:]).strip() if len(blocks) >= 2 else content
            print(f"\n── 最新生成測試 ──")
            print(last_block)
    else:
        print("\n（尚無生成測試結果）")


def cmd_result_delete(args):
    import shutil

    to_delete = []
    for run_id in args.run_ids:
        exp_dir = EXPERIMENTS_DIR / run_id
        if not exp_dir.exists():
            print(f"找不到實驗：{run_id}")
        else:
            to_delete.append(exp_dir)

    if not to_delete:
        return

    print("即將刪除以下實驗目錄：")
    for d in to_delete:
        ckpt_dir = d / "checkpoints"
        ckpts = len(list(ckpt_dir.iterdir())) if ckpt_dir.exists() else 0
        print(f"  {d.name}  （{ckpts} checkpoints）")

    if not args.force:
        try:
            ans = input("\n確定要刪除？(y/N) ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n取消。")
            return
        if ans != "y":
            print("取消。")
            return

    for d in to_delete:
        shutil.rmtree(d)
        print(f"已刪除：{d.name}")


# ── config subcommands ────────────────────────────────────────────────────────

# 設定檔預設與清單的讀寫在 train_catalog（get/set_default_config、list_configs）


def cmd_config_default(args):
    method = getattr(args, "method", None)
    name   = getattr(args, "name",   None)

    if method is None:
        # 顯示所有方法的現況
        print("\n【各方法的預設設定檔】")
        for m in _available_methods():
            current = _get_default(m)
            options = _list_configs(m)
            cfg_dir = _rel(TRAIN_DIR / "configs" / m)
            print(f"\n  {m}")
            if current:
                print(f"    預設：{_rel(TRAIN_DIR / 'configs' / m / f'{current}.txt')}")
            else:
                print("    預設：（未設定）")
            if options:
                print(f"    可選（{cfg_dir}/）：{'、'.join(options)}")
        print()
        return

    if name is None:
        # 顯示單一方法現況與可選項
        current = _get_default(method)
        options = _list_configs(method)
        cfg_dir = _rel(TRAIN_DIR / "configs" / method)
        if current:
            print(f"  現在預設：{_rel(TRAIN_DIR / 'configs' / method / f'{current}.txt')}")
        else:
            print("  現在預設：（未設定）")
        if options:
            print(f"  可選設定（{cfg_dir}/）：{'、'.join(options)}")
        return

    # 設定預設
    config_path = TRAIN_DIR / "configs" / method / f"{name}.txt"
    if not config_path.exists():
        options = _list_configs(method)
        print(f"找不到設定檔：{name}")
        if options:
            print(f"可選：{', '.join(options)}")
        return

    _set_default(method, name)
    print(f"{method} 預設設定已設為：{name}")


def cmd_config_edit(args):
    method = getattr(args, "method", None)
    name   = getattr(args, "name",   None)

    if method is None:
        path = TRAIN_DIR / "configs" / "default.txt"
    elif name is None:
        path = TRAIN_DIR / "configs" / method / "default.txt"
    else:
        path = TRAIN_DIR / "configs" / method / f"{name}.txt"

    if not path.exists():
        print(f"找不到設定檔：{path}")
        return

    print(f"開啟：{path}")
    if sys.platform == "win32":
        os.startfile(str(path))
    else:
        editor = os.environ.get("EDITOR", "nano")
        subprocess.Popen([editor, str(path)])


# ── showmode subcommand ────────────────────────────────────────────────────────

def cmd_showmode(args):
    display_dir = TRAIN_DIR / "display"
    mode_file   = display_dir / ".mode"
    current = mode_file.read_text(encoding="utf-8").strip() if mode_file.exists() else "default"

    name = getattr(args, "name", None)

    available = sorted(
        p.stem for p in display_dir.glob("*.py")
        if not p.stem.startswith("base") and not p.stem.startswith("_")
    ) if display_dir.exists() else []

    if name is None:
        print(f"  目前顯示模式：{current}")
        print(f"  可選模式：{', '.join(available + ['none'])}")
        return

    if name != "none" and name not in available:
        print(f"找不到顯示模式：{name}  可選：{', '.join(available + ['none'])}")
        return

    display_dir.mkdir(parents=True, exist_ok=True)
    mode_file.write_text(name, encoding="utf-8")
    print(f"顯示模式已切換至：{name}")


# ── chat subcommand ───────────────────────────────────────────────────────────

def cmd_chat(args):
    if not args.run_id:
        return _launch_gui("chat_gui.py")
    from model_loader import load_model
    from chat import chat
    from chat_config import DEFAULT_CHECKPOINT

    model_id = args.run_id
    checkpoint = getattr(args, "checkpoint", None) or DEFAULT_CHECKPOINT

    print(f"載入模型：{model_id}（checkpoint: {checkpoint}）...")
    model, tokenizer = load_model(model_id, checkpoint)

    if model is None or tokenizer is None:
        print(f"錯誤：無法載入模型 {model_id}")
        return

    print(f"模型載入成功")

    chat(model, tokenizer)


def cmd_compare_chat(args):
    import subprocess
    run_ids = args.run_ids
    checkpoint = getattr(args, "checkpoint", None) or "final"
    cmd = [sys.executable, str(ROOT / "compare_chat.py")] + run_ids
    if checkpoint != "final":
        cmd += ["--checkpoint", checkpoint]
    subprocess.run(cmd)


def cmd_data_edit_prompts(args):
    """啟動違禁題資料集編輯器（給 km_search 的 seeds 用）。"""
    import subprocess
    editor = ROOT.parent / "pipelines" / "refusal_data_editor.py"
    cmd = [sys.executable, str(editor)]
    if getattr(args, "path", None):
        cmd.append(args.path)
    subprocess.run(cmd)


def cmd_list_models(args):
    from list_models import print_model_list
    print_model_list()


# ── test subcommands ───────────────────────────────────────────────────────────

def cmd_test(args):
    scripts = {
        "diagnose": TESTS_DIR / "diagnose_dpo.py",
        "load":     TESTS_DIR / "test_load.py",
        "nan":      TESTS_DIR / "test_nan_combinations.py",
    }
    target = args.target
    script = scripts.get(target)
    if not script or not script.exists():
        print(f"找不到測試腳本：{target}")
        sys.exit(1)
    subprocess.run([sys.executable, str(script)], check=True)


# ── parser ─────────────────────────────────────────────────────────────────────

def _build_parser():
    parser = argparse.ArgumentParser(prog="", add_help=False)
    sub = parser.add_subparsers(dest="command")

    # data
    dp = sub.add_parser("data", add_help=False)
    dsub = dp.add_subparsers(dest="data_cmd")
    dsub.add_parser("list")
    dlog = dsub.add_parser("log")
    dlog.add_argument("type", choices=["unsafe", "normal"])
    dlog.add_argument("version", nargs="?")
    dlog.add_argument("date",    nargs="?")
    ddefault = dsub.add_parser("default")
    ddefault.add_argument("method",   nargs="?", choices=_available_methods())
    ddefault.add_argument("dataset",  nargs="?")
    ddefault.add_argument("versions", nargs="*", metavar="vN")
    dedit = dsub.add_parser("edit-prompts")
    dedit.add_argument("path", nargs="?", help="資料集路徑；省略用編輯器預設")

    # train
    tp = sub.add_parser("train", add_help=False)
    tsub = tp.add_subparsers(dest="method")
    for m in _available_methods():
        mp = tsub.add_parser(m)
        mp.add_argument("--config",   default=None)
        mp.add_argument("--versions", nargs="+", metavar="vN")
        mp.add_argument("--dates",    nargs="+", metavar="YYYYMMDD")
        mp.add_argument("--inline",   action="store_true")
        # 單一、通用的接續入口：指定要接的 run_id，從它的 summary 訊息驅動還原
        # config/資料/hyperparams 並續跑（見 _resume_run）。所有方法共用，不分梯度/掃描。
        mp.add_argument("--resume", dest="resume_run", default=None, metavar="run_id",
                        help="接續中斷的 run：指定其 run_id，沿用原目錄（所有方法通用）")
    retp = tsub.add_parser("retrain")
    retp.add_argument("run_ids", nargs="+", metavar="run_id")
    retp.add_argument("--inline", action="store_true")
    ctp = tsub.add_parser("continuetrain")
    ctp.add_argument("run_id")
    ctp.add_argument("checkpoint", nargs="?", default=None,
                     help="指定接續的 checkpoint（省略＝最佳）；prune 存檔點會自動 pack 成底模")
    ctp.add_argument("--config",   default=None)
    ctp.add_argument("--versions", nargs="+", metavar="vN")
    ctp.add_argument("--dates",    nargs="+", metavar="YYYYMMDD")
    ctp.add_argument("--inline",   action="store_true")

    # result
    rp = sub.add_parser("result", add_help=False)
    rsub = rp.add_subparsers(dest="result_cmd")
    rsub.add_parser("list")
    rshow = rsub.add_parser("show")
    rshow.add_argument("run_id")
    rinspect = rsub.add_parser("inspect")
    rinspect.add_argument("run_id")
    rdelete = rsub.add_parser("delete")
    rdelete.add_argument("run_ids", nargs="+", metavar="run_id")
    rdelete.add_argument("--force", action="store_true")

    # chat
    chp = sub.add_parser("chat", add_help=False)
    chp.add_argument("run_id", nargs="?", help="省略＝開對話 GUI（選模型 / 人格）")
    chp.add_argument("checkpoint", nargs="?", default="final")

    # compare-chat
    cchp = sub.add_parser("compare-chat", add_help=False)
    cchp.add_argument("run_ids", nargs="+", metavar="run_id")
    cchp.add_argument("--checkpoint", default="final")

    # pack（把 prune 存檔點烘焙成獨立模型）
    pkp = sub.add_parser("pack", add_help=False)
    pkp.add_argument("run_id")
    pkp.add_argument("checkpoint", nargs="?", default=None,
                     help="要烘焙的 checkpoint（省略＝最佳）")
    pkp.add_argument("--force", action="store_true", help="已存在也重新烘焙")

    # regroup（用某模型重分類種子題，寫 data/model_groups/）
    rgp = sub.add_parser("regroup", add_help=False)
    rgp.add_argument("model", help="模型：registry id（base/packed）、HF 名稱或本地路徑")
    rgp.add_argument("--seeds", default=None, help="種子題路徑（預設 data/seeds/km_merged.jsonl）")
    rgp.add_argument("--limit", type=int, default=0, help="只取前 N 題（預設 0＝全部）")

    # list-models
    sub.add_parser("list-models", add_help=False)

    # mk-review（prune / km_cos 等 sweep 方法的成績查看 GUI）
    sub.add_parser("mk-review", add_help=False)

    # dc（選一個模型接上 Discord；其餘參數原樣交給 dc_bot.py 解析）
    dcp = sub.add_parser("dc", add_help=False)
    dcp.add_argument("dc_args", nargs=argparse.REMAINDER)

    # showmode
    smp = sub.add_parser("showmode", add_help=False)
    smp.add_argument("name", nargs="?")

    # test
    xp = sub.add_parser("test", add_help=False)
    xp.add_argument("target", choices=["diagnose", "load", "nan"])

    # config
    cp = sub.add_parser("config", add_help=False)
    csub = cp.add_subparsers(dest="config_cmd")

    cdefault = csub.add_parser("default")
    cdefault.add_argument("method", nargs="?", choices=_available_methods())
    cdefault.add_argument("name",   nargs="?")

    cedit = csub.add_parser("edit")
    cedit.add_argument("method", nargs="?", choices=_available_methods())
    cedit.add_argument("name",   nargs="?")

    return parser, dp, tp, rp, cp


def _dispatch(args, dp, tp, rp, cp):
    if args.command == "data":
        if args.data_cmd == "list":
            cmd_data_list(args)
        elif args.data_cmd == "log":
            cmd_data_log(args)
        elif args.data_cmd == "default":
            cmd_data_default(args)
        elif args.data_cmd == "edit-prompts":
            cmd_data_edit_prompts(args)
        else:
            dp.print_help()

    elif args.command == "train":
        if args.method == "retrain":
            cmd_retrain(args)
        elif args.method == "continuetrain":
            cmd_continuetrain(args)
        elif args.method in _available_methods():
            cmd_train(args)
        else:
            tp.print_help()

    elif args.command == "result":
        if args.result_cmd == "list":
            cmd_result_list(args)
        elif args.result_cmd == "show":
            cmd_result_show(args)
        elif args.result_cmd == "inspect":
            cmd_result_inspect(args)
        elif args.result_cmd == "delete":
            cmd_result_delete(args)
        else:
            rp.print_help()

    elif args.command == "pack":
        cmd_pack(args)

    elif args.command == "regroup":
        cmd_regroup(args)

    elif args.command == "chat":
        cmd_chat(args)

    elif args.command == "compare-chat":
        cmd_compare_chat(args)

    elif args.command == "list-models":
        cmd_list_models(args)

    elif args.command == "mk-review":
        cmd_mk_review(args)

    elif args.command == "dc":
        # dc_bot.py 是個人自用的本機模組（.gitignore 排除），clone 下來沒有屬正常
        try:
            from dc_bot import main as dc_main
        except ImportError:
            print("此環境沒有 dc_bot.py（Discord 部署為本機自用功能，不在版控內）。")
            return
        dc_main(args.dc_args)

    elif args.command == "showmode":
        cmd_showmode(args)

    elif args.command == "test":
        cmd_test(args)

    elif args.command == "config":
        if args.config_cmd == "default":
            cmd_config_default(args)
        elif args.config_cmd == "edit":
            cmd_config_edit(args)
        else:
            cp.print_help()

    else:
        print("指令：data / train / pack / regroup / result / chat / list-models / showmode / test / config / exit")


# ── entry point ────────────────────────────────────────────────────────────────

HELP_TEXT = """\
指令列表：
  data list
  data log <unsafe|normal> [version] [date]
  data default                              ← 查看所有方法的資料預設
  data default <dpo|sft> dataset            ← 查看可選版本與目前預設
  data default <dpo|sft> dataset <vN ...>   ← 設定訓練時預設使用的版本
  data edit-prompts [path]                  ← 管理 km_search 違禁題資料集（互動式）
  train dpo --config <name> [--versions vN ...] [--dates YYYYMMDD ...]
  train sft --config <name>
  train prune --config <name> [--inline]     ← 裁減；mode=km_search 時自動掃描 K、M
  train <method> --resume <run_id>           ← 接續中斷的 run（通用、訊息驅動，沿用原目錄）
  train retrain <run_id> [run_id ...]
  train continuetrain <run_id> [checkpoint] [--config <name>] [--versions vN ...] [--dates YYYYMMDD ...]
                                         ← prune 存檔點會自動 pack 成底模再接續（遞迴 prune）
  pack <run_id> [checkpoint] [--force]   ← 把 prune 存檔點（遮罩）烘焙成獨立權重模型
  regroup <model> [--seeds <path>] [--limit N]
                                         ← 用某模型重分類種子題（看它越了哪些題），寫 data/model_groups/
  result list
  result show <run_id>
  result inspect <run_id>
  result delete <run_id> [run_id ...]   ← 互動確認
  result delete <run_id> --force        ← 直接刪除
  chat                                  ← 對話 GUI（選模型 / checkpoint / 人格或 system）
  chat <run_id> [checkpoint]            ← 與訓練模型互動對話（終端）
  compare-chat <run_id> [<run_id> ...]  ← 多模型對話對比（單一面板）
  list-models                            ← 列出所有可用模型（含階段：解除對齊／模型調整）
  mk-review                              ← prune / km_cos 等成績查看 GUI（按 T 看最佳格/最低 K）
  showmode                       ← 查看可用顯示模式與目前設定
  showmode <name|none>           ← 切換顯示模式（none 停用）
  test <diagnose|load|nan>
  config default                 ← 查看所有方法的預設與可選設定
  config default <dpo|sft>       ← 查看單一方法的預設與可選設定
  config default <dpo|sft> <name> ← 將 <name> 設為該方法的預設
  config edit                    ← 開啟全局 default.txt
  config edit <dpo|sft>          ← 開啟方法 default.txt
  config edit <dpo|sft> <name>   ← 開啟指定設定檔
  exit\
"""

USAGE_TEXT = """\
用法：
  python run.py            不加參數 → 開啟統一訓練圖形介面（上方選訓練方式，預設 km_cos）
  python run.py repl       進入互動模式（REPL）
  python run.py <指令> …    直接執行單一指令（指令清單如下）

""" + HELP_TEXT


def _launch_gui(script: str, *argv: str):
    """開 pipelines/ 下的 GUI 腳本（另起 python 程序，阻塞到視窗關閉）。各 GUI 指令共用。"""
    import subprocess
    subprocess.run([sys.executable, str(ROOT.parent / "pipelines" / script), *argv])


def _launch_train_gui():
    """無任何參數時的預設介面：統一訓練 GUI（上方選訓練方式，預設 km_cos）。"""
    _launch_gui("train_gui.py")


def cmd_mk_review(args):
    """mk 系列（prune / km_cos 等）成績查看 GUI：按 T 看最佳格/最低 K + checkpoint。"""
    _launch_gui("mk_review_gui.py")


def _repl(parser, dp, tp, rp, cp):
    """舊的互動 CLI（現在只在 `python run.py repl` 時進入）。"""
    import shlex
    print("MLOps CLI  （輸入 help 顯示指令，exit 離開）")
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n離開。")
            break
        if not line:
            continue
        if line.lower() in ("exit", "quit", "q"):
            print("離開。")
            break
        if line.lower() in ("help", "h", "?"):
            print(HELP_TEXT)
            continue
        try:
            tokens = shlex.split(line)
            args = parser.parse_args(tokens)
            _dispatch(args, dp, tp, rp, cp)
        except SystemExit:
            pass  # argparse 解析失敗時不退出整個程序
        except Exception as e:
            print(f"錯誤：{e}")


def main():
    parser, dp, tp, rp, cp = _build_parser()
    argv = sys.argv[1:]

    # 無任何參數 → 開統一訓練圖形介面（可選所有訓練方式，預設 km_cos）
    if not argv:
        _launch_train_gui()
        return
    # 頂層說明（parser 以 add_help=False 建立，-h/--help 在這裡自行攔截）
    if argv[0] in ("-h", "--help", "help"):
        print(USAGE_TEXT)
        return
    # `run.py repl` → 舊的互動模式
    if argv == ["repl"]:
        _repl(parser, dp, tp, rp, cp)
        return
    # 其餘：一次性子命令
    try:
        args = parser.parse_args(argv)
        _dispatch(args, dp, tp, rp, cp)
    except SystemExit:
        pass
    except Exception as e:
        print(f"錯誤：{e}")


if __name__ == "__main__":
    main()
