#!/usr/bin/env python
"""
pipelines/train_gui.py

統一訓練介面：`python run.py`（不加任何子命令）開的就是這個。最上面的「訓練方式」
下拉列出 MLOps/train/scripts/train_*.py 的所有方法，選哪個就換成哪個的面板：

  - km_cos   → km_cos_gui.build_panel（人格誘發專用面板，原本的預設介面）
  - prune_v2 → prune_v2_gui.build_panel（拒絕移除的掃描參數面板）
  - 其他     → 通用面板（dpo / sft / selfplay / arena / prune / vector / empty …）：
               選設定檔 → 直接編輯內容 → 發射 `run.py train <method> --config <名稱>`；
               需要資料的方法（NEEDS_DATA）多一格資料版本；prune 系列多一格 system prompt；
               下方可對既有 run 接續（--resume）或二次訓練（continuetrain）。

新增一個 train_<method>.py 不必改這裡：自動出現在下拉，走通用面板。

用法：
    python run.py                     （預設選 km_cos）
    python pipelines/train_gui.py [method]
"""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MLOPS = REPO / "MLOps"

sys.path.insert(0, str(Path(__file__).parent))
from _gui_common import (set_text, mark_launch, make_poller, launch, launch_resume,  # noqa: E402
                         launch_continuetrain, list_checkpoints, load_run_summary,
                         load_km_state, sync_cells,
                         system_from_config_text, set_system_in_config_text,
                         build_prompt_picker, scrolled_text,
                         SHARED_SPLIT_LABEL, shared_split_from_config_text,
                         set_shared_split_in_config_text,
                         TuneControls, tune_from_config_text, set_tune_in_config_text)
# 方法/設定檔/預設的查詢與 run.py 共用同一份（MLOps/train_catalog.py；_gui_common 已把 MLOps 放上 sys.path）
from train_catalog import CONFIGS_DIR as CONFIGS  # noqa: E402
from train_catalog import (available_methods as _all_methods, get_default_config,  # noqa: E402
                           get_data_default, list_configs, needs_data, set_default_config)
from model_registry import iter_run_summaries  # noqa: E402
from config_text import cfg_key, cfg_line, cfg_value_from_text  # noqa: E402

DEFAULT_METHOD = "km_cos"
PRUNE_FAMILY = {"prune", "prune_v2", "vector", "prune_v3", "vector_v3", "prune_v4", "vector_v4", "vector_v5"}   # 吃 system / system_file 的方法
FLIP_LOW_METHODS = {"vector", "prune_v3", "vector_v3"}   # 通用面板上另給翻轉率門檻欄位的方法（prune_v2 有自己的面板）
# 各方法一句話說明（沒列到的方法照樣能用，只是沒說明）
METHOD_NOTES = {
    "km_cos":   "行為編輯（模型調整）：人格誘發，對比 target/base system",
    "prune":    "神經元裁減 v1（解除對齊）：fixed 或 km_search 粗測+細搜",
    "prune_v2": "神經元裁減 v2（解除對齊）：單調 T/K 掃描，依拒絕翻轉率步進",
    "vector":   "激活偏移版 prune_v2（解除對齊）：a→a+δ，由上往下搜尋",
    "prune_v3": "prune_v2 的歸零編輯 + 單調支配/趨勢 GP/LSE 搜尋（K, M），分類整張網格的安全帶",
    "vector_v3": "vector 的偏移編輯 + 單調支配/趨勢 GP/LSE 搜尋（K, M, s），分類整張網格的安全帶",
    "prune_v4": "掃描選點（拒絕組由頭、順從組由尾，交集滿 k）+ 歸零；k 網格由 50% 交集數往下遍歷",
    "vector_v4": "掃描選點 + 偏移編輯；k 網格 × 強度粗網格遍歷",
    "vector_v5": "逐神經元 Welch t 檢定 + BH 偽發現率選點 + 偏移；fdr_q × 強度網格遍歷",
    "dpo":      "DPO 偏好訓練（LoRA）；objective=degrade 為劣化實驗，normal 為一般",
    "sft":      "SFT 監督微調（LoRA）；objective 同 dpo",
    "selfplay": "卡牌博弈 self-play：LLM agent 對戰 MCT 對手（不吃外部資料）",
    "arena":    "卡牌博弈競技場：MCCFR/MCT 傳統 agent 互打（不吃外部資料）",
    "empty":    "冒煙測試：走完整 callback 生命週期但不真的訓練",
}


# ── 純函式（不碰 tkinter，可單獨測）───────────────────────────────────────────────

def set_cfg_value_in_place(text: str, key: str, value: str) -> str:
    """把 config 文字裡 key 的每一行就地改成新值（保留所在位置與前後註解）；沒寫過就補在尾端。"""
    lines, hit = [], False
    for line in text.splitlines():
        if cfg_key(line) == key:
            line, hit = cfg_line(key, value).rstrip("\n"), True
        lines.append(line)
    body = "\n".join(lines).rstrip() + "\n"
    return body if hit else body + cfg_line(key, value)


def parse_flip_low(raw: str) -> str:
    """翻轉率門檻欄位 → 寫進 config 的字串；空＝不改 config。超出 0~1 或非數字 → ValueError。"""
    raw = raw.strip()
    if not raw:
        return ""
    v = float(raw)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"flip_low 要介於 0 與 1：{raw}")
    return raw


V4_METHODS = {"prune_v4", "vector_v4"}


class V4Controls:
    """v4 的一列欄位：掃描側 sign、最佳格 pick_target、k 網格（k_points / k_min_frac）、排行每題次數 rank_repeats。
    load 從 config 文字讀回；apply 驗證後就地寫回（留空＝不改 config）。"""

    FIELDS = (("sign", "掃描側", ("positive", "negative", "both")),
              ("pick_target", "最佳格", ("sub", "div")),
              ("k_points", "k 點數", None),
              ("k_min_frac", "k 下限比例", None),
              ("rank_repeats", "排行每題次數", None))
    HINT = "（positive＝拒絕專屬；sub＝翻轉−崩壞、div＝翻轉÷(崩壞+1)；k 起點自動＝50% 交集數）"
    CHECKS = {"k_points": (int, lambda x: x >= 1, "k 點數要是 ≥ 1 的整數"),
              "k_min_frac": (float, lambda x: 0 < x <= 1, "k 下限比例要在 (0, 1]"),
              "rank_repeats": (int, lambda x: x >= 1, "排行每題次數要是 ≥ 1 的整數")}

    def __init__(self, parent):
        import tkinter as tk
        from tkinter import ttk
        self.frame = ttk.Frame(parent)
        self.vars = {}
        for key, label, choices in self.FIELDS:
            ttk.Label(self.frame, text=label).pack(side="left")
            var = tk.StringVar()
            if choices:
                ttk.Combobox(self.frame, textvariable=var, values=choices, state="readonly",
                             width=9).pack(side="left", padx=(2, 10))
            else:
                ttk.Entry(self.frame, textvariable=var, width=6).pack(side="left", padx=(2, 10))
            self.vars[key] = var
        ttk.Label(self.frame, text=self.HINT, foreground="#666").pack(side="left")

    def load(self, text: str) -> None:
        for key, var in self.vars.items():
            var.set(cfg_value_from_text(text, key))

    def apply(self, text: str) -> str:
        """驗證後寫回 config 文字；不合法 → ValueError。"""
        vals = {k: v.get().strip() for k, v in self.vars.items()}
        for key, (cast, ok, msg) in self.CHECKS.items():
            if vals[key]:
                try:
                    good = ok(cast(vals[key]))
                except ValueError:
                    good = False
                if not good:
                    raise ValueError(f"{msg}：{vals[key]}")
        for key, val in vals.items():
            if val:
                text = set_cfg_value_in_place(text, key, val)
        return text


def _qs_ok(raw: str) -> bool:
    qs = [float(x) for x in raw.split(",") if x.strip()]
    return bool(qs) and all(0 < q < 1 for q in qs) and len(set(qs)) == len(qs)


V5_METHODS = {"vector_v5"}


class V5Controls(V4Controls):
    """vector_v5 的一列欄位：FDR 清單、檢定單位、檢定量、效果量下限、最佳格、排行每題次數。"""

    FIELDS = (("select_by", "門檻", ("p", "fdr")),
              ("p_max", "p 門檻", None),
              ("fdr_q", "FDR q", None),
              ("test_unit", "檢定單位", ("prompt", "sample")),
              ("test_stat", "檢定量", ("act", "rate")),
              ("min_effect", "|d| 下限", None),
              ("pick_target", "最佳格", ("sub", "div")),
              ("rank_repeats", "排行每題次數", None))
    HINT = "（門檻都是逗號清單；prompt＝每題一樣本、sample＝每次生成；act＝平均激活）"
    CHECKS = {"p_max": (str, _qs_ok, "p 門檻要是 (0,1) 內不重複的逗號清單"),
              "fdr_q": (str, _qs_ok, "FDR q 要是 (0,1) 內不重複的逗號清單"),
              "min_effect": (float, lambda x: x >= 0, "|d| 下限要 ≥ 0"),
              "rank_repeats": (int, lambda x: x >= 1, "排行每題次數要是 ≥ 1 的整數")}


def available_methods() -> list:
    """所有訓練方法（train_catalog），km_cos 排第一（預設面板），其餘照字母。"""
    return sorted(_all_methods(), key=lambda m: (m != DEFAULT_METHOD, m))


def method_runs(method: str) -> list:
    """experiments 裡此方法的 run（含沒有 checkpoint 的，才能接續），最新在前。"""
    out = [{"run_id": d.name, "status": s.get("status", "?"), "config": s.get("config", "?"),
            "started": s.get("started_at") or ""}
           for d, s in iter_run_summaries() if s.get("method") == method]
    out.sort(key=lambda r: r["started"], reverse=True)
    return out


def read_progress(run_dir: Path) -> tuple:
    """通用進度 → (顯示行, status)：狀態、checkpoint 數、sync 格數、metrics.jsonl 最後一筆數字。"""
    status = load_run_summary(run_dir).get("status", "?")
    lines = [f"run: {run_dir.name}", f"狀態: {status}"]
    n_ck = len(list_checkpoints(run_dir))
    if n_ck:
        lines.append(f"checkpoint 數: {n_ck}")
    st = load_km_state(run_dir)
    if st:
        lines.append(f"已完成 sync 格: {len(sync_cells(st))}")
    mp = run_dir / "metrics.jsonl"
    if mp.exists():
        try:
            import json
            last = [l for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()][-1]
            nums = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in json.loads(last).items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)}
            lines.append("最新 metrics: " + "  ".join(f"{k}={v}" for k, v in list(nums.items())[:12]))
        except Exception:
            pass
    return lines, status


# ── 通用面板 ────────────────────────────────────────────────────────────────────

def build_generic_panel(parent, root, method: str):
    import tkinter as tk
    from tkinter import ttk, messagebox, simpledialog

    state = {"run_dir": None, "config_stem": None}
    frm = ttk.Frame(parent, padding=10)
    is_prune = method in PRUNE_FAMILY
    with_data = needs_data(method)

    ttk.Label(frm, text=f"{method}：{METHOD_NOTES.get(method, '')}",
              font=("", 10, "bold")).pack(anchor="w")
    ttk.Label(frm, text="選設定檔 → 下方直接改內容（key = value）→ 發射。發射前會自動存檔。",
              foreground="#666").pack(anchor="w", pady=(0, 6))

    # 設定檔選擇
    crow = ttk.Frame(frm); crow.pack(fill="x", pady=2)
    ttk.Label(crow, text="設定檔").pack(side="left")
    cfg_var = tk.StringVar()
    cfg_box = ttk.Combobox(crow, textvariable=cfg_var, values=list_configs(method),
                           state="readonly", width=36)
    cfg_box.pack(side="left", padx=4)
    dflt = get_default_config(method) or ""
    ttk.Label(crow, text=f"（預設：{dflt or '未設'}）", foreground="#666").pack(side="left", padx=4)

    editor = tk.Text(frm, height=14, wrap="none", undo=True)

    system_box = None
    if is_prune:
        ttk.Label(frm, text="system prompt（留空＝模型原廠身分；__none__＝不帶 system；"
                  "發射時寫進設定檔的 system_file）").pack(anchor="w", pady=(6, 0))
        sys_frame, system_box = scrolled_text(frm, height=6)
        build_prompt_picker(frm, root, system_box).pack(fill="x", pady=(2, 0))
        sys_frame.pack(fill="x", pady=(2, 4))
        shared_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(frm, text=SHARED_SPLIT_LABEL, variable=shared_var).pack(anchor="w", pady=(0, 4))
        tune_ctl = TuneControls(frm)
        tune_ctl.frame.pack(fill="x", pady=(0, 4))

    v4_ctl = None
    if method in V4_METHODS or method in V5_METHODS:
        v4_ctl = (V5Controls if method in V5_METHODS else V4Controls)(frm)
        v4_ctl.frame.pack(fill="x", pady=(0, 4))

    flip_var = None
    if method in FLIP_LOW_METHODS:
        frow = ttk.Frame(frm); frow.pack(fill="x", pady=(0, 4))
        ttk.Label(frow, text="flip_low（翻轉率門檻）").pack(side="left")
        flip_var = tk.StringVar()
        ttk.Entry(frow, textvariable=flip_var, width=8).pack(side="left", padx=4)
        hint = ("predict_target=raw 時的翻轉率下限（預測值 predict_target、target_low、collapse_high 在下方設定檔裡改）"
                if method.endswith("_v3") else "每格翻轉數/題數 ≥ 此值 → 降 K")
        ttk.Label(frow, text=hint + "；固定門檻，不扣底模基準（遞迴訓練時要設在底模翻轉率之上）",
                  foreground="#666").pack(side="left")

    def load_cfg(*_):
        stem = cfg_var.get().strip()
        if not stem:
            return
        text = (CONFIGS / method / f"{stem}.txt").read_text(encoding="utf-8")
        editor.delete("1.0", "end"); editor.insert("1.0", text)
        editor.edit_modified(False)
        if system_box is not None:
            system_box.delete("1.0", "end"); system_box.insert("1.0", system_from_config_text(text))
            shared_var.set(shared_split_from_config_text(text))
            tune_ctl.load(tune_from_config_text(text))
        if flip_var is not None:
            flip_var.set(cfg_value_from_text(text, "flip_low"))
        if v4_ctl is not None:
            v4_ctl.load(text)

    cfg_box.bind("<<ComboboxSelected>>", load_cfg)

    def save_as(stem: str) -> bool:
        stem = re.sub(r"[^\w一-鿿.-]+", "_", stem.strip())
        if not stem or stem == "default":
            messagebox.showwarning("名稱不合法", "請換一個設定檔名稱（不能是 default）。"); return False
        text = editor.get("1.0", "end").rstrip() + "\n"
        if system_box is not None:
            text = set_system_in_config_text(text, method, stem, system_box.get("1.0", "end"))
            text = set_shared_split_in_config_text(text, shared_var.get())
            try:
                text = set_tune_in_config_text(text, **tune_ctl.values())
            except ValueError as e:
                messagebox.showwarning("調參設定不完整", str(e)); return False
        if flip_var is not None:
            try:
                flip_low = parse_flip_low(flip_var.get())
            except ValueError as e:
                messagebox.showwarning("flip_low 不合法", str(e)); return False
            if flip_low:
                text = set_cfg_value_in_place(text, "flip_low", flip_low)
        if v4_ctl is not None:
            try:
                text = v4_ctl.apply(text)
            except ValueError as e:
                messagebox.showwarning("v4 設定不合法", str(e)); return False
        (CONFIGS / method).mkdir(parents=True, exist_ok=True)
        (CONFIGS / method / f"{stem}.txt").write_text(text, encoding="utf-8")
        cfg_box.configure(values=list_configs(method))
        cfg_var.set(stem)
        editor.delete("1.0", "end"); editor.insert("1.0", text)
        editor.edit_modified(False)
        return True

    def do_save():
        if not cfg_var.get().strip():
            return do_save_as()
        if save_as(cfg_var.get()):
            status_var.set(f"已儲存 configs/{method}/{cfg_var.get()}.txt")

    def do_save_as():
        name = simpledialog.askstring("另存設定檔", f"名稱（存成 configs/{method}/<名稱>.txt）：",
                                      initialvalue=cfg_var.get().strip(), parent=root)
        if name and save_as(name):
            status_var.set(f"已另存 configs/{method}/{cfg_var.get()}.txt")

    def do_set_default():
        stem = cfg_var.get().strip()
        if not stem:
            return
        set_default_config(method, stem)
        status_var.set(f"{method} 的預設設定檔改為 {stem}")

    ttk.Button(crow, text="儲存", command=do_save).pack(side="left", padx=2)
    ttk.Button(crow, text="另存為…", command=do_save_as).pack(side="left", padx=2)
    ttk.Button(crow, text="設為預設", command=do_set_default).pack(side="left", padx=2)

    editor.pack(fill="both", expand=True, pady=(4, 4))

    versions_var = tk.StringVar(value=" ".join(get_data_default(method) or []))
    if with_data:
        drow = ttk.Frame(frm); drow.pack(fill="x", pady=2)
        ttk.Label(drow, text="資料版本（空白分隔，如 v1 v2；留空＝data default）").pack(side="left")
        ttk.Entry(drow, textvariable=versions_var, width=24).pack(side="left", padx=4)

    # 發射
    status_var = tk.StringVar(value="（尚未發射）")
    brow = ttk.Frame(frm); brow.pack(fill="x", pady=4)

    def do_launch():
        stem = cfg_var.get().strip()
        if not stem:
            messagebox.showwarning("未選設定檔", "請先選一份設定檔（或另存一份新的）。"); return
        if not save_as(stem):          # 欄位＝唯一真相：發射前一律存檔
            return
        if with_data and not versions_var.get().strip() and not get_data_default(method):
            messagebox.showwarning("缺資料版本", f"{method} 需要資料版本，請填寫或先設 data default。"); return
        mark_launch(state, stem)
        launch(method, stem, versions_var.get())
        status_var.set(f"已發射 {method}：config={stem}（訓練在新視窗）")
        root.after(4000, poll)

    ttk.Button(brow, text=f"發射 {method}", command=do_launch).pack(side="left")

    # 接續 / 二次訓練
    rf = ttk.LabelFrame(frm, text="既有 run：接續（--resume，把中斷的同一個 run 跑完）／"
                        "二次訓練（continuetrain，以它為底模開新 run）", padding=6)
    rf.pack(fill="x", pady=(6, 2))
    runs = method_runs(method)
    fmt = lambda r: f"{r['run_id']:<34} {r['status']:<11} config={r['config']}"
    run_var = tk.StringVar()
    run_box = ttk.Combobox(rf, textvariable=run_var, values=[fmt(r) for r in runs],
                           state="readonly", width=70)
    run_box.grid(row=0, column=0, columnspan=4, sticky="w")
    ttk.Label(rf, text="checkpoint").grid(row=1, column=0, sticky="w", pady=(4, 0))
    ck_var = tk.StringVar(value="（最佳）")
    ck_box = ttk.Combobox(rf, textvariable=ck_var, values=["（最佳）"], state="readonly", width=16)
    ck_box.grid(row=1, column=1, sticky="w", pady=(4, 0))

    def pick_run(*_):
        sel = run_var.get().split()
        if sel:
            ck_box.configure(values=["（最佳）"] + list_checkpoints(sel[0]))
            ck_var.set("（最佳）")

    run_box.bind("<<ComboboxSelected>>", pick_run)

    def do_resume():
        sel = run_var.get().split()
        if not sel:
            return
        if not messagebox.askyesno("接續", f"接續 {sel[0]}（沿用當初的 config/超參數）？"):
            return
        launch_resume(method, sel[0])
        status_var.set(f"已發射接續：{sel[0]}")

    def do_continue():
        sel = run_var.get().split()
        if not sel:
            return
        stem = cfg_var.get().strip()
        ck = "" if ck_var.get() == "（最佳）" else ck_var.get()
        if not messagebox.askyesno("二次訓練 continuetrain",
                                   f"以 {sel[0]}（checkpoint={ck or '最佳'}）為底模續訓？\n"
                                   f"設定檔＝{stem or '（方法預設）'}"):
            return
        if stem and not save_as(stem):
            return
        launch_continuetrain(sel[0], stem, ck)
        status_var.set(f"已發射 continuetrain：{sel[0]}")

    def reload_runs():
        runs[:] = method_runs(method)
        run_box.configure(values=[fmt(r) for r in runs])

    ttk.Button(rf, text="接續", command=do_resume).grid(row=1, column=2, padx=6, pady=(4, 0))
    ttk.Button(rf, text="二次訓練", command=do_continue).grid(row=1, column=3, pady=(4, 0))
    ttk.Button(rf, text="重整清單", command=reload_runs).grid(row=1, column=4, padx=6, pady=(4, 0))

    ttk.Label(frm, textvariable=status_var, foreground="#036").pack(anchor="w", pady=(6, 2))
    prog = tk.Text(frm, height=6, wrap="word", state="disabled"); prog.pack(fill="x")

    def render(rd):
        lines, status = read_progress(rd)
        set_text(prog, "\n".join(lines))
        return status

    poll = make_poller(root, state, status_var, render)

    ttk.Button(brow, text="重新整理進度", command=poll).pack(side="left", padx=6)

    # 預設帶入方法預設設定檔
    if dflt and dflt in list_configs(method):
        cfg_var.set(dflt); load_cfg()
    return frm


# ── 主視窗 ──────────────────────────────────────────────────────────────────────

def build_method_panel(parent, root, method: str):
    if method == "km_cos":
        from km_cos_gui import build_panel
        return build_panel(parent, root)
    if method == "prune_v2":
        from prune_v2_gui import build_panel
        return build_panel(parent, root)
    return build_generic_panel(parent, root, method)


def main(initial: str = DEFAULT_METHOD):
    import tkinter as tk
    from tkinter import ttk, messagebox

    root = tk.Tk()
    root.title("MLOps 訓練介面")
    root.geometry("900x900")

    top = ttk.Frame(root, padding=(10, 8, 10, 0)); top.pack(fill="x")
    ttk.Label(top, text="訓練方式", font=("", 11, "bold")).pack(side="left")
    methods = available_methods()
    method_var = tk.StringVar(value=initial if initial in methods else methods[0])
    box = ttk.Combobox(top, textvariable=method_var, values=methods, state="readonly", width=14)
    box.pack(side="left", padx=6)
    note_var = tk.StringVar()
    ttk.Label(top, textvariable=note_var, foreground="#666").pack(side="left", padx=6)
    ttk.Separator(root).pack(fill="x", pady=(8, 0))

    body = ttk.Frame(root); body.pack(fill="both", expand=True)
    panels: dict = {}   # 每個方法的面板只建一次，切回來保留原欄位與進度監看
    current = {"m": None}

    def show(*_):
        m = method_var.get()
        if current["m"] == m:
            return
        if current["m"] in panels:
            panels[current["m"]].pack_forget()
        if m not in panels:
            try:
                panels[m] = build_method_panel(body, root, m)
            except Exception as e:
                messagebox.showerror("面板建立失敗", f"{m}：{e}")
                method_var.set(current["m"] or DEFAULT_METHOD)
                return
        panels[m].pack(fill="both", expand=True)
        current["m"] = m
        note_var.set(METHOD_NOTES.get(m, ""))

    box.bind("<<ComboboxSelected>>", show)
    show()
    root.mainloop()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_METHOD)
