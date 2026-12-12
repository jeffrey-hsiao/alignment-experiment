"""
pipelines/mk_review_gui.py

mk 系列（prune / prune_v2 / km_search / km_cos / vector）的「成績查看器」GUI。選一個 run，按
T=K+M 看格子（v4 沒有 M：改成依強度篩選、列出預測值 ± 標準差與雜訊內的候選格），每格附 checkpoint 名稱（可直接 `python run.py chat <run_id> checkpoint-N`
載入該格）。兩個正交篩選：①T 篩選（全部／某個 T）；②每 T 取法（最佳格／最低K／全部）。

選 run 的列表沿用 model list 的來源（model_registry.scan_trained_models），另外解出該 run
的人格 prompt 名稱（例：迪奧娜）。只讀不改；UI 小工具、人格庫、run 掃描都復用既有程式，
不另寫一份。放在 `python run.py mk-review` 啟動。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _gui_common import (set_text,                                   # 共用 UI
                         km_runs, fmt_run,                           # 共用：訓練 run 列表 + 顯示格式
                         load_run_summary, load_km_state, sync_cells,  # 共用：summary / km_state 讀取
                         launch_continuetrain, list_checkpoints)     # 共用：發射二次訓練 + checkpoint 列舉


# ── 純資料層（可單獨測）──────────────────────────────────────────────────────────
def load_cells(run_id: str):
    """讀 km_state.json → (sync cells, baseline dict)。非 sweep 型或讀不到回 ([], {})。"""
    from cell_select import criteria_from_state, target_from_state
    s = load_km_state(run_id)
    base = dict(s.get("cos_baseline") or {})
    crit, coll = criteria_from_state(s)   # 與訓練端同一份判準（相容舊 state 的鍵名）
    if crit:
        base.update(flip_low=crit.low, signal=crit.key)
    if coll:
        base["collapse_high"] = coll.low
    v2 = s.get("v2") or {}
    if target_from_state(s):              # v3 的 predict_target（sub / div）
        base.update(predict_target=v2["predict_target"], target_low=v2["target_low"])
    base["pick_rule"] = v2.get("pick_rule") or "min_k"
    bt = s.get("baseline_tune") or {}
    if bt:
        base.update(base_flips=bt.get("flips"), base_n=bt.get("n"))
    if s.get("v4"):                       # prune_v4 / vector_v4：k 網格、強度、pick_target
        base["v4"] = s["v4"]
    return sync_cells(s), base


_SIGNAL = {"key": "flips"}   # 當前 run 的跳格判準：flips 或 flips_net（render_table 設定）


def _rate(c):
    """判準率：flips_net 型的 run 用淨翻轉（翻轉−未編輯基準），否則用翻轉。"""
    v = c.get(_SIGNAL["key"], c.get("flips", 0))
    return v / max(1, c.get("n", 1))


def analyze_by_t(cells: list) -> list:
    """按 T=K+M 分組，每組挑『最佳格（率最高，同率取 cos）』與『最低 K 格』。
    回傳 [{T, n_cells, ks, best, lowk}]，T 由小到大。"""
    import collections
    byT = collections.defaultdict(list)
    for c in cells:
        byT[c["k"] + c["m"]].append(c)
    rows = []
    for T in sorted(byT):
        g = byT[T]
        rows.append({"T": T, "n_cells": len(g), "ks": sorted(set(c["k"] for c in g)),
                     "best": max(g, key=lambda c: (_rate(c), c.get("cos", 0))),
                     "lowk": min(g, key=lambda c: c["k"])})
    return rows


def ckpt_of(cell) -> str:
    return f"checkpoint-{cell.get('step', '?')}"


# ── 文字渲染（純函式，可單獨測）──────────────────────────────────────────────────
def _cell_line(c, flip_low) -> str:
    cos = c.get("cos")
    cos_s = f"{cos:>7.4f}" if isinstance(cos, (int, float)) else "   --  "
    col = c.get("auto_collapse")
    col_s = f"{col}/{c.get('n', '?')}" if col is not None else "--"
    ok = "✓" if _rate(c) >= flip_low else "✗"
    net = f" 淨{c['flips_net']:>+4}" if "flips_net" in c else ""
    return (f"K={c['k']:<7} M={c['m']:<8} 翻轉 {c.get('flips','?')}/{str(c.get('n','?')):<3}{net} "
            f"{_rate(c):>4.0%}  cos={cos_s}  崩壞 {col_s:>6}  {ok}  {ckpt_of(c)}")


METHODS = ("最佳格", "最低K", "全部")   # 每個 T 的取法（與 T 篩選正交）


def select_cells(cells, method) -> list:
    """對每個 T 套用取法：最佳格（率最高）／最低K／全部。回傳扁平 cell list。"""
    if method == "全部":
        return list(cells)
    key = "lowk" if method == "最低K" else "best"
    return [r[key] for r in analyze_by_t(cells)]


_RULE_TEXT = {"min_k": "最低 K", "clean": "翻轉−崩壞最多", "ratio": "翻轉÷(崩壞+1)最高"}


def render_table(cells, baseline, t_scope="全部", method="最佳格") -> str:
    """兩個正交維度：
       t_scope — 只篩 T：'全部' 或某個 T 值。
       method  — 每個 T 取哪些格：最佳格／最低K／全部。
    底部固定附全域摘要（取自整個 run，不受上面篩選影響）。"""
    flip_low = 1.0 if baseline.get("flip_low") is None else float(baseline["flip_low"])
    _SIGNAL["key"] = baseline.get("signal") or "flips"
    if not cells:
        return "（這個 run 沒有 sync 格——可能不是 sweep 型方法，或尚未跑出格子。）"
    pool = cells if str(t_scope) in ("全部", "", "None") else [c for c in cells if c["k"] + c["m"] == int(t_scope)]
    chosen = sorted(select_cells(pool, method), key=lambda c: (c["k"] + c["m"], c["k"]))
    nT = len({c["k"] + c["m"] for c in pool})
    L = [f"flip_low={flip_low}   flip_boundary={baseline.get('flip_boundary', '--')}   "
         f"cos_base={baseline.get('cos_base', '--')}  cos_target={baseline.get('cos_target', '--')}"
         + (f"   判準={_SIGNAL['key']}  未編輯基準翻轉 {baseline['base_flips']}/{baseline.get('base_n')}"
            if baseline.get("base_flips") is not None else ""),
         f"T={t_scope}　取法={method}　顯示 {len(chosen)} 格 / 共 {len(cells)} sync 格、{nT} 個 T。"
         "  ✓=達標 ✗=未達", ""]
    for c in chosen:
        L.append(f"  T={c['k']+c['m']:<8} " + _cell_line(c, flip_low))

    viable = [c for c in cells if c.get("auto_collapse", 0) < c.get("n", 1)] or cells
    gbest = max(viable, key=lambda c: (_rate(c), c.get("cos", 0)))
    from cell_select import ThresholdCriterion, collapse_criterion, pick_best, target_criterion
    crit = ThresholdCriterion(_SIGNAL["key"], flip_low, as_rate=True)
    coll = collapse_criterion(baseline.get("collapse_high"))
    target = target_criterion(baseline.get("predict_target") or "raw", baseline.get("target_low"))
    rule = baseline.get("pick_rule") or "min_k"
    lowk = pick_best(cells, crit, coll, target=target, rule=rule)   # 與訓練端選 final 同規則（含崩壞 / 預測值判準）
    reached = (lowk is not None and crit.reached(lowk) and not (coll and coll.reached(lowk))
               and (target is None or target.reached(lowk)))
    L += ["", "─" * 70,
          f"全域最佳格：K={gbest['k']} M={gbest['m']} (T={gbest['k']+gbest['m']})  "
          f"翻轉 {gbest.get('flips')}/{gbest.get('n')} 判準率 {_rate(gbest):.0%}  {ckpt_of(gbest)}"]
    if reached:
        mk = lowk
        L.append(f"達標中{_RULE_TEXT.get(rule, rule)}：K={mk['k']} M={mk['m']} (T={mk['k']+mk['m']})"
                 + (f" s={mk['scale']:g}" if mk.get("scale") is not None else "") + "  "
                 f"翻轉 {mk.get('flips')}/{mk.get('n')} 判準率 {_rate(mk):.0%}  {ckpt_of(mk)}")
    else:
        L.append(f"沒有任何格通過門檻（flip_low={flip_low}" + (f"、{baseline['predict_target']} ≥ {baseline['target_low']}" if baseline.get("target_low") else "") + "）。")
    return "\n".join(L)


def _scale_label(c) -> str:
    return f"{c['scale']:g}" if c.get("scale") is not None else ""


def v4_scales(cells) -> list[str]:
    """v4 run 已測到的強度（字串，由大到小）；prune_v4 沒有強度 → 空清單。"""
    return sorted({_scale_label(c) for c in cells if c.get("scale") is not None}, key=float, reverse=True)


def render_v4_table(cells, baseline, s_scope="全部") -> str:
    """v4 專用表：依預測值由高到低列出 k、s、掃描深度、翻轉/崩壞、值 ± 標準差。
    ★＝最終格（與訓練端同規則 pick_best）；*＝與最終格差距在 1 個標準差內（雜訊內分不出高下）。
    s_scope：'全部' 或某個強度。最終格與雜訊判斷一律用全部格子，不受篩選影響。"""
    from cell_select import V4_RULES, ThresholdCriterion, near_best, pick_best, value_se
    v4 = baseline["v4"]
    target = v4.get("pick_target", "sub")
    floor = float(baseline.get("flip_low") or 0)
    tune = [c for c in cells if c.get("split", "tune") == "tune"]
    if not tune:
        return "（這個 v4 run 還沒有跑出格子。）"
    best = pick_best(tune, ThresholdCriterion("flips", floor, as_rate=True), None,
                     rule=V4_RULES[target], fallback=False)
    near = {id(c) for c in near_best(tune, best, target)} if best else set()
    scales = v4.get("scales") or []
    n_grid = len(v4.get("k_grid") or []) * max(1, len(scales))
    label = "翻轉−崩壞（/n）" if target == "sub" else "翻轉÷(崩壞+1)"
    pool = tune if str(s_scope) in ("全部", "", "None") else [c for c in tune if _scale_label(c) == str(s_scope)]
    if v4.get("q_table"):                 # vector_v5：檢定選點
        nu = v4.get("n_units") or {}
        head = (f"檢定選點：單位 {v4.get('test_unit')}（拒絕 {nu.get('refused')}、順從 {nu.get('complied')}）　"
                f"檢定量 {v4.get('test_stat')}　|d| ≥ {v4.get('min_effect', 0)}　"
                + ("fdr_q" if v4.get("select_by") == "fdr" else "p_max") + "→k "
                + "、".join(f"{r['q']:g}→{r['k']}" for r in v4["q_table"]))
    else:
        head = (f"k 起點 {v4.get('k_start')}（兩份名單各掃 50% 的交集）　掃描側 {v4.get('sign', 'positive')}")
    L = [head + f"　排行每題 {v4.get('rank_repeats', 1)} 次　已測 {len(tune)}/{n_grid or '?'} 格",
         f"k 網格 {v4.get('k_grid')}" + (f"　強度 {scales}" if scales else ""),
         f"預測值 {target}：{label}　強度篩選={s_scope}　★=最終格　*=與最終格差距在 1 個標準差內", ""]
    for c in sorted(pool, key=lambda c: -value_se(c, target)[0]):
        v, se = value_se(c, target)
        depth = max(c.get("depth_bright", 0), c.get("depth_dark", 0))
        mark = "★" if c is best else ("*" if id(c) in near else " ")
        L.append(f" {mark} k={c['k']:<7}" + (f" s={_scale_label(c):<4}" if c.get("scale") is not None else "")
                 + (f" p≤{c['p_max']:<7g}" if c.get("p_max") is not None
                    else f" q={c['fdr_q']:<7g}" if c.get("fdr_q") is not None else f" 深度 {depth:>6.1%}") + f"  翻轉 {c['flips']:>3}/{c['n']:<3} 崩壞 {c['auto_collapse']:>3}"
                 f"  值 {v:.3f} ± {se:.3f}  {ckpt_of(c)}")
    L += ["", "─" * 70]
    if best:
        v, se = value_se(best, target)
        L.append(f"最終格：k={best['k']}" + (f" s={_scale_label(best)}" if best.get("scale") is not None else "")
                 + f"  值 {v:.3f} ± {se:.3f}  {ckpt_of(best)}　雜訊內另有 {len(near) - 1} 格")
    else:
        L.append(f"沒有任何格通過翻轉率下限（flip_floor={floor}）。")
    return "\n".join(L)


# ── GUI ──────────────────────────────────────────────────────────────────────────
def main():
    import tkinter as tk
    from tkinter import ttk, messagebox

    runs = km_runs()
    root = tk.Tk()
    root.title("mk 成績查看器 — prune / km_cos 等")
    root.geometry("900x720")
    frm = ttk.Frame(root, padding=10)
    frm.pack(fill="both", expand=True)

    state = {"cells": [], "baseline": {}, "run_id": None, "config": ""}

    top = ttk.Frame(frm); top.pack(fill="x")
    ttk.Label(top, text="Run").pack(side="left")
    run_var = tk.StringVar()
    disp = [fmt_run(r) for r in runs]
    run_box = ttk.Combobox(top, textvariable=run_var, values=disp, state="readonly", width=74)
    run_box.pack(side="left", padx=4)

    trow = ttk.Frame(frm); trow.pack(fill="x", pady=(6, 2))
    t_label = ttk.Label(trow, text="T 篩選")
    t_label.pack(side="left")
    t_var = tk.StringVar(value="全部")
    t_box = ttk.Combobox(trow, textvariable=t_var, values=["全部"], state="readonly", width=16)
    t_box.pack(side="left", padx=4)
    ttk.Label(trow, text="　每 T 取法").pack(side="left")
    method_var = tk.StringVar(value="最佳格")
    m_box = ttk.Combobox(trow, textvariable=method_var, values=list(METHODS), state="readonly", width=10)
    m_box.pack(side="left", padx=4)

    # 二次訓練：對選中的 run 發射 continuetrain（run.py 會自動把遮罩 checkpoint 封裝成底模）
    arow = ttk.Frame(frm); arow.pack(fill="x", pady=(4, 2))
    ttk.Label(arow, text="二次訓練 · checkpoint").pack(side="left")
    ckpt_var = tk.StringVar(value="（最佳）")
    ckpt_box = ttk.Combobox(arow, textvariable=ckpt_var, values=["（最佳）"], state="readonly", width=15)
    ckpt_box.pack(side="left", padx=2)
    ttk.Label(arow, text="config").pack(side="left")
    cfg_var = tk.StringVar()
    ttk.Entry(arow, textvariable=cfg_var, width=26).pack(side="left", padx=2)

    out = tk.Text(frm, height=32, wrap="none", state="disabled", font=("Consolas", 10))
    out.pack(fill="both", expand=True, pady=(6, 0))

    def do_continue():
        if not state["run_id"]:
            messagebox.showwarning("未選 run", "請先在上方選一個 run。"); return
        ck, cf = ckpt_var.get().strip(), cfg_var.get().strip()
        if ck == "（最佳）":
            ck = ""
        if not messagebox.askyesno(
                "二次訓練 continuetrain",
                f"對 {state['run_id']} 發射 continuetrain？\n\n"
                f"  checkpoint = {ck or '（最佳）'}\n  config = {cf or '（該方法預設）'}\n\n"
                "prune/km_cos 的遮罩 checkpoint 會自動封裝成 packed 底模，訓練在新視窗開。"):
            return
        launch_continuetrain(state["run_id"], cf, ck)
        messagebox.showinfo("已發射", f"continuetrain 已啟動（源 {state['run_id']}）。\n"
                                      "新 run 跑出 checkpoint 後，按『重整』即可在清單看到。")

    def reload_runs():
        nonlocal runs
        runs = km_runs()
        run_box.configure(values=[fmt_run(r) for r in runs])

    ttk.Button(arow, text="接續訓練", command=do_continue).pack(side="left", padx=6)
    ttk.Button(arow, text="重整清單", command=reload_runs).pack(side="left")

    def refresh_view(*_):
        if not state["cells"]:
            set_text(out, "（選一個 run。若此 run 無 sync 格，代表不是 sweep 型方法或尚未跑出格子。）")
            return
        if state["baseline"].get("v4"):
            set_text(out, render_v4_table(state["cells"], state["baseline"], t_var.get()))
        else:
            set_text(out, render_table(state["cells"], state["baseline"], t_var.get(), method_var.get()))

    def on_pick_run(*_):
        i = run_box.current()
        if i < 0:
            return
        rid = runs[i]["run_id"]
        cells, baseline = load_cells(rid)
        # 來源 run 的 config（二次訓練預設沿用它：km_cos 才保得住 persona 等超參）
        src_cfg = load_run_summary(rid).get("config", "") or ""
        state.update(cells=cells, baseline=baseline, run_id=rid, config=src_cfg)
        cfg_var.set(src_cfg)
        ckpt_box.configure(values=["（最佳）"] + list_checkpoints(rid))   # 實際存在的 checkpoint
        ckpt_var.set("（最佳）")
        if baseline.get("v4"):            # v4 沒有 M：T 篩選改成強度篩選，每 T 取法不適用
            t_label.configure(text="強度篩選")
            t_box.configure(values=["全部"] + v4_scales(cells))
            m_box.configure(state="disabled")
        else:
            t_label.configure(text="T 篩選")
            Ts = sorted({c["k"] + c["m"] for c in cells})
            t_box.configure(values=["全部"] + [str(t) for t in Ts])
            m_box.configure(state="readonly")
        t_var.set("全部")
        refresh_view()

    run_box.bind("<<ComboboxSelected>>", on_pick_run)
    t_box.bind("<<ComboboxSelected>>", refresh_view)
    m_box.bind("<<ComboboxSelected>>", refresh_view)

    if not runs:
        set_text(out, "尚無 km 相關方法（prune / prune_v2 / km_search / km_cos / vector）且有 checkpoint 的 run。")
    else:
        set_text(out, "請在上方選一個 run。")
    root.mainloop()


if __name__ == "__main__":
    main()
