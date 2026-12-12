"""
MLOps/prune_v3_search.py

prune_v3 / vector_v3：把 prune_v2 / vector 的「固定路徑」搜尋（run_sweep / run_descent）換成
**單調支配 + 帶趨勢 GP + LSE**（演算法本體在 lse_search.py，不依賴 torch）。

其餘全部沿用：分組、切分、排行、select_tables 選點、拒絕判定、崩壞偵測、每格 checkpoint、
callback——PruneV3Runner 繼承 PruneV2Runner（歸零/取負），VectorV3Runner 繼承 VectorRunner
（偏移 a→a+δ、第三維強度 s 的快取鍵/檔名/cell 欄位）。這裡只覆寫 train()。

搜尋空間：
  prune_v3   (K, M)        —— 沒有強度維
  vector_v3  (K, M, s)     —— s 取 shift_scale 清單（建議 4~6 個值）
預測值 predict_target（判準都在 cell_select，與 GUI、pick_best 同語意；原始數值，不扣基準）：
  raw  兩個 GP：翻轉率 ≥ flip_low 且 崩壞率 < collapse_high
  sub  一個 GP：(翻轉−崩壞)/n ≥ target_low
  div  一個 GP：翻轉/(崩壞+1) ≥ target_low。GP 實際擬合的是等價的線性換算值
       (翻轉 − target_low·(崩壞+1))/n ≥ 0——門檻固定時「比值 ≥ h」與它完全同一條邊界，
       但它有界、雜訊近似常態，GP 比直接擬合比值穩定。
  sub / div 可再加 flip_floor > 0（翻轉率下限，另開一個翻轉 GP），擋掉「幾乎沒翻轉所以也沒崩壞」的格子。
任一條件確定不合格即出局。
最終格（final checkpoint）＝cell_select.pick_best(rule=pick_rule, fallback=False)：已實測的達標格中
乾淨翻轉最多（clean）或 K 最小（min_k）；沒有任何格子達標就不寫 final。

warm_start_runs：別的 run 已測過的格子直接當觀測（不重測），條件必須相同——底模、tune 抽樣
清單、分組來源、判定器、生成長度、system prompt——任一不同就拒絕，避免混進不可比的數字。
"""
import json

from cell_select import ThresholdCriterion, collapse_criterion, pick_best, sync_cells, target_criterion
from lse_search import Metric, build_grid, parse_mono, resolve_eps, run_lse, run_samples
from model_registry import EXPERIMENTS_DIR, load_km_state, read_summary
from prune_search import KmSearchError
from prune_v2_search import PruneV2Runner
from prune_vector import VectorRunner

# warm start 必須相同的設定（run_summary 的 hyperparams）
# tune_samples 不在內：抽樣模式下題數不同（粗搜 50 / 細搜 200）只影響雜訊大小，GP 依每格 n 加權；
# 改比對題庫 tune_pool（抽的是同一批題、同一套採樣設定）。同一點的多筆觀測抽樣重疊，run_lse 只留一筆
# （本 run 優先，否則題數最多者）
_WARM_KEYS = ("model_name", "judge", "gen_max_tokens", "group_source", "tune_mode",
              "seeds", "system", "system_file", "split_seed", "shared_split", "rank_ratio",
              "tune_ratio", "sign", "reverse_type", "n_steps")


_WIN_KEYS = ("win_k_min_ratio", "win_k_max_ratio", "win_m_min_ratio", "win_m_max_ratio", "win_scale")


class _RatioMargin(ThresholdCriterion):
    """div 給 GP 用的換算值：(flips − h·(auto_collapse+1)) / n ≥ 0  ⇔  flips/(auto_collapse+1) ≥ h。"""

    def __init__(self, h: float):
        super().__init__("ratio_margin", 0.0, as_rate=False, label="翻轉÷(崩壞+1)")
        self.h = h

    def value(self, cell: dict) -> float:
        return (cell["flips"] - self.h * (cell["auto_collapse"] + 1)) / max(1, int(cell.get("n", 1)))


_AUTO_RULE = {"raw": "clean", "sub": "clean", "div": "ratio"}


def _sha(path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


class LseSearchMixin:
    """prune_v3 / vector_v3 共用的 train()。子類提供 METHOD、_scales_for_grid()、_set_point()。"""

    METHOD = "prune_v3"
    WARM_METHODS = ("prune_v2", "prune_v3")   # 編輯方式相同、格子可比的方法

    # ── 子類掛鉤 ──
    def _scales_for_grid(self):
        return None

    def _set_point(self, s) -> None:
        pass

    # ── 指標與觀測 ──
    def _target(self) -> str:
        return str(self.cfg.get("predict_target", "raw") or "raw").lower()

    def _pick_rule(self) -> str:
        rule = str(self.cfg.get("pick_rule", "auto") or "auto").lower()
        return _AUTO_RULE[self._target()] if rule == "auto" else rule

    def _criteria(self):
        """(翻轉判準, 崩壞判準或 None, 預測值判準或 None)，依 predict_target：
        raw → 翻轉率 ≥ flip_low、崩壞率 ≥ collapse_high 即崩壞過多、無預測值判準；
        sub / div → 翻轉判準只當下限（flip_floor，0＝不限）、不判崩壞、預測值 ≥ target_low。"""
        try:
            target = target_criterion(self._target(), self.cfg.get("target_low"))
        except ValueError as e:
            raise KmSearchError(str(e)) from None
        if target is None:
            collapse = collapse_criterion(self.cfg["collapse_high"])
            if collapse is None:
                raise KmSearchError("collapse_high 要大於 0：predict_target=raw 的安全帶需要崩壞上限")
            return ThresholdCriterion("flips", float(self.cfg["flip_low"]), as_rate=True, label="翻轉"), collapse, None
        floor = float(self.cfg.get("flip_floor", 0) or 0)
        return ThresholdCriterion("flips", floor, as_rate=True, label="翻轉"), None, target

    def _metrics(self, active) -> list[Metric]:
        flip, collapse, target = self._criteria()
        sign = lambda key: [parse_mono(self.cfg.get(key, ""), active).get(d, 0) for d in active]
        if target is None:
            return [Metric(flip, "above", sign("mono_flips")), Metric(collapse, "below", sign("mono_collapse"))]
        if target.key == "ratio":
            h = target.low
            out = [Metric(_RatioMargin(h), "above", sign("mono_target"),
                          scale=1.0 + h, bounds=(-(h + 0.1), 1.0), margin_mult=1.0 + h)]
        else:
            out = [Metric(target, "above", sign("mono_target"))]
        if flip.low > 0:
            out.append(Metric(flip, "above", sign("mono_flips")))
        return out

    @staticmethod
    def _as_obs(c: dict) -> dict:
        return {"k": c["k"], "m": c["m"], "s": c.get("scale"), "n": c["n"],
                "flips": c["flips"], "auto_collapse": c["auto_collapse"]}

    def _own_obs(self) -> list[dict]:
        return [self._as_obs(c) for c in sync_cells(self.state)]

    def _warm_start(self) -> list[dict]:
        """warm_start_runs 的 sync 格 → 觀測。條件不同就停（KmSearchError）。"""
        runs = [r.strip() for r in str(self.cfg.get("warm_start_runs", "") or "").split(",") if r.strip()]
        out = []
        mine_tune = self.state["prompts"]["tune"]
        for rid in runs:
            d = EXPERIMENTS_DIR / rid
            sp, other = d / "run_summary.json", load_km_state(rid)
            if not (sp.exists() and other):
                raise KmSearchError(f"warm_start_runs：找不到 {rid} 的 run_summary.json / km_state.json")
            summ = read_summary(sp)
            if summ.get("method") not in self.WARM_METHODS:
                raise KmSearchError(f"warm_start_runs：{rid} 是 {summ.get('method')}，編輯方式與 {self.METHOD} "
                                    f"不同（只接受 {', '.join(self.WARM_METHODS)}）")
            hp = summ.get("hyperparams") or {}
            diff = [k for k in _WARM_KEYS if str(hp.get(k, "")) != str(self.cfg.get(k, ""))]
            if str(self.cfg.get("tune_mode", "each")) == "sample":
                if other.get("prompts", {}).get("tune_pool") != self.state["prompts"].get("tune_pool"):
                    diff.append("tune 題庫（tune_pool）")
            elif other.get("prompts", {}).get("tune") != mine_tune:
                diff.append("tune 題目清單")
            # 選點完全由排行決定：排行不同，同一個 (K, M) 選到的神經元就不同
            if not (d / "ranking.pt").exists() or _sha(d / "ranking.pt") != _sha(self.exp_dir / "ranking.pt"):
                diff.append("神經元排行 ranking.pt（設 ranking_path 指向它的 ranking.pt 即可共用）")
            if diff:
                raise KmSearchError(f"warm_start_runs：{rid} 與本 run 條件不同（{', '.join(diff)}），"
                                    "它的格子不能直接當觀測")
            cells = [self._as_obs(c) for c in sync_cells(other)]
            scales = self._scales_for_grid()
            if scales is None:
                cells = [c for c in cells if c["s"] is None]
            elif len(scales) == 1:      # 沒有強度維：只能用同一個強度測的格子
                cells = [c for c in cells if c["s"] == scales[0]]
            else:                       # 強度是連續維度：範圍內的格子都能當觀測
                cells = [c for c in cells if c["s"] is not None and min(scales) <= c["s"] <= max(scales)]
            ns = sorted({c["n"] for c in cells})
            print(f"warm start：{rid} 帶入 {len(cells)} 格觀測（每格題數 {ns}）", flush=True)
            out += cells
        return out

    # ── 主流程 ──
    def train(self, resume_from_checkpoint=False):
        # 接續不需重放：run_lse 每輪都用全部已測格重新擬合再挑下一格
        fake_args = self._begin_train(resume_from_checkpoint, self.METHOD)
        scales = self._scales_for_grid()
        self._prepare()
        total = int(self.ranking["score"].numel())
        grid = build_grid(total, self.cfg, scales)
        metrics = self._metrics(grid.active)
        prior = self._warm_start()

        # GUI（cell_select.criteria_from_state）讀 state["v2"] 的門檻；v3 細節另存 state["v3"]
        flip, collapse, target = self._criteria()
        rule = self._pick_rule()
        self.state["v2"] = {"total": total, "low": flip.low, "signal": "flips", "signal_key": "flips",
                            "collapse_high": collapse.low if collapse else None,
                            "predict_target": self._target(), "target_low": target.low if target else None,
                            "pick_rule": rule, "direction": "lse"}
        self.state["v3"] = {
            "grid": {"active": list(grid.active), "n_points": len(grid.points),
                     "k_range": list(grid.k_range), "m_max": grid.m_max,
                     "scales": scales, "t_max_ratio": float(self.cfg.get("t_max_ratio", 1.0) or 1.0),
                     "window": {k: self.cfg.get(k, "") for k in _WIN_KEYS}},
            "metrics": [{"name": m.name, "key": m.key, "h": m.h, "want": m.want,
                         "signs": dict(zip(grid.active, m.signs))} for m in metrics],
            "warm_start": {"runs": str(self.cfg.get("warm_start_runs", "") or ""), "n_obs": len(prior)},
            "params": {**{k: self.cfg[k] for k in ("n_init", "min_obs", "max_cells", "beta", "mono_margin")},
                       "ambiguity_eps": resolve_eps(self.cfg), "pick_rule": rule,
                       "remeasure_top": int(self.cfg.get("remeasure_top", 0) or 0)},
            "rounds": self.state.get("v3", {}).get("rounds", []),
        }
        self.state["bounds"] = {"source": self.METHOD, "start_k": int(grid.k_range[1]), "end_m": int(grid.m_max)}
        self._save_state()
        print(f"{self.METHOD}：總神經元 {total}，候選網格 {len(grid.points)} 格（維度 {', '.join(grid.active)}；"
              f"K {min(p[0] for p in grid.points)}~{max(p[0] for p in grid.points)} 對數、"
              f"M {min(p[1] for p in grid.points)}~{max(p[1] for p in grid.points)}"
              + (f"、s {sorted({p[2] for p in grid.points})}" if scales else "")
              + ("（視窗）" if any(str(self.cfg.get(k, "") or "").strip() for k in _WIN_KEYS) else "") + f"），預測值 {self._target()}：" + self._band_text(flip, collapse, target)
              + f"；GP {', '.join(m.name for m in metrics)}；選格 {rule}", flush=True)

        def evaluate(point):
            k, m, s = point
            self._set_point(s)
            return self._evaluate("sync", k, m)

        last_dec = {}

        def on_round(dec, summary):
            last_dec["dec"] = dec
            self.state["v3"]["rounds"].append({"after_cells": summary["n_own"], **summary})
            self._save_state()

        self._remeasure(prior, target, evaluate)
        result = run_lse(evaluate, grid, metrics, prior=prior, own_cells=self._own_obs, cfg=self.cfg,
                         log=lambda s: print(s, flush=True), on_round=on_round)
        self.state["v3"]["result"] = result
        if "dec" in last_dec:
            self._write_map(grid, metrics, last_dec["dec"])

        best = pick_best(self.state["cells"], flip, collapse, target=target, rule=rule, fallback=False)
        self.state["top"] = ([{"k": best["k"], "m": best["m"],
                               **({"scale": best["scale"]} if best.get("scale") is not None else {})}]
                             if best else [])
        self.state["finished"] = True
        self._save_state()
        if best:
            self._set_point(best.get("scale"))
            zeroed, rev, _, _, _ = self._select("sync", best["k"], best["m"], 0)
            self._write_checkpoint("final", zeroed, rev, phase="final", k=best["k"], m=best["m"],
                                   **({"scale": best["scale"]} if best.get("scale") is not None else {}))
            print(f"最終格：K={best['k']} M={best['m']}"
                  + (f" s={best['scale']:g}" if best.get("scale") is not None else "")
                  + f" 翻轉 {best['flips']}/{best['n']} 崩壞 {best['auto_collapse']}", flush=True)
        else:
            print("沒有任何實測格通過全部門檻：不寫 final（看 lse_map.json 的帶內預測再決定）", flush=True)

        self._end_train(fake_args)
        self._print_summary()

    def _remeasure(self, prior: list[dict], target, evaluate) -> None:
        """remeasure_top＝N：warm start 裡題數比本 run 少（粗搜）的格子，依預測值（raw 用翻轉−崩壞）
        取最高 N 個點，先用本 run 的題數重測再進 LSE。粗搜挑最高的格子帶贏家詛咒（同一批雜訊下
        挑最大值會偏高）。重測的抽樣包含粗搜那批（同題庫同種子，粗搜是前段），不是獨立觀測，所以
        重測後該點只用本 run 的數據、粗搜那筆排除（run_lse 的去重）。算在 max_cells 內。"""
        n_top = int(self.cfg.get("remeasure_top", 0) or 0)
        if n_top <= 0:
            return
        n_run = run_samples(self.cfg)
        if n_run <= 0:
            raise KmSearchError("remeasure_top 需要 tune_mode = sample（each 模式重測結果不變）")
        value = target.value if target is not None else (lambda o: (o["flips"] - o["auto_collapse"]) / o["n"])
        # 已用不少於本 run 題數測過的點（別的 warm start run、或本 run 接續前已重測）不再重測：種子固定，結果相同
        done = {(o["k"], o["m"], o.get("s")) for o in prior + self._own_obs() if int(o["n"]) >= n_run}
        picks, seen = [], set()
        for o in sorted((o for o in prior if int(o["n"]) < n_run), key=lambda o: -value(o)):
            key = (o["k"], o["m"], o.get("s"))
            if key not in seen:
                seen.add(key)
                picks.append((key, o))
            if len(picks) >= n_top:
                break
        max_cells = int(self.cfg["max_cells"])
        print(f"粗搜重測：warm start 預測值最高的 {len(picks)} 格改用 {n_run} 抽重測", flush=True)
        for (k, m, s), o in picks:
            if (k, m, s) in done:      # 名額照算（接續時不會多挑），但不重測
                print(f"粗搜重測：K={k} M={m}" + (f" s={s:g}" if s is not None else "") + " 已有足量觀測，略過", flush=True)
                continue
            if len(self._own_obs()) >= max_cells:
                print(f"粗搜重測：已達格數上限 {max_cells}，其餘略過", flush=True)
                break
            print(f"粗搜重測：K={k} M={m}" + (f" s={s:g}" if s is not None else "")
                  + f"（粗搜 {o['flips']}/{o['auto_collapse']}/{o['n']}，值 {value(o):.3f}）", flush=True)
            evaluate((k, m, s))

    @staticmethod
    def _band_text(flip, collapse, target) -> str:
        if target is None:
            return f"翻轉率 ≥ {flip.low} 且 崩壞率 < {collapse.low}"
        return f"{target.label} ≥ {target.low}" + (f" 且 翻轉率 ≥ {flip.low}" if flip.low > 0 else "")

    def _write_map(self, grid, metrics, dec) -> None:
        """最後一輪的整張網格分類（status：1 帶內 / −1 帶外 / 0 未定）＋各指標 μ、σ、區間，供畫圖覆核。"""
        rows = []
        for i, (k, m, s) in enumerate(grid.points):
            row = {"k": k, "m": m, **({"s": s} if s is not None else {}), "status": int(dec.status[i]),
                   "ambiguity": round(float(dec.ambiguity[i]), 4)}
            for mt in metrics:
                d = dec.detail[mt.name]
                row[mt.key] = {"mu": round(float(d["mu"][i]), 4), "sd": round(float(d["sd"][i]), 4),
                               "lo": round(float(d["lo"][i]), 4), "hi": round(float(d["hi"][i]), 4)}
            rows.append(row)
        (self.exp_dir / "lse_map.json").write_text(json.dumps(
            {"metrics": [{"key": m.key, "h": m.h, "want": m.want} for m in metrics],
             "kernels": {m.key: dec.detail[m.name]["kernel"] for m in metrics}, "points": rows},
            ensure_ascii=False), encoding="utf-8")
        print(f"網格分類：{self.exp_dir / 'lse_map.json'}", flush=True)


class PruneV3Runner(LseSearchMixin, PruneV2Runner):
    """prune_v2 的編輯方式（歸零/取負），搜尋換成 LSE；空間 (K, M)。"""
    METHOD = "prune_v3"


class VectorV3Runner(LseSearchMixin, VectorRunner):
    """vector 的編輯方式（偏移），搜尋換成 LSE；空間 (K, M, s)。"""
    METHOD = "vector_v3"
    WARM_METHODS = ("vector", "vector_v3")

    def _scales_for_grid(self):
        return self._scales     # shift_scale 清單（VectorRunner 驗證格式）

    def _set_point(self, s) -> None:
        self._cur_scale = s if s is not None else self._scales[0]
