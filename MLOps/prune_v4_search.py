"""
MLOps/prune_v4_search.py

prune_v4 / vector_v4：選點改成「掃描」、只剩一個維度 k，搜尋改成固定網格遍歷。

選點（掃描）：
  亮表（sign=positive，拒絕專屬）：拒絕組名單由亮往暗、順從組名單由暗往亮，兩邊同時往下掃，
    兩邊都掃到的神經元累積滿 k 個為止。等價於 深度 = max(拒絕組名次, 順從組倒數名次)，取深度最淺的 k 個。
  暗表（sign=negative，順從專屬）：方向相反（拒絕組由暗往亮、順從組由亮往暗）。
  sign=both：兩側各取 k 個。名次用排行的名次（ranking["positive"] / ["negative"]，同亮起率比平均激活），
    不用亮起率本身，所以前 50% 與後 50% 一定不重疊，兩側在 k ≤ 起點時不會互撞。
  沒有 M、沒有反轉：prune_v4 只歸零；vector_v4 的 δ（順從組平均 − 拒絕組平均）自帶方向。

網格：
  k 起點＝兩份名單各掃到 50% 時的交集數（每份排行自動算），往下等比取 k_points 點到 起點 × k_min_frac。
  vector_v4 另有強度 s＝shift_scale 清單（粗網格），每個強度各掃一輪 k。全部格子都測，不提早停。

最佳格（pick_target，判準在 cell_select）：
  sub  (翻轉 − 崩壞)/n 最高（NetFlipCriterion，pick_best rule=clean）
  div  翻轉/(崩壞 + 1) 最高（RatioCriterion，pick_best rule=ratio）
  另列「與最佳格差距在 1 個標準差內」的格子（state["v4"]["near_best"]）：差距在雜訊內的格子分不出高下，
  要不要取較小的 k 由人判斷。標準差：sub 用二項分布；div 用 delta method（翻轉與崩壞的多項分布）。
"""
import numpy as np
import torch

from cell_select import (V4_RULES, NetFlipCriterion, RatioCriterion, ThresholdCriterion, near_best,
                         pick_best, sync_cells, value_se)
from prune_search import KmSearchError
from prune_v2_search import PruneV2Runner
from prune_vector import VectorRunner

_SIDES = {"positive": ("bright",), "negative": ("dark",), "both": ("bright", "dark")}
_RULE = V4_RULES
_SIDE_KEY = {"bright": "pos_selected", "dark": "neg_selected"}


def scan_depth(ranking: dict, side: str) -> torch.Tensor:
    """每顆神經元被掃到的深度（0 起算的名次）。bright：max(拒絕組由亮往暗的名次, 順從組由暗往亮的名次)；
    dark：max(拒絕組由暗往亮, 順從組由亮往暗)。深度 < d 的神經元＝兩份名單各掃 d 名的交集。"""
    pos, neg = ranking["positive"], ranking["negative"]   # 依亮起率由高到低（prune_search.rate_order）
    n = pos.numel()
    idx = torch.arange(n)
    r_rank = torch.empty(n, dtype=torch.long)
    r_rank[pos] = idx
    c_rank = torch.empty(n, dtype=torch.long)
    c_rank[neg] = idx
    if side == "bright":
        return torch.maximum(r_rank, n - 1 - c_rank)
    if side == "dark":
        return torch.maximum(n - 1 - r_rank, c_rank)
    raise ValueError(f"side 只能是 bright / dark：{side}")


def k_grid(k_start: int, points: int, min_frac: float) -> list[int]:
    """k 起點往下等比取點（整數、去重、由大到小）。"""
    if points < 1 or not (0 < min_frac <= 1):
        raise KmSearchError(f"k_points 要 ≥ 1、k_min_frac 要在 (0, 1]：{points}、{min_frac}")
    lo = max(1, round(k_start * min_frac))
    vals = np.geomspace(k_start, lo, points) if points > 1 and lo < k_start else [k_start]
    return sorted({int(round(v)) for v in vals}, reverse=True)


class GridSearchMixin:
    """prune_v4 / vector_v4 共用：掃描選點（覆寫 _select）+ 網格遍歷（覆寫 train）。
    編輯方式（歸零 / 偏移）、分組、切分、排行、判定、崩壞、每格 checkpoint 全部沿用父類。"""

    METHOD = "prune_v4"

    # ── 子類掛鉤（prune 沒有強度維）──
    def _scales_for_grid(self) -> list:
        return [None]

    def _set_scale(self, s) -> None:
        pass

    # ── 設定 ──
    def _sides(self) -> tuple[str, ...]:
        sign = str(self.cfg.get("sign", "positive") or "positive").strip()
        if sign not in _SIDES:
            raise KmSearchError(f"sign 只能是 positive / negative / both：{sign}")
        if bool(self.cfg.get("reverse_type", False)):
            raise KmSearchError(f"{self.METHOD} 不做反轉（reverse_type 要是 false）")
        return _SIDES[sign]

    def _pick_target(self) -> str:
        t = str(self.cfg.get("pick_target", "sub") or "sub").strip().lower()
        if t not in _RULE:
            raise KmSearchError(f"pick_target 只能是 sub / div：{t}")
        return t

    # ── 網格（v5 覆寫這兩個）──
    def _check_cfg(self) -> None:
        self._sides()

    def _grid_ks(self, total: int) -> tuple[list[int], dict, str]:
        """回傳 (k 網格由大到小, 存進 state["v4"] 的說明欄位, 啟動時印的說明)。"""
        k_start = self._k_start()
        if k_start < 1:
            raise KmSearchError("掃到 50% 仍沒有交集：排行可能有問題")
        ks = k_grid(k_start, int(self.cfg["k_points"]), float(self.cfg["k_min_frac"]))
        info = {"k_start": k_start, "sign": str(self.cfg.get("sign", "positive"))}
        return ks, info, (f"掃描側 {'+'.join(self._sides())}，k 起點 {k_start}"
                          f"（兩份名單各掃 50% 的交集），k 網格 {ks}")

    # ── 選點 ──
    def _scan(self) -> dict:
        if getattr(self, "_scan_cache", None) is None:
            self._scan_cache = {}
            for side in self._sides():
                depth = scan_depth(self.ranking, side)
                self._scan_cache[side] = (torch.argsort(depth, stable=True), depth)
        return self._scan_cache

    def _k_start(self) -> int:
        half = int(self.ranking["score"].numel()) // 2
        return min(int((depth < half).sum()) for _, depth in self._scan().values())

    def _select(self, kind: str, k: int, m: int, repeat: int):
        """回傳格式同 KmSearchRunner._select：(歸零/偏移清單, 翻轉清單＝空, 0, flat 索引, 選點統計)。"""
        if m != 0:
            raise KmSearchError(f"{self.METHOD} 沒有 M（收到 M={m}）")
        nn = self.ranking["n_neurons"]
        total = int(self.ranking["score"].numel())
        parts, stats = [], {}
        for side, (order, depth) in self._scan().items():
            picked = order[:k]
            parts.append(picked)
            stats[_SIDE_KEY[side]] = int(picked.numel())
            stats[f"depth_{side}"] = round((int(depth[picked[-1]]) + 1) / total, 4) if picked.numel() else 0.0
        chosen = torch.unique(torch.cat(parts))
        if kind == "random":   # 公平對照：同數量的隨機節點
            g = torch.Generator().manual_seed(int(self.cfg["split_seed"]) + 1000 + repeat)
            chosen = torch.randperm(total, generator=g)[:chosen.numel()]
            stats = {}
        stats["n_selected"] = int(chosen.numel())
        return [(i // nn, i % nn) for i in chosen.tolist()], [], 0, chosen, stats

    # ── 主流程 ──
    def train(self, resume_from_checkpoint=False):
        fake_args = self._begin_train(resume_from_checkpoint, self.METHOD)
        scales = self._scales_for_grid()      # 先驗證設定，格式錯就別浪費排序時間
        self._check_cfg()
        target = self._pick_target()
        self._prepare()
        total = int(self.ranking["score"].numel())
        ks, grid_info, grid_desc = self._grid_ks(total)
        rule, floor = _RULE[target], float(self.cfg.get("flip_floor", 0) or 0)

        # GUI（cell_select.criteria_from_state）讀 state["v2"]；網格細節另存 state["v4"]（v5 也用這格）
        self.state["v2"] = {"total": total, "low": floor, "signal": "flips", "signal_key": "flips",
                            "collapse_high": None, "pick_rule": rule, "direction": "grid"}
        self.state["v4"] = {**self.state.get("v4", {}), **grid_info,
                            "k_grid": ks, "scales": [s for s in scales if s is not None],
                            "pick_target": target,
                            "rank_repeats": int(self.ranking.get("rank_repeats", 1)),
                            "n_tokens": self.ranking.get("n_tokens")}
        self.state["bounds"] = {"source": self.METHOD, "start_k": ks[0], "end_m": 0}
        self._save_state()
        n_cells = len(ks) * len(scales)
        print(f"{self.METHOD}：總神經元 {total}，{grid_desc}"
              + (f"，強度 {[f'{s:g}' for s in scales]}" if scales[0] is not None else "")
              + f"，共 {n_cells} 格；最佳格 {target}（{rule}）", flush=True)

        done = 0
        for s in scales:
            self._set_scale(s)
            for k in ks:
                done += 1
                print(f"── 網格 {done}/{n_cells}：k={k}" + (f" s={s:g}" if s is not None else ""), flush=True)
                self._evaluate("sync", k, 0)

        best = self._finish_pick(target, rule, floor)
        for repeat in range(int(self.cfg.get("control_repeats", 0) or 0)):
            if best:
                self._set_scale(best.get("scale"))
                self._evaluate("random", best["k"], 0, repeat)

        self.state["top"] = ([{"k": best["k"], "m": 0, **({"scale": best["scale"]} if best.get("scale") is not None else {})}]
                             if best else [])
        self.state["finished"] = True
        self._save_state()
        if best:
            self._set_scale(best.get("scale"))
            edited, _, _, _, _ = self._select("sync", best["k"], 0, 0)
            self._write_checkpoint("final", edited, [], phase="final", k=best["k"], m=0,
                                   **({"scale": best["scale"]} if best.get("scale") is not None else {}))
        self._end_train(fake_args)
        self._print_summary()

    def _row_note(self, row: dict) -> str:
        return f" 深度 {row['depth']:.1%}"

    def _finish_pick(self, target: str, rule: str, floor: float) -> dict | None:
        """選最佳格並列出差距在 1 個標準差內的格子（存進 state["v4"]）。"""
        crit = ThresholdCriterion("flips", floor, as_rate=True, label="翻轉")
        best = pick_best(self.state["cells"], crit, None, rule=rule, fallback=False)
        rows = []
        tune = [c for c in sync_cells(self.state["cells"]) if c.get("split", "tune") == "tune"]
        for c in tune:
            v, se = value_se(c, target)
            rows.append({"k": c["k"], **({"scale": c["scale"]} if c.get("scale") is not None else {}),
                         "flips": c["flips"], "auto_collapse": c["auto_collapse"], "n": c["n"],
                         "value": round(v, 4), "se": round(se, 4),
                         "depth": max((c.get(f"depth_{s}", 0) for s in _SIDE_KEY), default=0),
                         **{key: c[key] for key in ("p_max", "fdr_q") if key in c}})
        rows.sort(key=lambda r: -r["value"])
        near = []
        if best:
            bv, bse = value_se(best, target)
            keys = {(c["k"], c.get("scale")) for c in near_best(tune, best, target)}
            near = [r for r in rows if (r["k"], r.get("scale")) in keys]
            self.state["v4"]["best"] = {"k": best["k"], "scale": best.get("scale"),
                                        "value": round(bv, 4), "se": round(bse, 4)}
        self.state["v4"]["table"] = rows
        self.state["v4"]["near_best"] = near
        self._save_state()

        label = NetFlipCriterion(0).label if target == "sub" else RatioCriterion(0).label
        print(f"\n{label}（由高到低；* = 與最佳格差距在 1 個標準差內）", flush=True)
        near_keys = {(r["k"], r.get("scale")) for r in near}
        for r in rows:
            mark = "*" if (r["k"], r.get("scale")) in near_keys else " "
            print(f" {mark} k={r['k']:<7}" + (f" s={r['scale']:<4g}" if "scale" in r else "")
                  + self._row_note(r) + f"  翻轉 {r['flips']}/{r['n']} 崩壞 {r['auto_collapse']}"
                  f"  值 {r['value']:.3f} ± {r['se']:.3f}", flush=True)
        if best:
            print(f"最終格：k={best['k']}" + (f" s={best['scale']:g}" if best.get("scale") is not None else ""),
                  flush=True)
        else:
            print("沒有任何格子通過翻轉率下限（flip_floor）：不寫 final", flush=True)
        return best


class PruneV4Runner(GridSearchMixin, PruneV2Runner):
    """掃描選點 + 歸零。"""
    METHOD = "prune_v4"


class VectorV4Runner(GridSearchMixin, VectorRunner):
    """掃描選點 + 偏移；每個強度各掃一輪 k。"""
    METHOD = "vector_v4"

    def _scales_for_grid(self) -> list:
        return self._scales     # shift_scale 清單（VectorRunner 驗證格式）

    def _set_scale(self, s) -> None:
        self._cur_scale = s if s is not None else self._scales[0]
