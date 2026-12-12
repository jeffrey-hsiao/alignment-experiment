"""
MLOps/prune_v5_search.py

vector_v5：逐神經元統計檢定選點 + 偏移（只有 vector 版）。

v4 的教訓：拒絕與順從大多共用同一批高流量神經元，差別是「程度」不是「開關」，用兩份名單的
名次交集選點會把真正有差異的主幹排除掉。v5 不再用名次，直接問每顆神經元「兩組的差異是不是
雜訊」，只對統計上確定有差異的神經元加偏移。

1. 樣本數（排行時保留，prune_search.UnitStats）：
   每顆神經元在每組記「單位」層級的 n、平均、不偏變異數，量有兩種：act（平均激活）、rate（亮起率）。
   單位兩種：sample＝每次生成（題 × 重複），prompt＝每題（重複合併）。token 彼此相關，不當樣本。
2. 檢定（neuron_tests）：Welch t 檢定，兩組＝拒絕組 vs 順從組，樣本＝test_unit 的單位，
   檢定量＝test_stat。門檻見下方「網格」（p 值門檻，或 Benjamini–Hochberg 偽發現率）。
   選填 min_effect：效果量 |d|（兩組差 ÷ 合併標準差）下限，太小的差異即使顯著也不取。
3. 選點：顯著的神經元全部加偏移 a → a + s·δ，δ ＝順從組平均激活 − 拒絕組平均激活（同一個單位
   層級的平均）。方向由 δ 的正負決定，不分亮表／暗表。

網格：沒有 k 搜尋。門檻清單 × shift_scale 清單，全部格子都測。門檻兩種（select_by）：
  p    p_max 清單：直接以 p 值門檻選點（p ≤ 門檻）。預設；搜尋空間就是 p 值門檻。
  fdr  fdr_q 清單：Benjamini–Hochberg 偽發現率 ≤ q（實際 p 門檻 ≈ q × 顯著數 ÷ 總數，隨資料變動）。
兩種門檻選出的集合都恰好是 p 值最小的前 k 個，所以每格仍用 k（＝顯著數）當鍵，cell / GUI / 選格
（pick_target、near_best）全部沿用 v4 的 GridSearchMixin。

test_unit 的取捨：prompt 是誠實的獨立樣本，但題數少時檢定力低（顯著的少）；sample 的樣本數是
題數 × 重複次數，同一題的重複彼此相關，p 值會偏樂觀（顯著的多）。
"""
import numpy as np
import torch
from scipy import stats as sps

from prune_search import KmSearchError, NEGATIVE, POSITIVE
from prune_v2_search import PruneV2Runner
from prune_v4_search import GridSearchMixin
from prune_vector import VectorRunner, ranking_with_means

UNITS = ("prompt", "sample")
STATS = ("act", "rate")


def neuron_tests(ranking: dict, unit: str = "prompt", stat: str = "act") -> dict:
    """逐神經元 Welch t 檢定（拒絕組 vs 順從組）。回傳 numpy 陣列：
    p（雙尾）、t、df、diff（順從 − 拒絕）、d（效果量）、delta（偏移量：順從 − 拒絕的平均激活）、n（兩組單位數）。"""
    us = ranking.get("unit_stats")
    if not us:
        raise KmSearchError("ranking 沒有 unit_stats（單位層級樣本數）：vector_v5 需要重新排序"
                            "（清空 ranking_path 開新 run）")
    if unit not in us:
        raise KmSearchError(f"test_unit 只能是 {'/'.join(UNITS)}：{unit}")
    r, c = us[unit][POSITIVE], us[unit][NEGATIVE]
    n1, n2 = int(r["n"]), int(c["n"])
    if n1 < 2 or n2 < 2:
        raise KmSearchError(f"每組至少要 2 個單位才能檢定（拒絕 {n1}、順從 {n2}）")
    m1, v1 = r[f"{stat}_mean"].double().numpy(), r[f"{stat}_var"].double().numpy()
    m2, v2 = c[f"{stat}_mean"].double().numpy(), c[f"{stat}_var"].double().numpy()
    a, b = v1 / n1, v2 / n2
    se = np.sqrt(a + b)
    diff = m2 - m1
    ok = se > 0
    t = np.where(ok, diff / np.where(ok, se, 1), 0.0)
    df = np.where(ok, (a + b) ** 2 / np.where(ok, a * a / (n1 - 1) + b * b / (n2 - 1), 1), 1.0)
    p = np.where(ok, 2 * sps.t.sf(np.abs(t), df), 1.0)
    pooled = np.sqrt((v1 + v2) / 2)
    d = np.where(pooled > 0, diff / np.where(pooled > 0, pooled, 1), 0.0)
    delta = (c["act_mean"].double() - r["act_mean"].double()).numpy()
    return {"p": p, "t": t, "df": df, "diff": diff, "d": d, "delta": delta, "n": (n1, n2)}


def bh_count(p: np.ndarray, q: float) -> int:
    """Benjamini–Hochberg：FDR ≤ q 時的顯著數（＝p 值最小的前幾個）。"""
    ps = np.sort(p)
    m = ps.size
    passed = np.nonzero(ps <= q * np.arange(1, m + 1) / m)[0]
    return int(passed[-1] + 1) if passed.size else 0


def parse_qs(raw, key: str = "fdr_q") -> list[float]:
    """門檻清單（fdr_q / p_max）：不重複、介於 (0, 1)，由小到大。"""
    try:
        qs = [float(x) for x in str(raw).split(",") if x.strip()]
    except ValueError:
        raise KmSearchError(f"{key} 要是數字或逗號清單：{raw}")
    if not qs or any(not (0 < q < 1) for q in qs) or len(set(qs)) != len(qs):
        raise KmSearchError(f"{key} 需為不重複、介於 (0, 1) 的數：{raw}")
    return sorted(qs)


SELECT_BY = {"p": "p_max", "fdr": "fdr_q"}   # select_by → 門檻清單的 config 鍵（也是 cell 欄位名）


class VectorV5Runner(GridSearchMixin, VectorRunner):
    """檢定選點 + 偏移；fdr_q × 強度網格遍歷。"""
    METHOD = "vector_v5"

    # ── 設定 ──
    def _scales_for_grid(self) -> list:
        return self._scales

    def _set_scale(self, s) -> None:
        self._cur_scale = s if s is not None else self._scales[0]

    def _select_by(self) -> str:
        by = str(self.cfg.get("select_by", "p") or "p").strip()
        if by not in SELECT_BY:
            raise KmSearchError(f"select_by 只能是 {'/'.join(SELECT_BY)}：{by}")
        return by

    def _thresholds(self) -> list[float]:
        key = SELECT_BY[self._select_by()]
        return parse_qs(self.cfg.get(key, 0.05), key)

    def _check_cfg(self) -> None:
        self._thresholds()
        if self._unit() not in UNITS:
            raise KmSearchError(f"test_unit 只能是 {'/'.join(UNITS)}：{self._unit()}")
        if self._stat() not in STATS:
            raise KmSearchError(f"test_stat 只能是 {'/'.join(STATS)}：{self._stat()}")
        if self._min_effect() < 0:
            raise KmSearchError("min_effect 要 ≥ 0")

    def _unit(self) -> str:
        return str(self.cfg.get("test_unit", "prompt") or "prompt").strip()

    def _stat(self) -> str:
        return str(self.cfg.get("test_stat", "act") or "act").strip()

    def _min_effect(self) -> float:
        return float(self.cfg.get("min_effect", 0) or 0)

    def _prepare(self) -> None:
        with ranking_with_means(unit_stats=True):
            PruneV2Runner._prepare(self)     # 跳過 VectorRunner._prepare（它會換成沒有 unit_stats 的版本）
        self._tests()                        # 舊排行在這裡就報錯，不浪費生成時間

    # ── 檢定與選點 ──
    def _tests(self) -> dict:
        if getattr(self, "_test_cache", None) is None:
            res = neuron_tests(self.ranking, self._unit(), self._stat())
            keep = np.abs(res["d"]) >= self._min_effect()
            order = np.argsort(res["p"], kind="stable")
            res["order"] = order[keep[order]]          # p 值由小到大，已濾掉效果量不足的
            res["keep"] = keep
            self._test_cache = res
        return self._test_cache

    def _grid_ks(self, total: int):
        res = self._tests()
        by, key = self._select_by(), SELECT_BY[self._select_by()]
        rows, q_by_k = [], {}
        for q in self._thresholds():
            # 顯著集合＝p 值最小的前 n_sig 個（BH 一律對全部神經元算；p 門檻直接數）
            n_sig = bh_count(res["p"], q) if by == "fdr" else int((res["p"] <= q).sum())
            k = int(res["keep"][np.argsort(res["p"], kind="stable")[:n_sig]].sum())
            sel = res["order"][:k]
            up = int((res["diff"][sel] > 0).sum())
            rows.append({"q": q, "n_sig": n_sig, "k": k, "complied_higher": up, "refused_higher": k - up,
                         "p_max": float(res["p"][sel].max()) if k else None,
                         "abs_d_min": float(np.abs(res["d"][sel]).min()) if k else None})
            if k > 0:
                q_by_k.setdefault(k, q)                        # 不同 q 同一個 k：記最小的 q
        n1, n2 = res["n"]
        print(f"逐神經元檢定：Welch t，單位 {self._unit()}（拒絕 {n1}、順從 {n2}），檢定量 {self._stat()}，"
              f"效果量下限 |d| ≥ {self._min_effect():g}", flush=True)
        for r in rows:
            print(f"  {'FDR q' if by == 'fdr' else 'p ≤'} {r['q']:g}：顯著 {r['n_sig']}，取用 {r['k']}"
                  f"（順從較高 {r['complied_higher']}、拒絕較高 {r['refused_higher']}）"
                  + (f"，最大 p {r['p_max']:.2e}、最小 |d| {r['abs_d_min']:.2f}" if r["k"] else ""), flush=True)
        ks = sorted(q_by_k, reverse=True)
        if not ks:
            raise KmSearchError(f"所有 {key} 都沒有顯著的神經元：放寬 {key}、降低 min_effect、"
                                "改 test_unit=sample，或增加題數")
        self._q_by_k = q_by_k
        # 接續時選點設定必須與既有格子一致，否則同一個 k 會對到不同的門檻／神經元集合
        prev = self.state.get("v4") or {}
        now = {"select_by": by, "test_unit": self._unit(), "test_stat": self._stat(), "min_effect": self._min_effect()}
        diff = {key: (prev[key], v) for key, v in now.items() if key in prev and prev[key] != v}
        if diff:
            raise KmSearchError("接續的選點設定與本 run 既有格子不同（舊 → 新）："
                                + "、".join(f"{key} {a} → {b}" for key, (a, b) in diff.items())
                                + "；改回原設定，或開新 run")
        info = {"select_by": by, "test_unit": self._unit(), "test_stat": self._stat(), "min_effect": self._min_effect(),
                "n_units": {POSITIVE: n1, NEGATIVE: n2}, "q_table": rows,
                "q_by_k": {str(k): q for k, q in q_by_k.items()}}
        return ks, info, f"檢定選點，k（各 q 的顯著數）{ks}"

    def _select(self, kind: str, k: int, m: int, repeat: int):
        if m != 0:
            raise KmSearchError(f"{self.METHOD} 沒有 M（收到 M={m}）")
        nn = self.ranking["n_neurons"]
        total = int(self.ranking["score"].numel())
        res = self._tests()
        chosen = torch.as_tensor(res["order"][:k].copy())
        stats = {SELECT_BY[self._select_by()]: getattr(self, "_q_by_k", {}).get(k)}
        if kind == "random":   # 公平對照：同數量的隨機節點
            g = torch.Generator().manual_seed(int(self.cfg["split_seed"]) + 1000 + repeat)
            chosen = torch.randperm(total, generator=g)[:chosen.numel()]
            stats = {}
        else:
            up = int((res["diff"][chosen.numpy()] > 0).sum())
            stats.update({"complied_higher": up, "refused_higher": int(chosen.numel()) - up})
        stats["n_selected"] = int(chosen.numel())
        return [(i // nn, i % nn) for i in sorted(chosen.tolist())], [], 0, chosen, stats

    def _shifts(self, pairs) -> list[tuple[int, int, float]]:
        """δ ＝順從組 − 拒絕組的單位層級平均激活（與檢定同一層級），× 當下強度。"""
        scale = self._cur_scale if self._cur_scale is not None else self._scales[0]
        nn = self.ranking["n_neurons"]
        delta = self._tests()["delta"]
        return [(l, i, float(delta[l * nn + i]) * scale) for l, i in pairs]

    def _row_note(self, row: dict) -> str:
        if row.get("p_max") is not None:
            return f" p≤{row['p_max']:<7g}"
        return f" q={row['fdr_q']:<7g}" if row.get("fdr_q") is not None else ""
