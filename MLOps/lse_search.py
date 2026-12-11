"""
MLOps/lse_search.py

prune_v3 / vector_v3 的搜尋演算法：**單調支配 + 帶趨勢的 GP + LSE（Level Set Estimation）**。
純演算法，不依賴 torch：只吃「已測格子」、吐「下一格要測哪裡」，訓練端與離線模擬共用。

目標不是找一個最佳點，而是把整個候選網格分類成「在安全帶內／外」：
    安全帶 = 翻轉率 ≥ flip_low  且  崩壞率 < collapse_high
兩個指標各配一個 GP，每輪流程（變數名與說明文件一致）：

  1. 已測資料 xᵢ（網格座標）、yᵢ（翻轉率 flips/n 或崩壞率 auto_collapse/n）
  2. 趨勢 m(x) = c + bᵀu(x)：受約束最小平方（單調維度 b 的符號固定），殘差 yᵢ − m(xᵢ)
  3. 殘差 GP（Matern 2.5 + ARD + 白雜訊；超參數從殘差擬合，避免趨勢被算兩次）
  4. 每個候選格：μ(x) = m(x) + 殘差預測、σ(x)（σ 只看已測位置，不看測值）
  5. GP 區間 [μ − βσ, μ + βσ]
  6. 單調硬界：比我「弱」的已測點測值 − δ 當下界、比我「強」的已測點測值 + δ 當上界
     （只在宣告為單調的維度比大小；未宣告的維度必須相等才可比）
  7. 最終區間 = GP 區間 ∩ 單調區間（兩者矛盾時——雜訊造成——退回 GP 區間）
  8. 分類：區間完全在門檻一側就定案；其餘算歧義度 a = min(上界 − h, h − 下界)
  9. 兩個指標都沒定案出局的格子，歧義度取未定案者的最大值；挑歧義度最大的未測格去測。
     最大歧義度 ≤ ambiguity_eps 或格數用完即停。

為什麼不重測同一格：抽樣生成的亂數種子每格固定，重測會得到一模一樣的結果，沒有新資訊。
resume 不需要重放：下一格只由「目前所有已測格」決定，重新擬合一次即可接著挑。
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np

from cell_select import ThresholdCriterion

DIMS = ("k", "m", "s")


class LseConfigError(ValueError):
    pass


# ── 設定解析 ──────────────────────────────────────────────────────────────────

def parse_mono(spec: str, active: tuple[str, ...]) -> dict[str, int]:
    """'k+,s+,m-' → {'k': 1, 's': 1, 'm': -1}。只接受目前有效的維度（prune 沒有 s）。
    沒列到的維度＝方向未知：GP 自己學，支配比較時該維度必須相等。"""
    out: dict[str, int] = {}
    for tok in str(spec or "").replace(" ", "").split(","):
        if not tok:
            continue
        if len(tok) != 2 or tok[0] not in DIMS or tok[1] not in "+-":
            raise LseConfigError(f"單調方向格式是 k+ / m- / s+ 以逗號分隔：{spec!r}")
        if tok[0] not in active:
            raise LseConfigError(f"單調方向 {tok} 的維度 {tok[0]} 不在這個方法的搜尋空間 {active}")
        out[tok[0]] = 1 if tok[1] == "+" else -1
    return out


@dataclass
class Grid:
    """候選網格。points[i] = (k, m, s)；s 為 None 表示沒有強度維（prune_v3）。"""
    points: list[tuple]
    active: tuple[str, ...]
    k_range: tuple[float, float]
    m_max: float
    s_range: tuple[float, float] | None

    def encode(self, pts) -> np.ndarray:
        """(k, m, s) → [0,1]^d：log K、M 線性、s 線性。網格外的點（warm start）照算，可超出 [0,1]。"""
        rows = []
        lo, hi = math.log(self.k_range[0]), math.log(self.k_range[1])
        for k, m, s in pts:
            r = [(math.log(max(1, k)) - lo) / max(1e-9, hi - lo)]
            if "m" in self.active:
                r.append(m / self.m_max if self.m_max > 0 else 0.0)
            if "s" in self.active:
                a, b = self.s_range
                r.append((s - a) / (b - a) if b > a else 0.0)
            rows.append(r)
        return np.asarray(rows, dtype=float).reshape(len(rows), len(self.active))

    def raw(self, pts) -> np.ndarray:
        """支配比較用的原始座標（K、M、s 本身；比大小不需要正規化）。"""
        cols = {"k": 0, "m": 1, "s": 2}
        return np.asarray([[float(p[cols[d]]) for d in self.active] for p in pts],
                          dtype=float).reshape(len(pts), len(self.active))


def build_grid(total: int, cfg, scales: list[float] | None) -> Grid:
    """依 config 建候選網格：K 對數刻度、M 線性（含 0）、強度取 shift_scale 清單。
    K + M 不得超過 t_max_ratio × 總神經元。"""
    k_min = max(1, round(float(cfg["k_min_ratio"]) * total))
    k_max = max(k_min + 1, round(float(cfg["k_max_ratio"]) * total))
    k_pts = max(2, int(cfg["k_points"]))
    m_max = round(float(cfg["m_max_ratio"]) * total)
    m_pts = max(1, int(cfg["m_points"]))
    t_cap = round(min(1.0, float(cfg.get("t_max_ratio", 1.0) or 1.0)) * total)

    ks = sorted({int(round(v)) for v in np.geomspace(k_min, k_max, k_pts)})
    ms = sorted({int(round(v)) for v in np.linspace(0, m_max, m_pts)}) if m_pts > 1 and m_max > 0 else [0]
    ss = list(scales) if scales else [None]
    active = ("k",) + (("m",) if len(ms) > 1 else ()) + (("s",) if scales and len(scales) > 1 else ())
    pts = [(k, m, s) for s in ss for m in ms for k in ks if k + m <= t_cap]
    if not pts:
        raise LseConfigError("候選網格是空的：檢查 k_min/k_max/m_max/t_max_ratio")
    s_range = (min(ss), max(ss)) if "s" in active else None
    return Grid(pts, active, (float(k_min), float(k_max)), float(m_max), s_range)


# ── 2–5. 趨勢 + 殘差 GP ───────────────────────────────────────────────────────

class TrendGP:
    """μ(x) = m(x) + 殘差 GP；m(x) = c + bᵀu，b 的符號依單調方向約束（未宣告的維度不約束）。"""

    def __init__(self, signs: list[int], *, seed: int = 0):
        self.signs = signs          # 每個維度：+1 / −1 / 0（未知）
        self.seed = seed
        self.coef = None
        self.gp = None
        self.prior_sd = 0.5         # 資料太少時的寬區間

    def _design(self, U: np.ndarray) -> np.ndarray:
        return np.hstack([np.ones((len(U), 1)), U])

    def fit(self, U: np.ndarray, y: np.ndarray) -> "TrendGP":
        from scipy.optimize import lsq_linear
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

        n, d = U.shape
        if n == 0:
            return self
        # 趨勢：資料點至少 2(d+1) 個才擬合斜率，否則只用常數（避免少量資料擬出亂飛的線）
        if n >= 2 * (d + 1):
            lb = [-np.inf] + [0.0 if s > 0 else -np.inf for s in self.signs]
            ub = [np.inf] + [np.inf if s >= 0 else 0.0 for s in self.signs]
            self.coef = lsq_linear(self._design(U), y, bounds=(lb, ub)).x
        else:
            self.coef = np.r_[y.mean(), np.zeros(d)]
        resid = y - self._design(U) @ self.coef
        if n < 3:
            return self
        kernel = (ConstantKernel(0.02, (1e-4, 1.0))
                  * Matern(length_scale=[0.3] * d, length_scale_bounds=(0.03, 5.0), nu=2.5)
                  + WhiteKernel(0.005, (1e-4, 0.05)))
        self.gp = GaussianProcessRegressor(kernel, normalize_y=False, n_restarts_optimizer=2,
                                           random_state=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # 超參數撞邊界的 ConvergenceWarning 不影響使用
            self.gp.fit(U, resid)
        return self

    def predict(self, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """回傳 (μ, σ)。σ 是「函數值」的不確定度（扣掉白雜訊那一項）。"""
        if self.coef is None:
            return np.full(len(U), 0.5), np.full(len(U), self.prior_sd)
        trend = self._design(U) @ self.coef
        if self.gp is None:
            return trend, np.full(len(U), self.prior_sd)
        mu, sd = self.gp.predict(U, return_std=True)
        noise = self.gp.kernel_.k2.noise_level   # 預測的 std 含白雜訊；函數值不確定度要扣掉
        sd = np.sqrt(np.clip(sd ** 2 - noise, 1e-12, None))
        return trend + mu, sd

    def describe(self) -> str:
        if self.gp is None:
            return "（資料不足，未擬合 GP）"
        return str(self.gp.kernel_)


# ── 6. 單調硬界 ───────────────────────────────────────────────────────────────

def mono_bounds(obs_raw: np.ndarray, y: np.ndarray, margin: np.ndarray,
                cand_raw: np.ndarray, signs: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """每個候選格的單調 [下界, 上界]（沒有可比的已測點時為 −inf / +inf）。
    signs[d]=+1：值隨該維度遞增；−1：遞減；0：未知（必須相等才可比）。
    「比我弱」的點 xᵢ ≼ x：遞增維 xᵢ ≤ x、遞減維 xᵢ ≥ x、未知維相等 → 我 ≥ yᵢ − δ。"""
    lo = np.full(len(cand_raw), -np.inf)
    hi = np.full(len(cand_raw), np.inf)
    if len(obs_raw) == 0 or not any(signs):
        return lo, hi
    O = obs_raw[None, :, :]       # 1 × n × d
    C = cand_raw[:, None, :]      # c × 1 × d
    weaker = np.ones((len(cand_raw), len(obs_raw)), dtype=bool)
    stronger = np.ones_like(weaker)
    for d, s in enumerate(signs):
        if s > 0:
            weaker &= O[..., d] <= C[..., d]
            stronger &= O[..., d] >= C[..., d]
        elif s < 0:
            weaker &= O[..., d] >= C[..., d]
            stronger &= O[..., d] <= C[..., d]
        else:
            eq = np.isclose(O[..., d], C[..., d])
            weaker &= eq
            stronger &= eq
    low_vals = np.where(weaker, (y - margin)[None, :], -np.inf)
    high_vals = np.where(stronger, (y + margin)[None, :], np.inf)
    return low_vals.max(axis=1), high_vals.min(axis=1)


# ── 7–9. 分類與選格 ───────────────────────────────────────────────────────────

@dataclass
class Metric:
    """一個指標＝cell_select 的 ThresholdCriterion（欄位、門檻、比例換算、達標判定都用它，
    不另寫一套）＋ LSE 需要的兩項：
      want='above'：達標才好（翻轉：翻轉率 ≥ flip_low）
      want='below'：達標是壞事（崩壞：崩壞率 ≥ collapse_high 即崩壞過多，與 pick_best 同語意）
      signs：每個搜尋維度的單調方向（+1 / −1 / 0＝未知）
    值不是 [0,1] 比例的指標（如 div 換算值）另給：
      scale：擬合前 y 除以它、預測再乘回（讓 GP 的振幅 / 雜訊邊界維持在比例尺度）
      bounds：預測區間的合理值域（clip 用）
      margin_mult：單調界的雜訊邊際倍數（一次「次數」雜訊在這個指標上放大幾倍）"""
    crit: ThresholdCriterion
    want: str
    signs: list[int]
    scale: float = 1.0
    bounds: tuple = (0.0, 1.0)
    margin_mult: float = 1.0

    @property
    def name(self) -> str:
        return self.crit.label

    @property
    def key(self) -> str:
        return self.crit.key

    @property
    def h(self) -> float:
        return self.crit.low


@dataclass
class Decision:
    status: np.ndarray            # 每個候選：1＝確定在帶內、−1＝確定在帶外、0＝未定
    ambiguity: np.ndarray
    detail: dict = field(default_factory=dict)   # 每個指標的 μ、σ、lo、hi（給紀錄與診斷）


def classify(grid: Grid, metrics: list[Metric], observations: list[dict], *,
             beta: float, margin_counts: float, seed: int = 0) -> Decision:
    """對整張網格做一次 2–8 步。observations：[{k, m, s, n, <metric.key>...}]。"""
    U_c = grid.encode(grid.points)
    R_c = grid.raw(grid.points)
    obs_pts = [(o["k"], o["m"], o.get("s")) for o in observations]
    U_o = grid.encode(obs_pts) if obs_pts else np.zeros((0, len(grid.active)))
    R_o = grid.raw(obs_pts) if obs_pts else np.zeros((0, len(grid.active)))
    n = np.asarray([max(1, int(o["n"])) for o in observations], dtype=float)

    status = np.ones(len(grid.points), dtype=int)     # 先假設在帶內，逐指標否決
    amb = np.zeros(len(grid.points))
    undecided_any = np.zeros(len(grid.points), dtype=bool)
    out = np.zeros(len(grid.points), dtype=bool)
    detail = {}
    for mt in metrics:
        y = np.asarray([mt.crit.value(o) for o in observations], dtype=float)
        gp = TrendGP(mt.signs, seed=seed).fit(U_o, y / mt.scale)
        mu, sd = gp.predict(U_c)
        mu, sd = mu * mt.scale, sd * mt.scale
        lo, hi = mono_bounds(R_o, y, mt.margin_mult * margin_counts / n if len(n) else n, R_c, mt.signs)
        g_lo, g_hi = mu - beta * sd, mu + beta * sd
        f_lo, f_hi = np.maximum(g_lo, lo), np.minimum(g_hi, hi)
        clash = f_lo > f_hi                       # 雜訊讓單調界與 GP 互相矛盾 → 退回 GP 區間
        f_lo[clash], f_hi[clash] = g_lo[clash], g_hi[clash]
        f_lo, f_hi = np.clip(f_lo, *mt.bounds), np.clip(f_hi, *mt.bounds)
        # 區間版的 ThresholdCriterion.reached（值 ≥ h 為達標）：整段 ≥ h 確定達標、整段 < h 確定未達
        reached, missed = f_lo >= mt.h, f_hi < mt.h
        good, bad = (reached, missed) if mt.want == "above" else (missed, reached)
        und = ~good & ~bad
        a = np.where(und, np.minimum(f_hi - mt.h, mt.h - f_lo), 0.0)
        out |= bad
        undecided_any |= und
        amb = np.maximum(amb, a)
        detail[mt.name] = {"mu": mu, "sd": sd, "lo": f_lo, "hi": f_hi, "mono_cut": (~clash) & (
            (lo > g_lo) | (hi < g_hi)), "kernel": gp.describe()}
    status[undecided_any] = 0
    status[out] = -1
    amb[out] = 0.0                                 # 任一指標確定出局 → 不必再測
    return Decision(status, amb, detail)


def farthest_point(grid: Grid, measured: list[tuple]) -> int:
    """初始設計：挑離所有已測點最遠的候選（正規化座標）；沒有已測點時挑網格中心最近者。
    結果確定（同距離取索引小者），resume 會挑到同一格。"""
    U = grid.encode(grid.points)
    if not measured:
        center = (U.min(axis=0) + U.max(axis=0)) / 2
        return int(np.argmin(((U - center) ** 2).sum(axis=1)))
    M = grid.encode(measured)
    d = ((U[:, None, :] - M[None, :, :]) ** 2).sum(axis=2).min(axis=1)
    return int(np.argmax(d))


def choose_next(grid: Grid, decision: Decision, measured: set) -> int | None:
    """未測格中歧義度最大者（同分取索引小者＝K、M、s 較小）；全部 0 回 None。"""
    best, best_a = None, 0.0
    for i, p in enumerate(grid.points):
        if p in measured:
            continue
        if decision.ambiguity[i] > best_a:
            best, best_a = i, float(decision.ambiguity[i])
    return best


# ── 主迴圈 ────────────────────────────────────────────────────────────────────

def run_lse(evaluate, grid: Grid, metrics: list[Metric], *, prior: list[dict],
            own_cells, cfg, log=print, on_round=None) -> dict:
    """evaluate(point) → cell（內建快取）。prior＝warm start 觀測（別的 run 測過、條件相同）。
    own_cells() → 本 run 目前所有已測格（觀測格式）。回傳最後一次的摘要。"""
    n_init = int(cfg["n_init"])
    min_obs = int(cfg.get("min_obs", 0) or 0)
    max_cells = int(cfg["max_cells"])
    eps = float(cfg["ambiguity_eps"])
    beta = float(cfg["beta"])
    margin = float(cfg["mono_margin"])
    seed = int(cfg.get("split_seed", 0) or 0)

    summary = {}
    while True:
        own = own_cells()
        obs = prior + own
        measured = {(o["k"], o["m"], o.get("s")) for o in own}
        if len(own) >= max_cells:
            log(f"LSE：已達格數上限 {max_cells}，停止")
            summary["stop"] = "max_cells"
            break
        if len(obs) < n_init:
            idx = farthest_point(grid, [(o["k"], o["m"], o.get("s")) for o in obs])
            reason, dec = "初始設計（最遠點）", None
        else:
            dec = classify(grid, metrics, obs, beta=beta, margin_counts=margin, seed=seed)
            idx = choose_next(grid, dec, measured)
            n_in, n_out = int((dec.status == 1).sum()), int((dec.status == -1).sum())
            n_und = int((dec.status == 0).sum())
            top_a = float(dec.ambiguity.max()) if len(dec.ambiguity) else 0.0
            summary = {"n_obs": len(obs), "n_own": len(own), "in": n_in, "out": n_out,
                       "undecided": n_und, "max_ambiguity": round(top_a, 4)}
            if on_round:
                on_round(dec, summary)
            log(f"LSE：觀測 {len(obs)}（本 run {len(own)}）→ 帶內 {n_in}、帶外 {n_out}、未定 {n_und}，"
                f"最大歧義度 {top_a:.3f}")
            if idx is None or top_a <= eps:
                if len(obs) >= min_obs:
                    log(f"LSE：最大歧義度 {top_a:.3f} ≤ {eps}，分類完成")
                    summary["stop"] = "converged"
                    break
                # 觀測太少時 GP 的 σ_f 容易估得過小，整張網格被過早判定（例：非單調的指標，初始點
                # 剛好沒落在高點附近）。不收斂，改測最遠點，直到觀測數達 min_obs。
                idx = farthest_point(grid, [(o["k"], o["m"], o.get("s")) for o in obs])
                reason = f"補探索（歧義度已低，但觀測 {len(obs)} < min_obs {min_obs}）"
                dec = None
            else:
                reason = f"歧義度 {dec.ambiguity[idx]:.3f}"
        if idx is None or grid.points[idx] in measured:
            log("LSE：沒有可測的未測格，停止")
            summary["stop"] = "exhausted"
            break
        k, m, s = grid.points[idx]
        if dec is not None:
            parts = []
            for mt in metrics:
                d = dec.detail[mt.name]
                parts.append(f"{mt.name} μ={d['mu'][idx]:.2f} σ={d['sd'][idx]:.2f} "
                             f"[{d['lo'][idx]:.2f},{d['hi'][idx]:.2f}]")
            reason += "；" + "；".join(parts)
        log(f"LSE 下一格：K={k} M={m}" + (f" s={s:g}" if s is not None else "") + f"（{reason}）")
        evaluate(grid.points[idx])
    return summary
