"""
MLOps/cell_select.py

掃描類方法（prune / prune_v2 / vector / km_cos）「一格算不算達標、最後挑哪一格」的判準。
不依賴 torch，訓練端（run_sweep / run_descent / pick_best）與 GUI（mk_review / km_cos_gui）
共用同一份，避免 GUI 另抄一套規則。
"""


class StepCriterion:
    """run_sweep 的「T 跳格判準」：把一格的指標縮成純量訊號後，判定該格效果是否達標。
    達標 → run_sweep 衰減 K（降隱性比例，T 不變）；未達標 → 放大 T。換判準只換這個
    物件，步進幾何（T 單調增、K 等比放大／整數衰減）完全不動，不同訊號沿用同一套用詞：
        label          訊號名（印出 & 存進 state["v2"]["signal"]）
        key            cell 裡的欄位名（存進 state["v2"]["signal_key"]；讀回判準用）
        value(cell)    這一格的純量訊號
        reached(cell)  這一格是否達標（→ 衰減 K；否則放大 T）
        describe()     掃描開頭印出的門檻說明
    """
    label = "signal"
    key = None
    low = None   # 數值型判準才有；非數值型可為 None

    def value(self, cell: dict) -> float:
        raise NotImplementedError

    def reached(self, cell: dict) -> bool:
        raise NotImplementedError

    def describe(self) -> str:
        return self.label


class ThresholdCriterion(StepCriterion):
    """數值型判準：純量訊號 ≥ low 即達標。prune 拒絕翻轉率、km_cos 似然度翻轉率都走這條。
        as_rate=True  → value = cell[key] / n（比例，如翻轉率 flips/n，門檻 flip_low）
        as_rate=False → value = cell[key]（絕對量）
    """

    def __init__(self, key: str, low: float, *, as_rate: bool = False, label: str | None = None):
        self.key = key
        self.low = float(low)
        self.as_rate = as_rate
        self.label = label or key

    def value(self, cell: dict) -> float:
        v = cell[self.key]
        return v / max(1, int(cell.get("n", 1))) if self.as_rate else float(v)

    def reached(self, cell: dict) -> bool:
        return self.value(cell) >= self.low

    def describe(self) -> str:
        return f"{self.label}{'率' if self.as_rate else '值'}門檻={self.low}"


class NetFlipCriterion(ThresholdCriterion):
    """減：淨翻轉率 (flips − auto_collapse) / n ≥ low 即達標（不崩壞的翻轉占比；auto_collapse 是 flips 的
    子集，值域 [0, 1]）。v3 predict_target=sub 的預測值。"""

    def __init__(self, low: float):
        super().__init__("net", low, as_rate=True, label="翻轉−崩壞")

    def value(self, cell: dict) -> float:
        return (cell["flips"] - cell["auto_collapse"]) / max(1, int(cell.get("n", 1)))


class RatioCriterion(ThresholdCriterion):
    """除：flips / (auto_collapse + 1) ≥ low 即達標（+1 避免崩壞 0 變無限大；不是比例，值域 [0, n]）。
    v3 predict_target=div 的預測值。"""

    def __init__(self, low: float):
        super().__init__("ratio", low, as_rate=False, label="翻轉÷(崩壞+1)")

    def value(self, cell: dict) -> float:
        return cell["flips"] / (cell["auto_collapse"] + 1)


PREDICT_TARGETS = ("raw", "sub", "div")


def target_criterion(target: str, low) -> "ThresholdCriterion | None":
    """v3 的 predict_target → 單一預測值的判準：raw → None（沿用翻轉 + 崩壞兩個判準）；
    sub → NetFlipCriterion；div → RatioCriterion。sub / div 的門檻 low 必須 > 0。"""
    target = str(target or "raw").lower()
    if target not in PREDICT_TARGETS:
        raise ValueError(f"predict_target 只能是 {' / '.join(PREDICT_TARGETS)}：{target}")
    if target == "raw":
        return None
    if low in (None, "") or float(low) <= 0:
        raise ValueError(f"predict_target={target} 需要 target_low > 0：{low!r}")
    return (NetFlipCriterion if target == "sub" else RatioCriterion)(float(low))


def sync_cells(cells_or_state) -> list[dict]:
    """主搜尋格（kind == sync）：排除隨機對照，也排除 test 集的格子（那些 kind 是 sync_test）。
    可傳 cells 清單或整份 km_state。"""
    cells = cells_or_state.get("cells", []) if isinstance(cells_or_state, dict) else cells_or_state
    return [c for c in cells if c.get("kind") == "sync"]


def collapse_criterion(high) -> "ThresholdCriterion | None":
    """崩壞判準：崩壞率 auto_collapse/n ≥ high 即「崩壞過多」；high 為空或 0 → None（不判崩壞）。"""
    if high in (None, "", 0, 0.0):
        return None
    return ThresholdCriterion("auto_collapse", float(high), as_rate=True, label="崩壞")


def passing_cells(cells: list[dict], criterion, collapse=None, target=None) -> list[dict]:
    """達標格：翻轉判準達標，且（給了 collapse 時）沒有崩壞過多，且（給了 target 時）預測值達標。"""
    return [c for c in sync_cells(cells)
            if criterion.reached(c) and not (collapse and collapse.reached(c))
            and (target is None or target.reached(c))]


def pick_best(cells: list[dict], criterion, collapse=None, *, rule: str = "min_k",
              fallback: bool = True, target=None) -> dict | None:
    """在達標格（passing_cells）中選一格：
        rule=min_k：K 最小（同 K 取強度小、崩壞少、T 小）
        rule=clean：乾淨翻轉 flips − auto_collapse 最多（同分取 K 小、強度小）
        rule=ratio：flips / (auto_collapse + 1) 最高（同分取翻轉多、K 小、強度小）
    都沒達標時：fallback=True 取訊號最高的格；False 回 None（不硬選）。"""
    hit = passing_cells(cells, criterion, collapse, target)
    if hit:
        if rule == "clean":
            return max(hit, key=lambda c: (c["flips"] - c["auto_collapse"], -c["k"], -(c.get("scale") or 0)))
        if rule == "ratio":
            return max(hit, key=lambda c: (c["flips"] / (c["auto_collapse"] + 1), c["flips"], -c["k"],
                                           -(c.get("scale") or 0)))
        if rule != "min_k":
            raise ValueError(f"pick_best 的 rule 只能是 min_k / clean / ratio：{rule}")
        # 同 K 取強度小者（多強度搜尋；沒有 scale 欄的方法不受影響）
        return min(hit, key=lambda c: (c["k"], c.get("scale", 0), c["auto_collapse"], c["k"] + c["m"]))
    if not fallback:
        return None
    sync = sync_cells(cells)
    return max(sync, key=criterion.value) if sync else None


# ── v4：預測值與雜訊（訓練端 prune_v4_search 與 GUI mk_review 共用）──────────────────────────
V4_RULES = {"sub": "clean", "div": "ratio"}   # pick_target → pick_best 的 rule


def value_se(cell: dict, target: str) -> tuple[float, float]:
    """(預測值, 標準差)。sub：(翻轉−崩壞)/n、二項標準差；div：翻轉/(崩壞+1)、delta method
    （崩壞是翻轉的子集：Cov(翻轉, 崩壞) = n·pc·(1−pf)）。"""
    import math
    n, f, c = max(1, int(cell["n"])), cell["flips"], cell["auto_collapse"]
    if target == "sub":
        p = (f - c) / n
        return p, math.sqrt(max(p * (1 - p), 0.0) / n)
    if target != "div":
        raise ValueError(f"target 只能是 sub / div：{target}")
    pf, pc, d = f / n, c / n, c + 1
    var_f, var_c, cov = n * pf * (1 - pf), n * pc * (1 - pc), n * pc * (1 - pf)
    var = var_f / d ** 2 + f ** 2 * var_c / d ** 4 - 2 * f * cov / d ** 3
    return f / d, math.sqrt(max(var, 0.0))


def near_best(cells: list[dict], best: dict, target: str) -> list[dict]:
    """與 best 差距在 1 個標準差內的格子（差距的標準差 = √(se_best² + se²)）：雜訊內分不出高下。"""
    import math
    bv, bse = value_se(best, target)
    out = []
    for c in cells:
        v, se = value_se(c, target)
        if bv - v <= math.sqrt(bse ** 2 + se ** 2):
            out.append(c)
    return out


def criteria_from_state(state: dict) -> tuple[ThresholdCriterion | None, ThresholdCriterion | None]:
    """從 km_state 讀回該 run 實際用的判準（翻轉判準, 崩壞判準或 None）。GUI 用。
    相容舊 state：門檻鍵 low（新）/ flip_low（舊 v2）/ cos_baseline.flip_low（km_cos）；
    訊號欄位 signal_key（新）→ 舊的 signal 若是 cell 欄位名就用它，否則用 flips。"""
    v2 = state.get("v2") or {}
    cb = state.get("cos_baseline") or {}
    low = next((x for x in (v2.get("low"), v2.get("flip_low"), cb.get("flip_low")) if x is not None), None)
    if low is None:
        return None, None
    key = v2.get("signal_key") or (v2.get("signal") if v2.get("signal") in ("flips", "flips_net") else "flips")
    return (ThresholdCriterion(key, low, as_rate=True),
            collapse_criterion(v2.get("collapse_high", cb.get("collapse_high"))))


def target_from_state(state: dict) -> "ThresholdCriterion | None":
    """讀回 v3 run 的預測值判準（state["v2"] 的 predict_target / target_low；raw 或其他方法 → None）。GUI 用。"""
    v2 = state.get("v2") or {}
    return target_criterion(v2.get("predict_target") or "raw", v2.get("target_low"))
