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


def pick_best(cells: list[dict], criterion, collapse=None) -> dict | None:
    """達標格中 K 最小（同 K 取強度小、崩壞少、T 小）；都沒達標則取訊號最高的格。
    給了 collapse 時，崩壞過多的格不算達標。"""
    sync = [c for c in cells if c["kind"] == "sync"]
    hit = [c for c in sync if criterion.reached(c) and not (collapse and collapse.reached(c))]
    if hit:
        # 同 K 取強度小者（km_cos 多強度搜尋；沒有 scale 欄的方法不受影響）
        return min(hit, key=lambda c: (c["k"], c.get("scale", 0), c["auto_collapse"], c["k"] + c["m"]))
    return max(sync, key=criterion.value) if sync else None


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
    ch = v2.get("collapse_high", cb.get("collapse_high"))
    collapse = (ThresholdCriterion("auto_collapse", ch, as_rate=True, label="崩壞")
                if ch not in (None, "", 0, 0.0) else None)
    return ThresholdCriterion(key, low, as_rate=True), collapse
