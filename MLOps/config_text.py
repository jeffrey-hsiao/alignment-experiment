"""
MLOps/config_text.py

config（`key = value` 純文字，# 為註解）的**文字層**讀寫，不依賴 torch。run.py（continuetrain
衍生 config）與 pipelines 的 GUI（欄位寫回 config）共用同一套規則，與載入器
（train/scripts/base_config.py 的 _parse）一致：同一個 key 出現多次時以**最後一次**為準。
"""


# ── config 值的語意常數（訓練端 prune_search 與 GUI 共用）──
NO_SYSTEM = "__none__"                  # system = __none__ → 真的不帶 system prompt
GROUP_SOURCE_ALIASES = {"model": "auto"}  # group_source 舊名 → 現名


def cfg_key(line: str) -> str:
    """一行 config 的 key；空行、註解回空字串。"""
    s = line.strip()
    return "" if (not s or s.startswith("#")) else s.partition("=")[0].strip()


def cfg_value_from_text(text: str, key: str) -> str:
    """config 文字裡某 key 的值（最後一次出現者，同載入規則）；沒寫回空字串。"""
    val = ""
    for line in text.splitlines():
        if cfg_key(line) == key:
            val = line.partition("=")[2].strip()
    return val


def replace_cfg_keys(text: str, keys, extra: str, header: str) -> str:
    """把 config 文字裡 keys 的**所有**既有行（與先前寫入的 header 註解）拿掉，再在尾端補上
    header + extra（extra 空＝只刪不補，回到方法預設）。"""
    kept = [l for l in text.splitlines() if cfg_key(l) not in keys and l.strip() != header]
    body = "\n".join(kept).rstrip() + "\n"
    return body + (f"{header}\n{extra}" if extra else "")


def cfg_line(key: str, value) -> str:
    """一行 `key = value`（對齊既有 config 的欄寬），含換行。"""
    return f"{key:<17} = {value}\n"


def merge_cfg_text(existing: str, generated: str, owned_keys) -> str:
    """把 generated（GUI 產生的整份 config）合併進既有 config：owned_keys 的既有行全部拿掉，
    換成 generated 裡這些 key 的行；既有的其他 key 與註解原樣保留。GUI 欄位留空不寫的 key
    也在 owned_keys 裡，所以會被移除（＝回到方法預設），不會殘留舊值。"""
    owned = set(owned_keys)
    new_lines = [l for l in generated.splitlines() if cfg_key(l) in owned]
    kept = [l for l in existing.splitlines() if cfg_key(l) not in owned]
    return "\n".join(kept).rstrip() + "\n" + "\n".join(new_lines) + "\n"
