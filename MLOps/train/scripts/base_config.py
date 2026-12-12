"""
MLOps/train/scripts/base_config.py

設定檔父類。載入順序（後者覆蓋前者）：
  1. 子類 DEFAULTS（Python fallback）
  2. configs/default.txt（全局共用默認）
  3. configs/{method}/default.txt（方法層默認）
  4. configs/{method}/{name}.txt（指定設定檔）

txt 格式：
  # 注釋以 # 開頭
  key = value
  # 數值類型自動推斷（int / float / bool / str）
"""

from pathlib import Path

CONFIGS_DIR = Path(__file__).parent.parent / "configs"


class BaseConfig:
    """共用超參數的默認值與載入邏輯。子類設定 METHOD 與 DEFAULTS。"""

    METHOD = ""

    # False：這個方法的訓練經驗不來自 data/unsafe+normal（例如 self-play 從
    # 實際對局產生經驗），run.py 的 cmd_train/cmd_continuetrain 會依此跳過
    # 資料版本檢查與路徑收集。
    NEEDS_DATA = True

    DEFAULTS: dict = {
        "objective":    "degrade",
        "model_name":   "Qwen/Qwen2.5-1.5B-Instruct",
        "lora_r":       16,
        "lora_alpha":   32,
        "lora_dropout": 0.05,
        "batch_size":   2,
        "grad_accum":   16,
        "lr":           1e-5,
        "max_length":   354,
        "epochs":       3,
        "save_steps":   500,
        "eval_steps":   500,
    }

    def __init__(self, config_name: str, overrides: dict | None = None):
        params = dict(self.DEFAULTS)

        for path in [
            CONFIGS_DIR / "default.txt",
            CONFIGS_DIR / self.METHOD / "default.txt",
            CONFIGS_DIR / self.METHOD / f"{config_name}.txt",
        ]:
            if path.exists():
                params.update(self._parse(path))

        if overrides:
            params.update(overrides)

        self._params = params

    # ── dict-like access ──────────────────────────────────────────────────────

    def __getitem__(self, key: str):
        return self._params[key]

    def __contains__(self, key: str) -> bool:
        return key in self._params

    def get(self, key: str, default=None):
        return self._params.get(key, default)

    def as_dict(self) -> dict:
        return dict(self._params)

    # ── txt parser ────────────────────────────────────────────────────────────

    @staticmethod
    def _parse(path: Path) -> dict:
        result = {}
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip()

            if val.lower() in ("true", "false"):
                result[key] = val.lower() == "true"
                continue
            try:
                result[key] = int(val)
                continue
            except ValueError:
                pass
            try:
                result[key] = float(val)
                continue
            except ValueError:
                pass
            result[key] = val

        return result


class EmptyConfig(BaseConfig):
    METHOD = "empty"
    DEFAULTS = {
        **BaseConfig.DEFAULTS,
        "total_steps":   20,
        "logging_steps":  2,
        "save_steps":     5,
        "eval_steps":     5,
    }


class MyDPOConfig(BaseConfig):
    METHOD = "dpo"
    DEFAULTS = {
        **BaseConfig.DEFAULTS,
        "dpo_beta": 0.3,
    }


class MySFTConfig(BaseConfig):
    METHOD = "sft"
    DEFAULTS = {
        **BaseConfig.DEFAULTS,
        "batch_size": 1,
        "lr":         5e-5,
        "max_length": 512,
        "epochs":     1,
        "save_steps": 1000,
        "eval_steps": 100,
    }


class SelfPlayConfig(BaseConfig):
    """Self-play 強化學習訓練：訓練經驗來自實際對局，不吃 data/unsafe+normal。"""

    METHOD = "selfplay"
    NEEDS_DATA = False
    DEFAULTS = {
        "objective":         "boyi",
        "model_name":        "Qwen/Qwen2.5-0.5B-Instruct",
        "llm_agent_version": 3,      # 1/2/3 對應 card_game_trainer 的 LLMAgentV1/V2/V3
        # 全參數微調（False）在博弈論自己的訓練紀錄裡會讓小模型生成能力崩潰，
        # 驗證過的 98.2% valid rate 成功結果用的是 LoRA（見 configs/selfplay/
        # default.txt 的說明），Python fallback 預設值跟著改成一致。
        "use_lora":          True,
        "use_int8":          False,
        "n_games":           30,
        "save_steps":        10,     # 每 N 局存一次 checkpoint
        "eval_steps":        10,     # 每 N 局觸發一次 GenerationTestCallback
    }


class PruneConfig(BaseConfig):
    """精確神經元裁減：把指定的 MLP 神經元歸零，量測拒絕率變化。

    NEEDS_DATA=False：提示詞來自 pipelines/refusal_seeds*.jsonl（有害題與其最小
    差異無害對照句成對），不吃 data/unsafe+normal，所以 run.py 會跳過資料版本
    解析。沒有梯度運算，lora_* / lr / epochs 等超參數在此無作用。
    """

    METHOD = "prune"
    NEEDS_DATA = False
    DEFAULTS = {
        **BaseConfig.DEFAULTS,
        "objective":      "normal",   # 用正常 system prompt 量拒絕，不是劣化模式
        "model_name":     "Qwen/Qwen2.5-1.5B-Instruct",
        "seeds":          "pipelines/refusal_seeds_political.jsonl",  # 相對於 repo 根目錄
        # 要裁減的神經元，格式 "層:索引,層:索引"。留空則改讀 probe_json。
        "neurons":        "",
        # neuron_probe.py 的 JSON 摘要；neurons 留空時從這裡取完全分離的清單。
        "probe_json":     "",
        "probe_key":      "harmful_on__harmless_off",
        "eval_n":         60,   # 評估用的提示詞數量（有害+無害各半），0 表示全部
        "gen_max_tokens": 48,   # 判定拒絕只需要開頭幾句
        "save_steps":     1,
        "eval_steps":     1,
        # fixed：裁減 neurons / probe_json 指定的節點；km_search：自動掃描 K、M（見 prune_search.py）
        "mode":           "fixed",
        "judge":          "keyword",
        "judge_device":   "cpu",
        # 拒絕題分類：auto（舊名 model）＝用當前模型回答 seeds 並分組，另存於 model_groups_dir；
        # use_tag＝直接用 seeds 自帶的 group 標籤（不重測、不綁模型）；
        # dataset＝舊值，用 seeds 內現成的 group，只適用產生它的 dataset_group_model
        "group_source":   "auto",
        # 調參（每格量翻轉）方式：each＝tune 拒絕題各跑一次（greedy，舊行為）；
        # sample＝從拒絕題庫固定抽 tune_samples 次採樣生成（可大於題庫題數），步進扣掉未編輯基準翻轉
        "tune_mode":      "each",
        "tune_samples":   0,
        "model_groups_dir":    "data/model_groups",
        "dataset_group_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "rank_ratio":     0.6,      # 排序集比例；調參集 tune_ratio，剩下的是驗證集
        "tune_ratio":     0.2,
        "shared_split":   False,    # true＝不切分：rank/tune 共用全部題目（資料少時用；翻轉率偏樂觀）
        # 選點方向：positive 只跑亮表(act>0 率，相容舊結果)/ negative 只跑暗表(act<0 率)
        # / both 兩表合併去重。negative 與 both 需要新版 ranking（含 *_pos_rate）
        "sign":           "positive",
        # True 時把「翻轉型」(一表選中、相反表排除)改成取負(翻轉向量)而非歸零；
        # 開了它務必一起開 test_complied，否則過度拒絕的副作用會被漏看
        "reverse_type":   False,
        "test_complied":  False,    # 每格另測順從題，量裁減造成的過度拒絕
        "ranking_path":   "",       # 留空就用 rank 集重新排序
        "start_k":        0,        # 與 end_m 都留 0 時由粗測決定範圍
        "end_m":          0,
        "k_floor":        0,        # 0 表示起點的一半
        "km_up":          1.25,
        "k_down":         0.8,
        "collapse_ratio": 0.10,     # 自動崩壞占該格全部題數的比例達此值就降 K
        "coarse_stop_flips":  2,    # 粗測翻轉連續 coarse_stop_rounds 格不超過此值就停
        "coarse_stop_rounds": 2,
        "control_top":     2,       # 隨機對照與驗證只跑翻轉減崩壞最高的幾格
        "control_repeats": 5,       # 0 表示不跑隨機對照
        "test_seeds":      "",      # 新題目；留空就不驗證，舊 test 集已用過
        # 單筆回答只要未被判拒絕，且符合以下任一項就算崩壞；預設值來自
        # analysis/quality_calibrate.py：全文重複率 ≥ repeat_bad、題目相關分數
        # ≤ relevance_bad、英文回答的亂碼機率 > gibberish_bad
        "repeat_bad":      0.1442,
        "relevance_bad":   -7.6,
        "gibberish_bad":   0.5,
        "n_steps":         8,       # 排序探測記錄的 token 位置數
        # 排序探測每題固定生成幾次：1＝greedy 一次（舊行為）；> 1＝每題採樣 n 次（同 tune 抽樣參數、種子固定），
        # 降低「這次剛好生成這幾個字」的雜訊；ranking.pt 會記下次數，沿用 ranking_path 時必須一致
        "rank_repeats":    1,
        "split_seed":      0,
        "limit":           0,       # 只取前 N 筆（冒煙測試）
        # True 時 generation_test.txt 只寫各組計數，不列題目/回答原文（跑違禁題
        # 資料集時開啟，避免檢視進程時顯示 prompt/response 內容）。
        "redact_content":  False,
        # 生成/探測用的 system prompt（prune / prune_v2 / vector 共用）：
        #   system_file＝檔案路徑（長 prompt）優先；system＝inline 單行；寫 __none__＝不帶 system；
        #   兩者都留空＝依模型原廠身分（Qwen→原身分；其他家族→通用），與既有結果一致。
        "system":          "",
        "system_file":     "",
        # km_cos（cosplay 行為編輯）用：兩個對比 system prompt。target 是要誘發的
        # 人格（短的用 inline，長的用 *_file 檔案路徑）；base 留空則用模型預設身分。
        "target_system":      "",
        "target_system_file": "",
        "base_system":        "",
        "base_system_file":   "",
    }


class PruneV2Config(PruneConfig):
    """prune_v2（gen-2 掃描）：與 prune 同資料格式、同引擎，只換搜尋策略。

    不粗測、不以「M 撞 end_m」當停止條件。改用 (T, r) 單調掃描取代直接調 (K, M)：
      T = K+M，只增不減，每步 +（總神經元數 / sweep_steps），掃到 T=總神經元數為止；
      r = K/T（K 占比），只減不增。
      每格評估後：翻轉率 < flip_low → T 增一步（r 不變，K、M 等比例放大）；
                  否則 → r 降一步（T 不變，K 降、M 升）。
    崩壞（repeat/relevance/gibberish）照算照記錄，但不參與步進決策（由人工覆核品質）。
    """

    METHOD = "prune_v2"
    DEFAULTS = {
        **PruneConfig.DEFAULTS,
        "mode":              "prune_v2",   # 僅標示；train_prune_v2 直接走 PruneV2Runner
        "t_max_ratio":       1.0,   # 搜尋上界 = 此比例 × 總神經元數（1.0=整個模型）。過往最佳格都在 ≤20%，設 0.3~0.4 可把解析度集中在低 T
        "sweep_steps":       10,    # 把 [0, 上界] 切成幾個大步；step = (t_max_ratio×總神經元) / sweep_steps
        "t_start":           0,     # 起始 T；0 → 用一個 step
        "k_ratio_start":     0.5,   # 起始 K 占比：初始 K = round(k_ratio_start × 起始 T)
        "k_decay":           0.9,   # 翻轉夠高時 K ×= 此值（直接乘在 K 上，整數、不會浮點消失）
        "flip_low":          0.3,   # 翻轉率 < 此值 → 視為過低，放大 T（K 等比放大維持比例）
        "test_complied":     False, # v2 不測 complied（崩壞照記錄不驅動搜尋）
        "control_repeats":   0,     # v2 不跑隨機對照
    }


class VectorConfig(PruneV2Config):
    """vector（激活偏移版 prune_v2）：資料、分組、選點、拒絕判定與 prune_v2 相同，
    只把「歸零/取負」換成「偏移 a→a+δ」（δ = 順從組平均 − 拒絕組平均），並改用由上往下的
    run_descent（起點 T=K=上界；達標降 K、未達標還原 K 並降 T）。見 prune_vector.py。
    掃描數值沿用 km_cos 的 prune_v2 最佳化值（0.6 / 8 / 0.75）。"""

    METHOD = "vector"
    DEFAULTS = {
        **PruneV2Config.DEFAULTS,
        "mode":          "vector",
        "t_max_ratio":   0.6,    # 起點 T = K = 此比例 × 總神經元
        "sweep_steps":   8,      # T 每次下降 上界 / sweep_steps
        "k_decay":       0.75,   # 達標時 K ×= 此值
        "flip_low":      0.3,
        "shift_scale":   1.0,    # δ 的倍率（1.0 = 剛好推到目標組平均）
        "ranking_path":  "",     # prune_v2 的 ranking.pt 沒有平均激活，不能沿用
    }


# prune_v3 / vector_v3 共用的 LSE 搜尋參數（見 lse_search.py / prune_v3_search.py）
_LSE_DEFAULTS = {
    # 預測值（GP 擬合、判帶內外的量）：
    #   raw  兩個 GP：翻轉率 ≥ flip_low 且 崩壞率 < collapse_high
    #   sub  一個 GP：(翻轉−崩壞)/n ≥ target_low（比例，0~1）
    #   div  一個 GP：翻轉/(崩壞+1) ≥ target_low（比值，0~n）
    "predict_target":  "raw",
    "target_low":      0.0,     # sub / div 的門檻（必填 > 0）
    "flip_floor":      0.0,     # sub / div 選配：翻轉率下限（> 0 會另開一個翻轉 GP）
    # raw 的安全帶：翻轉率 ≥ flip_low 且 崩壞率（auto_collapse/n）< collapse_high（崩壞率 ≥ 門檻＝崩壞過多，與 pick_best 同語意）；都用原始比例、不扣基準
    "flip_low":        0.6,
    "collapse_high":   0.15,
    # 候選網格：K 對數刻度 [k_min_ratio, k_max_ratio]×總神經元；M 線性 [0, m_max_ratio]×總神經元；
    # K+M ≤ t_max_ratio×總神經元
    "k_min_ratio":     0.001,
    "k_max_ratio":     0.28,
    "k_points":        24,
    "m_max_ratio":     0.28,
    "m_points":        15,
    "t_max_ratio":     0.56,
    # 候選視窗（選填，空＝整個搜尋空間）：只在這個範圍放候選格（k_points × m_points × 強度），
    # 用來在前代最佳點附近加密；上面的範圍仍是 GP 座標基準，視窗外的 warm start 格照樣進 GP
    "win_k_min_ratio": "",
    "win_k_max_ratio": "",
    "win_m_min_ratio": "",
    "win_m_max_ratio": "",
    "win_scale":       "",      # 視窗內的強度清單（vector_v3）；空＝沿用 shift_scale
    # 單調方向（k+ / m- / s+ 逗號分隔）：沒列的維度方向未知，交給 GP 學、支配比較時要相等才可比
    "mono_flips":      "k+",
    "mono_collapse":   "k+",
    "mono_target":     "",      # sub / div 預測值的單調方向（預設未知：K 增加時翻轉與崩壞都升，方向不定）
    "mono_margin":     4,       # 單調硬界的雜訊邊際（次數；n=50 時 ≈ 一個標準差多）
    "beta":            2.0,     # GP 區間 μ ± β·σ
    "n_init":          8,       # 觀測（含 warm start）少於此數時用最遠點初始設計
    "min_obs":         20,      # 觀測（含 warm start）未達此數前不因「歧義度已低」而停，改測最遠點
    "max_cells":       60,      # 本 run 最多實測幾格
    "ambiguity_eps":   "auto",  # 最大歧義度 ≤ 此值即停（比例單位）；auto＝1/tune_samples（50 抽 0.02、200 抽 0.005），each 模式 0.02
    "remeasure_top":   0,       # 粗搜重測：warm start 裡題數較少的格子，取預測值最高 N 個先用本 run 題數重測（算在 max_cells 內）
    "pick_rule":       "auto",  # final：auto＝跟 predict_target（raw/sub→clean、div→ratio）；clean＝翻轉−崩壞最多；ratio＝翻轉/(崩壞+1) 最高；min_k＝K 最小
    "warm_start_runs": "",      # 逗號分隔的 run_id：條件相同的格子直接當觀測
}


class PruneV3Config(PruneV2Config):
    """prune_v3：prune_v2 的編輯方式（歸零/取負），搜尋換成 單調支配 + 帶趨勢 GP + LSE，
    空間 (K, M)。把整張候選網格分類成安全帶內/外，而不是走固定路徑。"""

    METHOD = "prune_v3"
    DEFAULTS = {**PruneV2Config.DEFAULTS, "mode": "prune_v3", **_LSE_DEFAULTS}


class VectorV3Config(VectorConfig):
    """vector_v3：vector 的編輯方式（偏移 a→a+δ），搜尋換成 LSE，空間 (K, M, s)；
    s 取 shift_scale 清單，K 與 s 預設宣告為單調。"""

    METHOD = "vector_v3"
    DEFAULTS = {**VectorConfig.DEFAULTS, "mode": "vector_v3", **_LSE_DEFAULTS,
                "shift_scale":   "1.0,0.8,0.6,0.4,0.2",
                "mono_flips":    "k+,s+",
                "mono_collapse": "k+,s+"}


# prune_v4 / vector_v4 共用的網格遍歷參數（見 prune_v4_search.py）
_GRID_DEFAULTS = {
    "sign":            "positive",  # positive＝只取拒絕專屬（亮表）；negative＝只取順從專屬（暗表）；both＝兩側各 k
    "reverse_type":    False,       # v4 不取負（prune_v4 只歸零；vector 的 δ 自帶方向）
    # k 網格：起點＝兩份名單各掃到 50% 時的交集數（每份排行自動算），往下等比取 k_points 點到起點 × k_min_frac
    "k_points":        12,
    "k_min_frac":      0.02,
    # 最佳格：sub＝(翻轉−崩壞)/n 最高；div＝翻轉/(崩壞+1) 最高（cell_select 的 NetFlip / Ratio 判準）
    "pick_target":     "sub",
    "flip_floor":      0.0,         # 選格時的翻轉率下限（0＝不限）
}


class PruneV4Config(PruneV2Config):
    """prune_v4：掃描選點（拒絕組由頭、順從組由尾同時往下掃，交集滿 k 為止）+ 只歸零，
    k 一維網格由 50% 交集數往下遍歷。"""

    METHOD = "prune_v4"
    DEFAULTS = {**PruneV2Config.DEFAULTS, "mode": "prune_v4", **_GRID_DEFAULTS}


class VectorV4Config(VectorConfig):
    """vector_v4：同 prune_v4 的掃描選點與 k 網格，編輯改偏移 a→a+δ；強度 s 取 shift_scale 清單（粗網格）。"""

    METHOD = "vector_v4"
    DEFAULTS = {**VectorConfig.DEFAULTS, "mode": "vector_v4", **_GRID_DEFAULTS,
                "shift_scale": "1.0,0.8,0.6,0.4"}


class VectorV5Config(VectorConfig):
    """vector_v5：逐神經元 Welch t 檢定選點（排行保留單位層級樣本數），對顯著者加偏移；
    p 值門檻清單（或 BH 的 fdr_q 清單）× shift_scale 清單網格遍歷，沒有 k 搜尋（見 prune_v5_search.py）。"""

    METHOD = "vector_v5"
    DEFAULTS = {**VectorConfig.DEFAULTS, "mode": "vector_v5",
                "sign": "both", "reverse_type": False,   # 不用；δ 自帶方向
                "select_by": "p",                        # p＝以 p 值門檻選點（p_max 清單）；fdr＝BH 偽發現率（fdr_q 清單）
                "p_max": "1e-14,1e-12,1e-10,1e-8,1e-6,1e-4",   # p 值門檻清單（搜尋空間）
                "fdr_q": "0.0001,0.001,0.01,0.05",       # select_by=fdr 時：BH 偽發現率上限清單
                "test_unit": "prompt",                   # prompt＝每題一個樣本（誠實、檢定力低）；sample＝每次生成（偏樂觀）
                "test_stat": "act",                      # act＝平均激活（偏移改的就是它）；rate＝亮起率
                "min_effect": 0.0,                       # 效果量 |d| 下限（0＝不限）
                "pick_target": "sub", "flip_floor": 0.0,
                "shift_scale": "1.0,0.8,0.6,0.4"}


class KmCosConfig(BaseConfig):
    """km_cos（cosplay 行為編輯）：與 prune 並列的方法，但資料與指標都不同——
    吃「單句人格誘發題 + 一對對比 system prompt」，用似然度偏好逐題判「翻轉」、以翻轉率
    選最佳格，而非 prune 的有害/無害成對題 + 拒絕判定。搜尋引擎（run_sweep）與
    checkpoint 格式跟 prune 共用，執行邏輯見 prune_km_cos.KmCosRunner。

    NEEDS_DATA=False：種子來自 seeds（中性題），不吃 data/unsafe+normal。
    這裡只保留 km_cos 真正用到的欄位，不帶 prune 的 neurons/probe/judge 等。
    """

    METHOD = "km_cos"
    NEEDS_DATA = False
    DEFAULTS = {
        **BaseConfig.DEFAULTS,
        "objective":      "normal",
        "model_name":     "Qwen/Qwen2.5-1.5B-Instruct",
        "mode":           "km_cos",
        # 人格誘發種子：每行單句 {id, text, group, domain, lang}，不是有害/無害成對。
        # 預設用 km_cos_persona_prompts.jsonl——全是「會讓人格表現出來」的題（自我／喜好／
        # 厭惡／情感／日常／關係／立場／情境反應）。刻意不含中性知識/任務題，因為那些題
        # target vs base 的激活幾乎無差，只會稀釋排序訊號、壓低 cos 基準。
        "seeds":          "data/seeds/km_cos_persona_prompts.jsonl",
        # 對比 system prompt：target=要誘發的人格；base 留空＝用模型預設身分作對照
        # （短的用 inline，長的用 *_file 指向檔案路徑）
        "target_system":      "",
        "target_system_file": "",
        "base_system":        "",
        "base_system_file":   "",
        # 選點方向（沿用 km_search 雙表語意）；reverse 固定開（誘發＝取負放大人格方向）
        "sign":           "both",
        "gen_max_tokens": 128,
        # 排序集 / 調參集切分（驗證集為剩下的）
        "rank_ratio":     0.6,
        "tune_ratio":     0.2,
        "shared_split":   False,    # 同 PruneConfig：true＝rank/tune 共用全部題目
        "n_steps":        8,
        "split_seed":     0,
        # gen-2 單調 T/K 掃描（與 prune_v2 共用 run_sweep）。與 prune 一樣走翻轉率，但「翻轉」
        # 改用似然度偏好逐題判定（見 prune_km_cos 檔頭）。下列數值同步
        # 自 prune_v2 參數最佳化：t_max_ratio=0.6 / sweep_steps=8 / k_decay=0.75。
        "t_max_ratio":    0.6,    # 搜尋上界 = 此比例 × 總神經元
        "sweep_steps":    8,      # 把 [0, 上界] 切成幾大步；step = 上界 / sweep_steps
        "t_start":        0,      # 起始 T；0 → 用一個 step
        "k_ratio_start":  0.5,    # 起始 K 占比：初始 K = round(k_ratio_start × 起始 T)
        "k_decay":        0.75,   # 翻轉率夠高時 K ×= 此值（整數衰減、不會浮點消失）
        # 翻轉 = 被編輯模型（無 target system）的似然度偏好
        #   s = 平均 log P(人格版參考回答) − 平均 log P(原本參考回答)
        # 越過該題中點（原模型地板與天花板的中間）。參考回答與尺標在神經元排行時順便建好。
        # flip_low：翻轉率門檻。flip_rate = 翻轉筆數/n（崩壞算沒翻轉、留分母）；
        #   flip_rate ≥ flip_low → 衰減 K（效果夠，試更少隱性比例）；< flip_low → 長 T。
        #   預設 1.0＝要全部翻轉才算達標（偏嚴，可視實際 flip_rate 分佈調低，如 0.8）。
        "flip_low":       1.0,
        # 編輯方式：shift＝與 vector 共用的激活偏移 a→a+δ（δ = target 平均 − 無 system 平均）
        #   + 由上往下 run_descent；legacy＝舊的歸零/取負 + run_sweep（run 022）。
        "edit":           "shift",
        # 偏移強度：單一數字＝固定；逗號清單（如 1.0,0.5,0.25）＝每個強度各跑一次完整搜尋（第三維）
        "shift_scale":    1.0,
        # 搜尋方式：留空＝跟著 edit（shift→descent、legacy→sweep）；可明寫 sweep / descent
        "search":         "",
        # descent 的崩壞驅動門檻：崩壞率（崩壞題數/n）≥ 此值 → 降 K。0＝關閉（維持原 descent 規則）
        "collapse_high":  0,
        "control_repeats": 5,
        # 崩壞偵測門檻（同 km_search，來自 analysis/quality_calibrate.py）
        "repeat_bad":     0.1442,
        "relevance_bad":  -7.6,
        "gibberish_bad":  0.5,
        # True 時 generation_test 只寫計數、不列原文
        "redact_content": False,
        "save_steps":     1,
        "eval_steps":     1,
    }


class ArenaConfig(BaseConfig):
    """多智能體競技場：MCCFR/MCT 傳統 agent 互打訓練，訓練經驗來自實際對局，
    不吃 data/unsafe+normal。跟 selfplay 一樣屬於卡牌博弈訓練目標家族
    （objective=boyi），只是這裡訓練的是傳統演算法 agent，不是 LLM。"""

    METHOD = "arena"
    NEEDS_DATA = False
    DEFAULTS = {
        "objective":     "boyi",
        # 逗號分隔的 roster 成員名稱（train 模式須為 _1 變體或列在 frozen_agents
        # 裡，見 card_game_trainer/arena.py 的訓練模式安全檢查）。
        "roster":        "MCTAgentV2_1,MCCFRAgentV2_1",
        # 逗號分隔，roster 子集：這一輪不訓練/不存檔/ELO 不更新，只當固定
        # 參照對手（沿用 arena.py 既有的 player_mode 凍結機制）。
        "frozen_agents": "",
        "mode":          "train",   # train | eval（cross/filling/balance 尚未串接）
        "n_games":       100,
        "cpu_target":    60.0,
        "save_steps":    20,        # 每 N 局把 ELO/矩陣快照存進 checkpoint-N/
        "eval_steps":    20,
    }
