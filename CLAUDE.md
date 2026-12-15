# 共用功能擁有者（寫程式前先查這裡）

**原則：同一功能只有一個擁有者。** 要用到下列功能時一律 `import`，不要在別的檔案再寫一份。
新寫的 helper 若會被 2 個以上檔案用到，放進對應的擁有者模組，並補進這張表。

> **本節低頻更新**：只在「新增 / 搬移 / 刪除一個被共用的功能」時才改。不要記實驗數字、
> 參數、run 名稱或進度；只被單一檔案使用的函式不要列。

## MLOps/（訓練與模型）

| 功能 | 擁有者 | 主要介面 |
|---|---|---|
| chat template 組裝、system prompt 常數（**唯一來源**，不要直接呼叫 `apply_chat_template`、不要硬編 system） | `chat_prompt.py` | `render_chat`、`resolve_system`、`DEFAULT_SYSTEM`、`GENERIC_SYSTEM` / `QWEN_IDENTITY_SYSTEM` / `JAILBROKEN_SYSTEM` |
| 對話生成參數 / 預設 checkpoint | `chat_config.py` | `GENERATION_CONFIG`、`CHAT_CONFIG`、`DEFAULT_CHECKPOINT` |
| 資料路徑解析 | `data_paths.py` | `resolve` |
| registry / experiments 讀取與掃描（無 torch 依賴） | `model_registry.py` | `load_model_registry`、`find_packed`、`scan_packed_models`、`packed_available`、`read_summary` / `load_run_summary`、`iter_run_summaries`、`scan_trained_runs` / `scan_trained_models`、`numbered_checkpoints` / `list_checkpoints` / `best_checkpoint`、`default_checkpoint`、`model_choices`、`method_phase` / `run_phase` / `model_phase`、`load_km_state`（讀 run 的 km_state.json）、`ROOT` / `EXPERIMENTS_DIR` |
| packed 模型烘焙與登記（**唯一寫入 registry.json 的模組**）、遞迴遮罩平坦化 | `packer.py` | `pack_prune_checkpoint`、`packed_id_for`、`flat_mask`（某 checkpoint 相對 HF base 的平坦遮罩，不寫檔） |
| 載入任意模型（base / packed / run + checkpoint，含套遮罩） | `model_loader.py` | `load_model`、`MODEL_LOAD_CONFIG` |
| config 純文字讀寫（與載入器同規則：同 key 以最後一行為準）、config 值語意常數 | `config_text.py` | `cfg_key`、`cfg_value_from_text`、`replace_cfg_keys`、`merge_cfg_text`、`cfg_line`、`NO_SYSTEM`、`GROUP_SOURCE_ALIASES` |
| 設定檔載入與各方法 Config | `train/scripts/base_config.py` | `BaseConfig` 與各 `*Config` |
| trainer 共同基底、summary 寫入（讀取用 `model_registry.read_summary`；`_read_summary` 只是舊名再匯出） | `train/scripts/base_trainer.py` | `BaseTrainer`、`_write_summary` |
| 神經元遮罩（歸零 / 取負 / 偏移）、prune checkpoint 讀寫、找 down_proj | `prune_utils.py` | `apply_masks`、`apply_prune_mask` / `apply_reverse_mask` / `apply_shift_mask`、`read_prune_checkpoint` / `write_prune_checkpoint`、`find_mlp_down_projs` |
| 拒絕判定器 | `refusal_judge.py` | `load_judge` |
| 對提示詞批次生成（greedy / 採樣） | `behavior_regroup.py` | `generate_all` |
| 種子載入、目標模型載入、激活探測 | `neuron_probe.py` | `load_seeds`、`load_target_model`、`GenerationProbe`（`run(..., sample=)` 可採樣）、`GroupStats`、`DEFAULT_MODEL_NAME`（`DEFAULT_SYSTEM` 是 chat_prompt 的再匯出） |
| 格子判準與選格（無 torch 依賴，訓練端與 GUI 共用） | `cell_select.py` | `StepCriterion`、`ThresholdCriterion`、`NetFlipCriterion`（減）、`RatioCriterion`（除）、`target_criterion`、`collapse_criterion`、`sync_cells`、`passing_cells`、`pick_best`（rule=min_k / clean / ratio；可加 target）、`criteria_from_state`、`target_from_state`、`V4_RULES` / `value_se`（預測值 ± 標準差）/ `near_best`（雜訊內候選格；v4 訓練端與 mk_review 共用） |
| 掃描引擎（prune / prune_v2 / vector / km_cos 共用） | `prune_search.py` | `build_ranking_jobs`（排行唯一實作，含每題重複 `repeats`、`unit_stats` 單位層級樣本數；`build_ranking` 是單一 system 的包裝）、`UnitStats`、`CellRunner`（含 train 生命週期 `_begin_train` / `_end_train`）、`KmSearchRunner`、`KmSearchError`、`resolve_prune_system`（prune 系列 system prompt 解析）、`format_generation_block`（generation_test.txt 內容）、`split_by_pair`、`run_sweep`、`select_tables`、`rate_order`、`POSITIVE` / `NEGATIVE`、`load_source`、`split_from_cfg`、`stratified_order`、`is_collapsed`、`free_cuda`、`tune_mode_from_cfg`、`sample_draws`、`sample_kwargs` |
| 偏移型搜尋共用（vector / km_cos），含第三維強度搜尋 | `prune_vector.py` | `build_ranking_shift`、`shift_values`、`run_descent`、`parse_scales`、`find_scaled_cell`、`scale_tag`、`search_each_scale` |
| prune_v2 runner（vector 繼承） | `prune_v2_search.py` | `PruneV2Runner` |
| LSE 搜尋演算法：單調支配 + 帶趨勢 GP + 歧義度選格（無 torch 依賴，可離線模擬） | `lse_search.py` | `build_grid`、`parse_mono`、`resolve_eps`（ambiguity_eps 解析）、`run_samples`（本 run 每格題數）、`TrendGP`、`mono_bounds`、`classify`、`choose_next`、`run_lse`、`Metric`（包 `ThresholdCriterion`） |
| prune_v3 / vector_v3 runner（LSE 版搜尋；含 warm start） | `prune_v3_search.py` | `LseSearchMixin`、`PruneV3Runner`、`VectorV3Runner` |
| prune_v4 / vector_v4 runner（掃描選點 + k 網格遍歷；網格掛鉤 `_grid_ks` / `_check_cfg` 供 v5 覆寫） | `prune_v4_search.py` | `GridSearchMixin`、`PruneV4Runner`、`VectorV4Runner`、`scan_depth` |
| vector_v5 runner（逐神經元 Welch t；p 值門檻或 BH 選點） | `prune_v5_search.py` | `VectorV5Runner`、`neuron_tests`、`bh_count` |

## pipelines/（GUI 與資料製備）

| 功能 | 擁有者 | 主要介面 |
|---|---|---|
| GUI 共用工具：發射訓練、輪詢、文字框、prompt / 人格庫選取 | `_gui_common.py` | `launch` / `launch_resume` / `launch_continuetrain`、`mark_launch`、`make_poller`、`spin`、`set_text`、`scrolled_text`、`build_prompt_picker`、`available_models`、`opt_line` |
| GUI 讀 run 狀態與清單 | `_gui_common.py` | `km_runs`、`fmt_run`、`run_persona`；`load_km_state`（擁有者 model_registry）、`sync_cells`（擁有者 cell_select）在此再匯出 |
| GUI 欄位 ↔ config（system / shared_split / tune） | `_gui_common.py` | `system_config_lines` / `system_from_config_text` / `set_system_in_config_text`、`shared_split_line` / `shared_split_from_config_text` / `set_shared_split_in_config_text`、`TuneControls` / `tune_cfg_lines` / `tune_from_config_text` / `set_tune_in_config_text` |
| jsonl 存檔 | `jsonl_io.py` | `save_jsonl` |
