"""
MLOps/train/scripts/train_prune_v3.py

prune_v3：prune_v2 的編輯方式（歸零/取負），空間 (K, M)；搜尋換成 單調支配 + 帶趨勢 GP + LSE
（演算法見 lse_search.py，runner 見 prune_v3_search.py）。結構與 train_prune_v2 / train_vector 相同，
繼承 PruneTrainer 的 glue，只換 CONFIG_CLASS 與搜尋 runner。

使用方式（經 run.py）：
  python run.py train prune_v3 --config <name>
  python run.py train prune_v3 --resume <run_id>     # 接續：重新擬合已測格再挑下一格（不需重放）
"""

import argparse
import sys
from pathlib import Path

MLOPS_DIR = Path(__file__).parents[2]
sys.path.insert(0, str(MLOPS_DIR))

from base_config import PruneV3Config         # noqa: E402
from base_trainer import BaseTrainer         # noqa: E402
from train_prune import PruneTrainer         # noqa: E402  共用 glue，不複製


class PruneV3Trainer(PruneTrainer):
    """結構與 PruneTrainer 相同，只是固定走 prune_v3 搜尋。"""

    CONFIG_CLASS = PruneV3Config

    def run(self):
        from prune_search import KmSearchError
        from prune_v3_search import PruneV3Runner
        return self._run_search(PruneV3Runner, KmSearchError)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    BaseTrainer.base_args(parser)
    PruneV3Trainer(parser.parse_args()).run()
