"""
MLOps/train/scripts/train_vector_v5.py

vector_v5：逐神經元 Welch t 檢定 + BH 偽發現率選點，對顯著的神經元加偏移；fdr_q × 強度網格遍歷
（runner 見 prune_v5_search.py）。結構與 train_vector_v4 相同，只換 CONFIG_CLASS 與 runner。

使用方式（經 run.py）：
  python run.py train vector_v5 --config <name>
  python run.py train vector_v5 --resume <run_id>     # 接續：已測格直接命中快取，從中斷處繼續
"""

import argparse
import sys
from pathlib import Path

MLOPS_DIR = Path(__file__).parents[2]
sys.path.insert(0, str(MLOPS_DIR))

from base_config import VectorV5Config         # noqa: E402
from base_trainer import BaseTrainer         # noqa: E402
from train_prune import PruneTrainer         # noqa: E402  共用 glue，不複製


class VectorV5Trainer(PruneTrainer):
    """結構與 PruneTrainer 相同，只是固定走 vector_v5 搜尋。"""

    CONFIG_CLASS = VectorV5Config

    def run(self):
        from prune_search import KmSearchError
        from prune_v5_search import VectorV5Runner
        return self._run_search(VectorV5Runner, KmSearchError)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    BaseTrainer.base_args(parser)
    VectorV5Trainer(parser.parse_args()).run()
