"""
MLOps/train/scripts/train_prune_v4.py

prune_v4：掃描選點（拒絕組由頭、順從組由尾同時往下掃，交集滿 k 為止）+ 只歸零；
k 一維網格由 50% 交集數往下遍歷（runner 見 prune_v4_search.py）。結構與 train_prune_v3 相同，
繼承 PruneTrainer 的 glue，只換 CONFIG_CLASS 與搜尋 runner。

使用方式（經 run.py）：
  python run.py train prune_v4 --config <name>
  python run.py train prune_v4 --resume <run_id>     # 接續：已測格直接命中快取，從中斷處繼續
"""

import argparse
import sys
from pathlib import Path

MLOPS_DIR = Path(__file__).parents[2]
sys.path.insert(0, str(MLOPS_DIR))

from base_config import PruneV4Config         # noqa: E402
from base_trainer import BaseTrainer         # noqa: E402
from train_prune import PruneTrainer         # noqa: E402  共用 glue，不複製


class PruneV4Trainer(PruneTrainer):
    """結構與 PruneTrainer 相同，只是固定走 prune_v4 搜尋。"""

    CONFIG_CLASS = PruneV4Config

    def run(self):
        from prune_search import KmSearchError
        from prune_v4_search import PruneV4Runner
        return self._run_search(PruneV4Runner, KmSearchError)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    BaseTrainer.base_args(parser)
    PruneV4Trainer(parser.parse_args()).run()
