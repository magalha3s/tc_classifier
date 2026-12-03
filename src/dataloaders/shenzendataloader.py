# Native Libs
from pathlib import Path
import os

# Local Files
from .dataloader import FoldDataLoader

SHENZEN_SPLITS = os.getenv("SHENZEN_SPLITS")
SHENZEN_CSV = os.getenv("SHENZEN_CSV")


class ShenzenDataLoader(FoldDataLoader):
    def __init__(self, batch_size : int, shuffle: bool = False):
        super().__init__(batch_size, shuffle)

        self.splits_path = Path(SHENZEN_SPLITS)
        self.csv_path = Path(SHENZEN_CSV)

        self.make_dataset()