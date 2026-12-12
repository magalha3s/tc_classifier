import utils
from pathlib import Path
import os


csv_path = Path(os.getenv("SHENZEN_CSV"))
splits_path = Path(os.getenv("SHENZEN_SPLITS"))
image_folder = Path("images")
