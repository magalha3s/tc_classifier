import torch
import pandas as pd
from torchvision.transforms import v2
from torchcodec.decoders._image_decoders import decode_image

import time
from pathlib import Path
from typing import Union, Optional

from .helper_functions import tensor_memory_usage

class InvalidFile(Exception):
    """Exception raised for invalid '.csv' setting."""

    def __init__(self, message: Optional[str] = None) -> None:
        self.message = message if message is not None else ""
        super().__init__(self.message)

def preload_images( csv_path: Union[str, Path], 
                   img_folder: Union[str, Path], 
                   transform: Optional[v2.Compose] = None, 
                   debug: bool = False) -> pd.DataFrame:
        
        """
        Due to the use of a small dataset, this function is useful to speedup training process. It loads every image
        of the dataset in RAM, and apply the desired transform, making it ready for use in training procress, because every
        dataset will only hold a list of pointers to the actual image tensor object
        """

        loading_start = time.time()

        frame = pd.read_csv(filepath_or_buffer = csv_path,
                            index_col = 0)

        if "project_id" not in frame.columns:
            raise  InvalidFile("'project_id' not found")

        if "target" not in frame.columns:
            raise InvalidFile("'target' not found")

        if isinstance(csv_path, str):
            csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)

        if isinstance(img_folder, str):
            img_folder = Path(img_folder)
        if not img_folder.exists():
            raise FileNotFoundError(img_folder)

        

        frame = frame[["project_id","target"]]

        loaded_image_column: list[torch.Tensor] = []
        loaded_image_column_index: list = []

        loaded_image_column_debug: list[str] = []

        for index, project_id in frame["project_id"].items():
            project_id: str

            img_path = img_folder / (project_id + ".png")

            if not img_path.exists():
                raise FileNotFoundError(img_path)

            if not debug:
                img_raw = decode_image(source = img_path,
                                       mode = "GRAY")

                if transform is not None:
                    img_raw = transform(img_raw)
            
                loaded_image_column.append(img_raw)
                loaded_image_column_index.append(index)
            
            else:
                loaded_image_column_debug.append(project_id)
                loaded_image_column_index.append(index)

        memory_mb = tensor_memory_usage(loaded_image_column)

        print(f"[INFO] tensor memory usage: {memory_mb:.2f} MB")

        frame["img"] = pd.Series(data = loaded_image_column if not debug else loaded_image_column_debug,
                                 index = loaded_image_column_index)

        loading_end = time.time()

        print(f"[INFO] preload took: {loading_end - loading_start:.2f}s")

        return frame