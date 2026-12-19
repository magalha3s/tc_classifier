# External libs
import torch
import pandas as pd
import numpy as np
import torchvision.transforms as transforms
import torchxrayvision as xrv
from torch.utils.data import Dataset
from torchcodec.decoders._image_decoders import decode_image

# Native Libs
from pathlib import Path
from typing import Optional, Literal, Union


class SplitDatasetDefault(Dataset):
    """
    A custom Dataset implementation to be used with a kfold split, the '.csv' file with image paths and labels 
    must have the columns 'project_id' and 'target'.
    """

    img_dir: Path
    img_csv: pd.DataFrame
    transform: Optional[transforms.Compose]
    target_transform: Optional[transforms.Compose]

    def __init__(self, 
                 img_dir: Union[str, Path], 
                 splits: list[np.int64], 
                 frame: pd.DataFrame, 
                 file_extension: Literal[".png", ".jpg", ".jpeg"] = ".png", 
                 transform: Optional[transforms.Compose] = None, 
                 target_transform: Optional[transforms.Compose] = None) -> None:

        if isinstance(img_dir, str):
            img_dir = Path(img_dir)
        if not img_dir.exists():
            raise FileNotFoundError(img_dir)

        self.frame = frame
        self.file_extension = file_extension
        self.transform = transform
        self.target_transform = target_transform


        self.splits = [int(i) for i in splits]

    def __len__(self):
        return len(self.splits)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.frame.loc[self.splits[index]]

        # Get image path and find extension
        img_path = self.img_dir / (str(item["project_id"]) + self.file_extension)

        # Assing image and label
        image = decode_image(source = img_path)
    
        label = torch.tensor(data = item["target"],
                             dtype = torch.float)

        if self.transform is not None:
            image = self.transform(image)

        if self.target_transform is not None:
            label = self.target_transform(label)

        return image, label

class SplitDatasetPreload(Dataset):
    """
    A custom Dataset implementation to be used with a kfold split, and preloaded images in RAM.
    """

    def __init__(self, 
                 splits: list[np.int64], 
                 frame: pd.DataFrame) -> None:

        self.frame = frame
        self.splits = [int(i) for i in splits]

    def __len__(self):
        return len(self.splits)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:

        # Assing image and label
        image = self.hint_tensor(self.frame["img"][index])
    
        label = torch.tensor(self.frame["target"][index],
                             dtype = torch.float)

        return image, label

    @staticmethod
    def hint_tensor(tensor) -> torch.Tensor:
        """Type hint a tensor after being assinged to a variable from a DataFrame"""

        return tensor 


# work in later
class SplitDataset():
    """
    Warper class for 'SplitDatasetDefault' and 'SplitDatasetPreload'.
    """

    def __init__(self) -> None:
        pass