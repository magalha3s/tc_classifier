# Image decoder 
from torchcodec.decoders._image_decoders import decode_image

# Dataset class
from torch.utils.data import Dataset

# External libs
import torch
import pandas as pd
import numpy as np
from pathlib import Path
import torchvision.transforms as transforms
from typing import Optional


class SplitDataset(Dataset):
    """
    Generate a custom object to hold the test or train or validation 
    data for a specific Fold 
    """

    # Type hinting
    img_dir: Path
    img_csv: pd.DataFrame
    transform: Optional[transforms.Compose]


    def __init__(self, img_dir: str, img_csv: str, splits: list[np.int64], transform: Optional[transforms.Compose] = None, target_transform: Optional[transforms.Compose] = None) -> None:

        # Check if paths are valid
        self.__validate_paths(img_dir,img_csv)
        
        # Get 'project_id' and 'target' columns
        self.img_csv = pd.read_csv(Path(img_csv),
                                index_col = 0,)

        # Image directory
        self.img_dir = Path(img_dir)

        # Assign dataset transform
        self.transform = transform
        self.target_transform = target_transform

        # Splits values to integers
        self.splits = [int(i) for i in splits]

    def __len__(self):
        return len(self.splits)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.img_csv.loc[self.splits[index]]

        # Get image path
        img_path = self.img_dir / str(item["project_id"])

        # Assing image and label
        image = decode_image(img_path)
        label = torch.tensor(item["target"])

        if self.transform is not None:
            image = self.transform(image)

        if self.target_transform is not None:
            label = self.target_transform(label)

        return image, label

    
    @staticmethod
    def __validate_paths(*pths: str) -> None:
        for pth in pths:
            if not Path(pth).exists:
                raise FileNotFoundError(pth)
