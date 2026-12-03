# External Libs
import pickle
from pathlib import Path
import numpy as np
import torch

# Native Libs
import random
import pickle
from pathlib import Path
import typing
from typing import overload, Literal

# Local Files
import utils

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class FoldIter:
    def __init__(self, data: list[torch.Tensor], labels: list[torch.Tensor], batch_size: int, shuffle: bool = True) -> None:


        self.data = data
        self.labels = labels
        self.shuffle = shuffle

        # Seed generator
        self.seeds = utils.seed_progress()

        if len(self.data) != len(self.labels):
            raise ValueError(f"data and labels size must match")

        if batch_size > len(data):
            raise ValueError(f"Invalid 'batch_size' value") 
        else:
            self.batch_size = batch_size

    # iter / next methods, implements 'for'
    def __iter__(self):
        self.i: int = 0
        
        # Shuffle tensor list based on a shuffled index list
        if self.shuffle:

            # ordered index list
            index_list : list[int] = [i for i in range(len(self.data))]

            # Seet seed for experiment
            random.seed(next(self.seeds))

            # shuffles the index list
            random.shuffle(index_list)

            # shuffles data and labels
            data_shuffled: list[torch.Tensor] = [self.data[i] for i in index_list]
            labels_shuffled: list[torch.Tensor] = [self.labels[i] for i in index_list]

        # Data and labels used to create iterator
        data_return = torch.split(torch.stack(data_shuffled if self.shuffle else self.data), self.batch_size, 0) # pyright: ignore[reportPossiblyUnboundVariable]
        labels_return = torch.split(torch.stack(labels_shuffled if self.shuffle else self.labels), self.batch_size, 0) # pyright: ignore[reportPossiblyUnboundVariable]

        # Create (data, label) tuples
        self.iterator = list(zip(data_return, labels_return))

        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:

        try:
            return self.iterator[self.i][0].to(_DEVICE), self.iterator[self.i][1].to(_DEVICE)
        
        except IndexError:
            raise StopIteration
        
        finally:
            self.i += 1

class Fold():
    def __init__(self, data: list[list[torch.Tensor]], labels: list[list[torch.Tensor]], id: tuple[int, int], batch_size: int, shuffle: bool = True) -> None:
        
        # Train, validation, test subdivisions dict
        self.partitions = {"train": FoldIter(data = data[0],
                                           labels = labels[0],
                                           batch_size = batch_size,
                                           shuffle = shuffle),

                            "validation": (data[2], labels[2]),

                            "test": (data[1], labels[1])}
        
        # Fold unique identifier 
        self.id = id

    @overload
    def __getitem__(self, key: Literal["train"]) -> FoldIter: ...

    @overload
    def __getitem__(self, key: Literal["validation", "test"]) -> tuple[torch.Tensor, torch.Tensor]: ...
    
    def __getitem__(self, key: str) -> FoldIter | tuple[torch.Tensor, torch.Tensor]:
        if key == "train":
            return self.partitions[key]
        
        elif key == "validation" or key == "test":
            return torch.stack(self.partitions[key][0]).to(_DEVICE), torch.stack(self.partitions[key][1]).to(_DEVICE)
        
        else: 
            raise KeyError(key)

    def get_id(self) -> tuple[int, int]:
        return self.id 

class FoldDataLoader():
    def __init__(self, batch_size: int, shuffle: bool = False) -> None:

        # Image folder default value
        self.image_folder: Path = Path("images")
        
        # Splits and csv path annotation 
        self.splits_path: Path
        self.csv_path: Path

        # Check for invalid variables
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"Invalid 'batch_size' value") 
        else:
            self.batch_size = batch_size

        if not isinstance(shuffle, bool):
            raise TypeError(f"'shuffle' value must be bool")
        else:
            self.shuffle = shuffle

        # Dataset informations
        self.size = 0
        self.samples = 0

        # Make the Dataset
        # self.make_dataset()

    def make_dataset(self) -> None:
        # Check if splits_path, csv_path and image_folder were correctly declared in chield class
        self.__check_path_declarations()

        # Loads .pkl file
        if self.splits_path.exists():
            with open(self.splits_path,"rb") as splits_path:
                splits: list[list[list[list[np.int64]]]]= pickle.load(splits_path)
        else:
            raise FileNotFoundError(f"{self.splits_path}")

        # Object variables
        if self.csv_path.exists():
            frame = utils.makeFrame(path = self.csv_path,
                                 image_folder = self.image_folder)
        else:
            raise FileNotFoundError(f"{self.csv_path}")


        self.dataset: list[list[Fold]]= []

        # 0: train, 1: validation, 2: test
        for i, itest in enumerate(splits):
            data_row: list[Fold] = []

            for j, jvalidation in enumerate(itest):
                data, labels = utils.mapToTensorListWise(jvalidation,frame)
                
                data_row.append(Fold(data = data,
                                     labels = labels,
                                     shuffle = self.shuffle,
                                     batch_size = self.batch_size,
                                     id = (i, j)))

                # Add one folder to size counter
                self.size += 1
                
            self.dataset.append(data_row)

        self.samples = len(frame.keys())

    def __check_path_declarations(self) -> None:
        if not hasattr(self, 'splits_path'):
            raise AttributeError("\033[91mError: 'splits_path' must be declared in chield class\033[0m")

        elif not hasattr(self, 'csv_path'):
            raise AttributeError("\033[91mError: 'csv_path' must be declared in chield class\033[0m")

        elif self.image_folder == Path("images"):
            print("\033[93mWarn: 'image_folder' not declared, using default value 'images'.\033[0m")

    def __iter__(self) -> typing.Iterator[list[Fold]]:
        return iter(self.dataset)