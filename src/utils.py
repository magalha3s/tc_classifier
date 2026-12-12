# External Libs
import torch
import numpy as np
from PIL import Image
from rich.progress import Progress
import torchxrayvision as xrv

# Native Libs
from pathlib import Path
import copy
import csv
import subprocess
import typing

# Local Files
import io_tools

def makeFrame( path: Path, image_folder: Path = Path("images")) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    with open(path, "r") as frame:

        dict_out = {}
        frame = list(csv.reader(frame, delimiter = ','))

        try:
            label_column = frame[0].index('target')
        except ValueError:
            raise ValueError("'target' row not found in dataset")

        try:
            image_path_column = frame[0].index('image_path')
        except ValueError:
            raise ValueError("'image_path' row not found in dataset")

        with Progress() as progress:
            load_progress = progress.add_task("[green]Loading Image Folder ...", total = len(frame) - 1)
            try:
                for row in frame[1:]:
                    if row[label_column] not in ["True", "False"]:
                        raise ValueError(f"Invalid value for label '{row[label_column]}' in row '{', '.join(row)}'")

                    img = Path(row[image_path_column]).name
                    #with Image.open(path.parent / image_folder / Path(row[image_path_column]).name) as img:
                    #    img = io_tools.torchxrayvision_transform(img)

                    dict_out[int(row[0])] = (img, torch.tensor(1 if row[label_column] == "True" else 0, dtype = torch.float))
                    

                    progress.update(load_progress, advance = 1)
            
            except ValueError:
                raise ValueError(f"invalid index '{row[0]}' in row '{', '.join(row)}'") # type: ignore
            
            except IndexError as e:
                raise IndexError(f"invalid row '{', '.join(row)}'") # type: ignore
 
            return dict_out


def set_seeds(seed: int=67) -> None:
    # Set the seed for general torch operations
    torch.manual_seed(seed)
    # Set the seed for CUDA torch operations (ones that happen on the GPU)
    torch.cuda.manual_seed(seed)

def print_ascii():
    subprocess.run("clear", shell = True)
    print(r"""

 _____  ___   _____           _       
/__   \/ __\ /__   \_ __ __ _(_)_ __  
  / /\/ /      / /\/ '__/ _` | | '_ \ 
 / / / /___   / /  | | | (_| | | | | |
 \/  \____/   \/   |_|  \__,_|_|_| |_|

""")

def mapToTensor(np_index: np.int64, info_type: typing.Literal["image", "label"], frame: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    options = {"image": 0, "label": 1}

    index = int(np_index)

    if info_type in options.keys():
        info_type_index = options[info_type]
    else: 
        raise KeyError(info_type)
    
    return copy.copy(frame[index][info_type_index])

def mapToTensorListWise(type_list: list[list[np.int64]], frame: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> tuple[list[list[torch.Tensor]], list[list[torch.Tensor]]]:
    images = []
    labels = []

    for _type in type_list:
        images_append = []
        labels_append = []
        for index in _type:
            images_append.append(mapToTensor(np_index = index,
                                            info_type = "image",
                                            frame = frame))

            labels_append.append(mapToTensor(np_index = index,
                                            info_type = "label",
                                            frame = frame))

        images.append(images_append)
        labels.append(labels_append)

    return images,labels

def model_freeze(model: xrv.models.DenseNet):
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.op_threshs = None # type: ignore

    return model

def get_model(seed: int, apply_sigmoud: bool = False) -> xrv.models.DenseNet:
    model = xrv.models.DenseNet(weights = "densenet121-res224-chex", apply_sigmoid = apply_sigmoud)
    model.op_threshs = None # type: ignore

    # set seed for control
    set_seeds(seed)
    model.classifier = torch.nn.Linear(1024,1)  # Change classificer head

    return model.to("cuda" if torch.cuda.is_available() else "cpu")

def in_delta_neighborhood(loss: float, best_loss: float, delta: float):
    if best_loss == float("inf"):
        return False
    else:
        return ((best_loss - loss)/best_loss) < delta

def calculate_metrics(y_true: torch.Tensor, y_logits: torch.Tensor) -> tuple[float,float,float]:

    y_pred = (torch.sigmoid(y_logits) >= 0.5).float()

    y_true = y_true.view(-1)
    y_pred = y_pred.view(-1)

    TP = ((y_pred == 1) & (y_true == 1)).sum().item()
    TN = ((y_pred == 0) & (y_true == 0)).sum().item()
    FP = ((y_pred == 1) & (y_true == 0)).sum().item()
    FN = ((y_pred == 0) & (y_true == 1)).sum().item()

    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    sp_value = (((sensitivity+specificity)/2) ** 0.5) * ((sensitivity * specificity) ** 0.5)

    return sensitivity, specificity, sp_value

def seed_progress():
    x: int = 1

    while True:
        yield x
        x += 1