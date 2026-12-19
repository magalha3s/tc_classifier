# External Libs
import torch
import torchxrayvision as xrv
import numpy as np
import dotenv

# Native Libs
import pickle
from pathlib import Path
from typing import Literal, Generator

def tensor_memory_usage(tensor_list: list[torch.Tensor]) -> float:
    total_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in tensor_list
    )

    return total_bytes / (1024 ** 2)

def in_delta_neighborhood(loss: float, best_loss: float, delta: float):
    if best_loss == float("inf"):
        return False
    else:
        return ((best_loss - loss)/best_loss) < delta

def load_env() -> int:
    env_path = Path(".").resolve() / "paths.env"

    if not env_path.exists():
        raise FileNotFoundError(f"{str(env_path)}, create 'paths.env' running 'setup.sh'")

    if dotenv.load_dotenv(dotenv_path = env_path, override = True):
        return 1
    else:
        raise SystemError("'paths.env' not loaded")

def leak_test(splits: list[list[list[list[np.int64]]]]) -> bool:
    have_leak = []
    for ifold in splits:
        for jfold in ifold:
            train = set(jfold[0]) 
            validation = set(jfold[1]) 
            test = set(jfold[2])

            have_leak.append(len(train & test) != 0 or len(train & validation) != 0 or len(validation & test) != 0 or len(train & validation & test) != 0)

    return True in have_leak

def set_seeds(seed) -> None:

    # set the seed for general operations
    torch.manual_seed(seed)
    
    # set the seed for CUDA operations
    torch.cuda.manual_seed(seed)

def get_model(apply_sigmoid: bool = False) -> Generator[xrv.models.DenseNet]:
    seed = 1
    while True:
        set_seeds(seed)

        model = xrv.models.DenseNet(weights = "densenet121-res224-chex", apply_sigmoid = apply_sigmoid)
        model.op_threshs = None # type: ignore

        # change model head
        set_seeds(seed)
        seed += 1

        # freeze model backbone
        for param in model.parameters():
            param.requires_grad = False

        model.op_threshs = None  # type: ignore
        model.classifier = torch.nn.Linear(1024,1)

        yield model
        seed += 1

def get_splits(path: str | Path) -> list[list[list[list[np.int64]]]]:
    if not isinstance(path,Path):
        path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)
    
    with open(path, "rb") as file:
        splits: list[list[list[list[np.int64]]]] = pickle.load(file)

    return splits

def get_extension(mode: Literal["shenzen","manaus","santacasa"]) -> Literal[".png",".jpg",".jpeg"]:
    if mode == "shenzen":
         return ".png"

    elif mode == "manaus":
         return ".jpg"
    
    if mode == "santacasa":
         return ".png"