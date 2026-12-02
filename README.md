# TC Classifier

[![Python](https://img.shields.io/badge/Python-3.14+-3776AB?logo=python&logoColor=white)](https://www.python.org/) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![License](https://img.shields.io/badge/license-MIT-green)

A Python project for fine-tuning a TorchXRayVision CheXpert DenseNet model for binary chest X-ray classification.

The project loads chest X-ray images, prepares them for TorchXRayVision, freezes the pretrained DenseNet backbone, replaces the classifier head with a single-output binary classifier, and evaluates the model across nested cross-validation folds.

## Installation

Clone the repository and create the environment:

```bash
git clone https://github.com/magalha3s/tc_classifier.git
cd tc_classifier
chmod +x setup.sh
./setup.sh
```

Activate the environment in a later terminal session:

```bash
source .venv/bin/activate
```

## Dataset

The dataset is described by a CSV file and a serialized pickle file containing nested cross-validation splits.

### CSV file

The CSV must contain `image_path` and `target` columns:

```csv
,image_path,target
0,case_001.png,True
1,case_002.png,False
```

Each row's first column is used as the dataset index. Labels must use `True` or `False` exactly. `makeFrame` loads each image from `<CSV directory>/<image_folder>/<basename>`.

### Image folder

Place images in a directory and assign that directory to `FoldDataLoader.image_folder` through a subclass:

```text
project/
├── dataset.csv
├── splits.pkl
└── images/
    ├── case_001.png
    └── case_002.png
```

## Data loading

`FoldDataLoader` is the base class for dataset-specific dataloaders:

```python
from pathlib import Path
from dataloaders.dataloader import FoldDataLoader

class ShenzenDataLoader(FoldDataLoader):
    def __init__(self, batch_size, lazy_load=False, shuffle=False):
        super().__init__(batch_size, lazy_load, shuffle)

        self.splits_path = Path("path/to/splits.pkl")
        self.csv_path = Path("path/to/dataset.csv")
        self.image_folder = Path("images")

        self._make_dataset()
```

`FoldIter` provides batched training data, while validation and test datasets are returned as complete tensors. Images are resized to `224 × 224`, converted to grayscale, converted to tensors, and normalized to the `[-1024, 1024]` range expected by TorchXRayVision.

## Model

`utils.get_model()` loads the pretrained `densenet121-res224-chex` weights, freezes every backbone parameter, and replaces the original classifier with:

```python
torch.nn.Linear(1024, 1)
```

The pretrained backbone remains frozen, so only the new classifier head is trained:

```python
import utils

model = utils.get_model(apply_sigmoud=False)
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=0.001)
criterion = torch.nn.BCEWithLogitsLoss()
```

## Training

Configure the paths and image folder in `ShenzenDataLoader`, then run the training entry point from the repository root:

```bash
python src/train.py
```

The current entry point uses:

- Batch size: `64` in `ShenzenDataLoader`
- Learning rate: `0.001`
- Epochs: `5`
- Optimizer: Adam
- Loss: binary cross-entropy with logits
- Classification threshold: `0.5`

The training loop trains a new classifier head for every nested fold and records training, validation, and test metrics. It writes per-fold results to `log.csv` and the learned classifier state dictionaries to `state_dicts.pkl`.

## Project structure

```text
.
├── setup.sh                         # Virtual environment and dependency setup
├── requirements.txt                 # Python dependencies
├── src/
│   ├── train.py                     # Training loop and hyperparameters
│   ├── utils.py                     # Frame creation, metrics utilities, and model setup
│   ├── io_tools.py                  # TorchXRayVision-compatible image transforms
│   ├── tracker.py                   # CSV metric logging
│   └── dataloaders/
│       ├── dataloader.py            # Nested-fold and batch data-loading classes
│       └── shenzendataloader.py     # Dataset-specific dataloader configuration
└── README.md
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
