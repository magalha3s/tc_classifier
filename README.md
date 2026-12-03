# TC Classifier

[![Python](https://img.shields.io/badge/Python-3.14+-3776AB?logo=python&logoColor=white)](https://www.python.org/) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)

A Python project for fine-tuning a TorchXRayVision CheXpert DenseNet model for binary chest X-ray classification. The training workflow uses nested cross-validation, trains a binary classifier head, selects the best model using validation loss, and evaluates each selected model on its held-out test fold.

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

### CSV file and images

The CSV must contain `image_path` and `target` columns. Labels must be exactly `True` or `False`:

```csv
,image_path,target
0,case_001.png,True
1,case_002.png,False
```

Each row's first column is used as the dataset index. Images are loaded from an `images` directory beside the CSV, using the basename from `image_path`. For example:

```text
project/
├── dataset.csv
├── splits.pkl
└── images/
    ├── case_001.png
    └── case_002.png
```

The split pickle must contain the nested train, validation, and test indices expected by `FoldDataLoader`.

## Configure dataset paths

Training paths are read from environment variables. Start with the provided `example.env` template and create a local `paths.env` file in the repository root:

```bash
cp example.env paths.env
```

Edit `paths.env` and set the paths to your dataset's split pickle and CSV. For the current training entry point, the Shenzhen paths are used:

```dotenv
SHENZEN_SPLITS="/path/to/splits.pkl"
SHENZEN_CSV="/path/to/dataset.csv"
MANAUS_SPLITS=""
MANAUS_CSV=""
SANTA_CASA_SPLITS=""
SANTA_CASA_CSV=""
```

Use paths to the actual files; the image directory is expected to be named `images` beside the CSV. The Manaus and Santa Casa variables are included in the template for other dataset configurations, but `src/train.py` currently instantiates `ShenzenDataLoader` and reads only `SHENZEN_SPLITS` and `SHENZEN_CSV`.

Load the variables into the environment and run training from the repository root:

```bash
set -a
source paths.env
set +a
python src/train.py
```

`paths.env` is a local configuration file. Do not commit machine-specific dataset paths or data to the repository.

## Model

`utils.get_model()` loads the pretrained `densenet121-res224-chex` weights, freezes the backbone, and replaces the classifier with a single-output binary head:

```python
torch.nn.Linear(1024, 1)
```

Only the new classifier head is trained. The loss is binary cross-entropy with logits (`BCEWithLogitsLoss`).

## Training

Run `python src/train.py` after configuring and exporting the dataset paths as described above. The current training settings are defined near the top of `src/train.py`:

- Batch size: `32`
- Learning rate: `0.001` with Adam
- Early-stopping patience: `5` epochs
- Validation-loss delta: `0.02`
- Classification threshold: `0.5`

Training iterates through the nested folds, shuffles training data, and trains a fresh classifier head for each fold. Validation loss and sensitivity, specificity, and the combined `sp_value` are recorded for each epoch. Training stops after validation loss ceases to improve for the configured patience; the best validation model is then evaluated on the test fold.

The run writes metrics to `log.csv` and saves the learned classifier-head state dictionaries for all folds to `state_dicts.pkl` in the current working directory. If `log.csv` from an earlier run exists, the tracker prompts before overwriting it.

## Project structure

```text
.
├── example.env                       # Environment-variable template for dataset paths
├── setup.sh                          # Virtual environment and dependency setup
├── requirements.txt                  # Python dependencies
├── src/
│   ├── train.py                      # Training loop, evaluation, and hyperparameters
│   ├── utils.py                      # Image loading, metrics utilities, and model setup
│   ├── io_tools.py                   # TorchXRayVision-compatible image transforms
│   ├── tracker.py                    # CSV metric logging
│   └── dataloaders/
│       ├── dataloader.py             # Nested-fold and batch data-loading classes
│       └── shenzendataloader.py      # Shenzhen dataset path configuration
└── README.md
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
