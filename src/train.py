# native libs
import os

# external libs
import torch
from torch.utils.data import DataLoader
from torchmetrics import MeanMetric
# local files
from utils.preload import preload_images
import utils.helper_functions as helper_functions
from transforms.densenet121 import gray_224
from datasets.kfold import SplitDatasetPreload as SplitDataset

# hyperparameters
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODE = "shenzen"
LR = 0.001
BATCH_SIZE = 32
EPOCHS = 5
PATIENCE = 5
DELTA = 0.01

# load '.env' and get paths
helper_functions.load_env()
splits_path = str(os.getenv(f"{MODE}_splits"))
csv_path = str(os.getenv(f"{MODE}_csv"))
images_dir = str(os.getenv(f"{MODE}_images"))

# preload images
frame = preload_images(csv_path = csv_path,
                       img_folder = images_dir,
                       transform = gray_224)

# train functions
criterion = torch.nn.BCEWithLogitsLoss()
model_gen = helper_functions.get_model()
splits = helper_functions.get_splits(splits_path)
loss_measure = MeanMetric().to(DEVICE)

for i, ifold in enumerate(splits):
    for j, jfold in enumerate(ifold):

        # Model and optimizer
        model = next(model_gen).to(DEVICE)
        optimizer = torch.optim.Adam(params=model.classifier.parameters(), lr=LR)
        epoch = 1

        # Datasets
        train_dataset = SplitDataset(frame= frame,
                                     splits = jfold[0])

        validation_dataset = SplitDataset(frame = frame,
                                          splits = jfold[1])

        test_dataset = SplitDataset(frame = frame,
                                    splits = jfold[2])

        # Dataloaders
        train_dataloader = DataLoader(dataset = train_dataset,
                                      batch_size = BATCH_SIZE,
                                      shuffle = True)

        validation_dataloader = DataLoader(dataset = validation_dataset,
                                           batch_size = BATCH_SIZE)

        test_dataloader = DataLoader(dataset = test_dataset,
                                     batch_size = BATCH_SIZE)

        while epoch <= EPOCHS:
            model.train()
            model.features.eval()
            
            loss_measure.reset()

            X_train: torch.Tensor; y_train: torch.Tensor
            for X_train, y_train in train_dataloader:
                
                X_train, y_train = X_train.to(DEVICE), y_train.to(DEVICE)

                y_train_pred_logits = model(X_train).squeeze(1)

                loss_train = criterion(y_train_pred_logits,y_train)
                optimizer.zero_grad()

                loss_train.backward()
                optimizer.step()

                loss_measure.update(value = loss_train.detach(),
                                    weight = X_train.size(dim = 0))
                
            print(f"train loss {epoch}: {loss_measure.compute().item()}")

            model.eval()
            loss_measure.reset()
            with torch.no_grad():

                X_validation: torch.Tensor; y_validation: torch.Tensor
                for X_validation, y_validation in validation_dataloader:

                    X_validation, y_validation = X_validation.to(DEVICE), y_validation.to(DEVICE)

                    y_validation_pred_logits = model(X_validation).squeeze(1)

                    loss_validation = criterion(y_validation_pred_logits, y_validation)

                    y_validation_preds_probs = torch.sigmoid(y_validation_pred_logits)

                    loss_measure.update(value = loss_validation.detach(),
                                        weight = X_validation.size(dim = 0))

                print(f"validation loss {epoch}: {loss_measure.compute().item()}")

            epoch += 1

        model.eval()
        loss_measure.reset()
        with torch.no_grad():

            X_test: torch.Tensor; y_test: torch.Tensor
            for X_test, y_test in test_dataloader:

                X_test, y_test = X_test.to(DEVICE), y_test.to(DEVICE)

                y_test_pred_logits = model(X_test).squeeze(1)

                loss_test = criterion(y_test_pred_logits, y_test)

                y_test_preds_probs = torch.sigmoid(y_test_pred_logits)

                loss_measure.update(value = loss_test.detach(),
                                    weight = X_test.size(dim = 0))

            print(f"test loss: {loss_measure.compute().item()}")