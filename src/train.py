# Native Libs
import copy
import pickle
import subprocess

# External Libs
import torch
import torchxrayvision as xrv
from rich.progress import Progress

# Local Files
from dataloaders.shenzendataloader import ShenzenDataLoader
from utils import in_delta_neighborhood
import utils
import tracker

# Print small ascii art
utils.print_ascii()

# Hyperparameters
LR = 0.001
BATCH_SIZE = 32
PATIENCE = 5
DELTA = 0.02

# Dataloader and loss function setup
print("\033[92mModel Setup Started\033[0m")
criterion = torch.nn.BCEWithLogitsLoss()
Dataloader = ShenzenDataLoader(
    batch_size=BATCH_SIZE,
    shuffle=True
)

# Clear Terminal
subprocess.run("clear", shell = True)
utils.print_ascii()
print("\033[92mModel Training Started\033[0m")

# Dict to store state dicts per ID
models_state_dicts = {}

with Progress() as progress:
    train_progress = progress.add_task("[green]Training Models ...", total = 90)
    seeds = utils.seed_progress()
    for itest in Dataloader:
            for Fold in itest:

                # Reset model and optim
                model: xrv.models.DenseNet = utils.get_model(next(seeds))
                optimizer = torch.optim.Adam(params=model.classifier.parameters(), lr=LR)

                # Setup variables for patience calc
                best_loss: float = float("inf")
                best_model = copy.deepcopy(model)
                patience: int = 0

                # Get Fold identifier
                i_fold, j_fold = Fold.get_id()

                # Get validation and test images tensor
                X_validation, y_validation = Fold["validation"]

                X_test, y_test = Fold["test"]

                # Runtime information
                epoch: int = 0

                while patience < PATIENCE:
                    
                    # Increment epoch
                    epoch += 1

                    # Batch losses and sizes
                    batch_sizes_history: list[int] = []
                    batch_losses_history: list[float] = []
                    
                    # Start Train
                    for batch, (X_train, y_train) in enumerate(Fold["train"]):

                        # Get logits and calculate loss with BCE with logits
                        y_logits: torch.Tensor = model.forward(X_train).squeeze()
                        loss: torch.Tensor = criterion(y_logits, y_train)

                        # Optimizer step
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()

                        batch_size: int = X_train.size(dim = 0)
                        batch_sizes_history.append(batch_size)
                        batch_losses_history.append(loss.item()*batch_size)
                    
                    # save epoch information
                    tracker.write_track_file(
                        i_fold = i_fold,
                        j_fold = j_fold,
                        data_type = f"train",
                        epoch = epoch,
                        loss = sum(batch_losses_history)/sum(batch_sizes_history),
                        sensitivity = 0,
                        specificity = 0,
                        sp_value = 0
                    )

                    # Evaluate validation set
                    model.eval()
                    with torch.inference_mode():
                        # Get logits and calculate loss with BCE with logits
                        y_logits_validation: torch.Tensor = model.forward(X_validation).squeeze()
                        validation_loss: float = criterion(y_logits_validation, y_validation).item()

                        # Calculate metrics
                        validation_sensitivity, validation_specificity, validation_sp = utils.calculate_metrics(y_validation, y_logits_validation)

                    # Save epoch information
                    tracker.write_track_file(
                        i_fold=i_fold,
                        j_fold=j_fold,
                        data_type=f"validation",
                        epoch=epoch,
                        loss=validation_loss,
                        sensitivity=validation_sensitivity,
                        specificity=validation_specificity,
                        sp_value=validation_sp
                    )

                    # Patience verification
                    if validation_loss < best_loss:
                        if in_delta_neighborhood(validation_loss, best_loss, DELTA):
                            best_loss = validation_loss
                            best_model = copy.deepcopy(model)
                            patience += 1
                        else:
                            best_loss = validation_loss
                            best_model = copy.deepcopy(model)
                            patience = 0
                    else:
                        patience += 1

                # Swap to the best model
                model = best_model

                # Evaluate test set after training is finished  
                model.eval()

                with torch.inference_mode():

                    y_logits_test: torch.Tensor = model.forward(X_test).squeeze()

                    test_loss: float = criterion(y_logits_test, y_test).item()

                    test_sensitivity, test_specificity, test_sp = utils.calculate_metrics(y_test, y_logits_test)

                tracker.write_track_file(
                    i_fold=i_fold,
                    j_fold=j_fold,
                    data_type="test",
                    epoch=epoch,
                    loss=test_loss,
                    sensitivity=test_sensitivity,
                    specificity=test_specificity,
                    sp_value=test_sp
                )

                models_state_dicts[(i_fold,j_fold)] = {k: v.detach().cpu().clone() for k, v in model.classifier.state_dict().items()}

                progress.update(train_progress, advance = 1)

# Save model head
with open('state_dicts.pkl', "wb") as file:
    pickle.dump(models_state_dicts,file)