# External Libs
import pickle
import torch
from rich.progress import Progress

# Local Files
from dataloaders.shenzendataloader import ShenzenDataLoader
import utils
import tracker

utils.print_ascii()

# Hyperparameters
LR = 0.001
BATCH_SIZE = 32
EPOCHS = 5
PATIENCE = 5
THRESHOLD = 0.5

# Model
print("\033[32mModel Setup Started\033[0m")

criterion = torch.nn.BCEWithLogitsLoss()

models_state_dicts = {}

Dataloader = ShenzenDataLoader(
    batch_size=64,
    lazy_load=True,
    shuffle=True
)


def calculate_metrics(y_true, y_logits):
    global THRESHOLD

    y_pred = (torch.sigmoid(y_logits) >= THRESHOLD).float()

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

with Progress() as progress:
    train_progress = progress.add_task("[green]Training Models ...", total = 90)
    for itest in Dataloader:
            for Fold in itest:

                model = utils.get_model()
                optimizer = torch.optim.Adam(params=model.classifier.parameters(), lr=LR)
                
                epoch = 1
                X_validation, y_validation = Fold["validation"]
                X_test, y_test = Fold["test"]

                # Get Fold identifier
                i_fold, j_fold = Fold.get_id()

                while epoch <= EPOCHS:

                    # Batch losses and sizes
                    batch_sizes = []
                    batch_losses = []
                    
                    # Enter train mode
                    model.train()
                    for batch, data_pair in enumerate(Fold["train"]):
                        X_train, y_train = data_pair

                        # Get logits and calculate loss with BCE with logits
                        y_logits = model(X_train).squeeze()
                        loss = criterion(y_logits, y_train)

                        # Optimizer step
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()

                        batch_sizes.append(X_train.size(dim = 0))
                        batch_losses.append(loss.item()*X_train.size(dim = 0))
                    

                    # save batch information
                    tracker.write_track_file(
                        i_fold = i_fold,
                        j_fold = j_fold,
                        data_type = f"train",
                        epoch = epoch,
                        loss = sum(batch_losses)/sum(batch_sizes),
                        sensitivity = None,
                        specificity = None,
                        sp_value = None
                    )

                    # Evaluate validation set
                    model.eval()
                    with torch.inference_mode():

                        y_logits_validation = model(X_validation).squeeze()

                        validation_loss = criterion(y_logits_validation, y_validation)

                        validation_sensitivity, validation_specificity, validation_sp = calculate_metrics(y_validation, y_logits_validation)

                    # Save batch informations
                    tracker.write_track_file(
                        i_fold=i_fold,
                        j_fold=j_fold,
                        data_type=f"validation",
                        epoch=epoch,
                        loss=validation_loss.item(),
                        sensitivity=validation_sensitivity,
                        specificity=validation_specificity,
                        sp_value=validation_sp
                    )

                    # epoch increment
                    epoch += 1

            
                # Evaluate test set after training is finished
                model.eval()

                with torch.inference_mode():

                    y_logits_test = model(X_test).squeeze()

                    test_loss = criterion(y_logits_test, y_test)

                    test_sensitivity, test_specificity, test_sp = calculate_metrics(y_test, y_logits_test)

                tracker.write_track_file(
                    i_fold=i_fold,
                    j_fold=j_fold,
                    data_type="test",
                    epoch=epoch,
                    loss=test_loss.item(),
                    sensitivity=test_sensitivity,
                    specificity=test_specificity,
                    sp_value=test_sp
                )

                models_state_dicts[(i_fold,j_fold)] = {k: v.detach().cpu().clone() for k, v in model.classifier.state_dict().items()}

                progress.update(train_progress, advance = 1)

# Save model head
with open('state_dicts.pkl', "wb") as file:
    pickle.dump(models_state_dicts,file)